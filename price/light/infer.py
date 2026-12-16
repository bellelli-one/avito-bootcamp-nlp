"""Run the v5 ensemble. Checkpoints are loaded sequentially to bound GPU memory."""

import gc
import json
from pathlib import Path
from statistics import mean

import torch
from catboost import CatBoostRanker
from huggingface_hub import snapshot_download

from price.io import ASSETS

from . import candidates, qa, rank, semantic, services

REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"


def resolve_base(base=None):
    if base:
        return Path(base)
    return Path(
        snapshot_download(
            "ai-forever/ruRoberta-large",
            revision=REVISION,
            allow_patterns=["vocab.json", "merges.txt", "config.json", "pytorch_model.bin"],
        )
    )


def configure():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The reference implementation requires a CUDA GPU with BF16.")
    torch.set_num_threads(5)
    torch.set_float32_matmul_precision("high")


def averaged(folds):
    """Align the same occurrence across folds before averaging logits."""
    result = {}
    for i in folds[0]:
        spans = []
        for group in zip(*(f[i] for f in folds), strict=True):
            t, a, b, _ = group[0]
            assert all(tuple(x[:3]) == (t, a, b) for x in group)
            spans.append((t, a, b, mean(x[-1] for x in group)))
        result[i] = spans
    return result


def ensemble(data, folder, pre, full):
    if not data["docs"]:
        return {}
    folds = []
    for k in range(5):
        print(f"QA {folder.name}, fold {k + 1}/5", flush=True)
        model = qa.restore(folder / str(k), pre, full)
        folds.append(qa.infer(model, data)[1])
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return averaged(folds)


def combine(rows, old, full, semantic_fn, ranker=ASSETS / "top3.cbm"):
    results = {}
    rerank = []
    pairs = {}
    examples = []
    docs = {}
    for r in rows:
        i = r["chat_id"]
        loc = old.get(i, [])
        if not loc:
            results[i] = "NONE"
        elif r["vertical"] == "Services":
            ms = json.loads(r["payload"])
            spans = []
            for (t, a, b, s), (u, c, d, f) in zip(loc, full[i], strict=True):
                assert (t, a, b) == (u, c, d)
                spans.append((t, a, b, ms[t]["text"][a:b], s, f))
            q = services.compute(ms, spans)
            pairs[i] = q
            docs[i] = ms
            examples.append(
                dict(chat_id=i, turn=q["turn"], start=q["a"], end=q["b"], text=q["top"])
            )
        else:
            x = rank.extract(r, loc)
            if r["vertical"] == "Realty":
                results[i] = x["B"]
            else:
                rerank.append(x)
    if rerank:
        model = CatBoostRanker()
        model.load_model(str(ranker))
        scores = rank.infer(model, rank.matrix(rerank), list(range(len(rerank))))
        for x, s in zip(rerank, scores, strict=True):
            results[x["chat_id"]] = rank.choose(x, s)[0]
    probs = semantic_fn(examples, docs)
    for i, q in pairs.items():
        record = dict(pair=q, base=q["base"], threshold=services.CUTOFF)
        results[i] = services.adjust(record, probs.get(i))[0]
    return results


def run_models(rows, pre, standard_root, full_root, sem_root):
    configure()
    data = candidates.inputs(rows, pre, candidates.inference_patterns())
    old = ensemble(data, standard_root, pre, False)
    # Keep the original batch composition for numerical reproducibility.
    needs_roles = any(r["vertical"] == "Services" for r in rows)
    full = ensemble(data, full_root, pre, True) if needs_roles else {}
    ranker = standard_root.parent / "top3.cbm"
    return combine(
        rows,
        old,
        full,
        lambda xs, docs: semantic.probabilities(xs, docs, pre, sem_root),
        ranker if ranker.is_file() else ASSETS / "top3.cbm",
    )


def predict(rows, weights, base=None):
    if not (weights / "qa/0/layers.safetensors").exists():
        raise FileNotFoundError(
            "Run python -m price.light.train --data data first, or pass --weights."
        )
    return run_models(
        rows, resolve_base(base), weights / "qa", weights / "full", weights / "semantic"
    )
