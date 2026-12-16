"""Optional rebuild of CatBoost from five held-out sets of QA predictions."""

import argparse
import gc
import json
from pathlib import Path

import torch

from price.io import unlabeled

from . import candidates, qa, rank
from .infer import configure, resolve_base
from .train import load_train, training_set


def group(r):
    return tuple(
        (m["side"], " ".join(m["text"].casefold().split())) for m in json.loads(r["payload"])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("weights/light"))
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    configure()
    rows = load_train(args.data)
    held = {group(r) for r in unlabeled(args.data / "val.csv")}
    pre = resolve_base(args.base)
    oof = {}
    for k in range(5):
        _, patterns = training_set(rows, k)
        data = candidates.inputs([r for r in rows if r["fold"] == k], pre, patterns)
        model = qa.restore(args.weights / "qa" / str(k), pre)
        oof.update(qa.infer(model, data)[1])
        del model
        gc.collect()
        torch.cuda.empty_cache()
    examples = []
    for r in rows:
        x = rank.extract(
            {k: r[k] for k in ("chat_id", "vertical", "payload")}, oof.get(r["chat_id"], [])
        )
        if x["top"] and group(r) not in held and r["target"] in x["choices"]:
            x["label"] = x["choices"].index(r["target"])
            examples.append(x)
    print("Ranking groups", len(examples))
    rank.fit(rank.matrix(examples), list(range(len(examples))), args.weights / "top3.cbm")


if __name__ == "__main__":
    main()
