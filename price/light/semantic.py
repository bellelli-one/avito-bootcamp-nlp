"""Classify the role of a marked price in a Services dialogue."""

import copy
import gc
import json
import math
import random
import re
import time
from collections import defaultdict

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import RobertaConfig, RobertaModel, get_linear_schedule_with_warmup

from .services import NEG, POS, sigmoid

WINDOW = 384


def tokenize(examples, docs, PRE):
    from tokenizers import ByteLevelBPETokenizer

    tok = ByteLevelBPETokenizer(
        str(PRE / "vocab.json"), str(PRE / "merges.txt"), trim_offsets=False
    )
    assert [tok.token_to_id(t) for t in ["<pad>", "<s>", "</s>"]] == [0, 1, 2]

    def enc(t):
        return tok.encode(t, add_special_tokens=False).ids

    def clean(s):
        return " ".join(re.sub(r"<[a-zA-Z_#0-9-]+>|\\u[0-9a-fA-F]{4}|https?://\S+", " ", s).split())

    leftmarker = enc(" [")
    rightmarker = enc(" ]")
    seqs = []
    positions = []
    lengths = []
    for x in examples:
        ms = docs[x["chat_id"]]
        j = x["turn"] - 1

        def fmt(m):
            return ("Продавец: " if m["side"] else "Покупатель: ") + clean(m["text"])

        before = "\n".join(
            [fmt(m) for m in ms[:j] if clean(m["text"])]
            + ["Покупатель: " + clean(ms[j]["text"][: x["start"]])]
        )
        after = "\n".join(
            [clean(ms[j]["text"][x["end"] :])] + [fmt(m) for m in ms[j + 1 :] if clean(m["text"])]
        )
        left = enc(before.rstrip())
        span = enc(" " + x["text"])
        right = enc(" " + after) if after else []
        assert span and len(span) < 64
        space = WINDOW - 2 - len(leftmarker) - len(rightmarker) - len(span)
        lengths.append(len(left) + len(right) + WINDOW - space)
        lf = min(len(left), max(int(space * 0.58), space - len(right)))
        seq = (
            [1]
            + left[len(left) - lf :]
            + leftmarker
            + span
            + rightmarker
            + right[: space - lf]
            + [2]
        )
        start = 1 + lf + len(leftmarker)
        end = start + len(span)
        assert len(seq) <= WINDOW and seq[start:end] == span
        positions.append((start, end))
        seqs.append(seq)
    return seqs, positions, lengths


FROZEN = 18
EPOCHS = 3
SEED = 73
BUDGET = 5376
MAX_BATCH = 28
LR = 2e-5
HEAD_LR = 1.6e-4
DEVICE = "cuda"
DT = torch.bfloat16
START = time.monotonic()


def log(*args):
    print(round(time.monotonic() - START, 1), "sec", *args, flush=True)


def batches(idx, lens, seed=None, budget=BUDGET, limit=MAX_BATCH):
    rng = random.Random(seed)
    order = list(idx)
    if seed is not None:
        rng.shuffle(order)
    order.sort(key=lambda i: math.ceil(lens[i] / 24))
    result = []
    b = []
    L = 0
    for i in order:
        size = (lens[i] + 7) // 8 * 8
        if b and (len(b) >= limit or (len(b) + 1) * max(size, L) > budget):
            result.append(b)
            b = []
            L = 0
        b.append(i)
        L = max(L, size)
    if b:
        result.append(b)
    if seed is not None:
        rng.shuffle(result)
    return result


def cache(tokens, lens, PRE):
    cfg = RobertaConfig.from_pretrained(PRE, local_files_only=True)
    cfg.pad_token_id = 0
    cfg.use_cache = False
    model, info = RobertaModel.from_pretrained(
        PRE,
        config=cfg,
        local_files_only=True,
        weights_only=True,
        add_pooling_layer=False,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    assert not info["missing_keys"], info
    tail = nn.ModuleList(list(model.encoder.layer)[FROZEN:])
    assert len(tail) == 6
    model.encoder.layer = nn.ModuleList(list(model.encoder.layer)[:FROZEN])
    model.eval().requires_grad_(False).to(DEVICE, dtype=DT)
    reps = [None] * len(tokens)
    plan = batches(range(len(tokens)), lens, budget=10240, limit=104)
    with torch.no_grad():
        for k, b in enumerate(plan, 1):
            n = max(lens[i] for i in b)
            n = (n + 7) // 8 * 8
            ids = torch.tensor([tokens[i] + [0] * (n - lens[i]) for i in b], device=DEVICE)
            z = model(input_ids=ids, attention_mask=ids.ne(0)).last_hidden_state.cpu()
            assert z.shape == (len(b), n, 1024)
            for j, i in enumerate(b):
                reps[i] = z[j, : lens[i]]
            if k % 40 == 0 or k == len(plan) or k == 1:
                log("frozen embeddings", k, "/", len(plan))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return tail, reps


class Semantic(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = copy.deepcopy(body)
        self.head = nn.Sequential(
            nn.LayerNorm(3072),
            nn.Dropout(0.12),
            nn.Linear(3072, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 9),
        )

    def forward(self, h, meta):
        index = torch.arange(h.size(1), device=h.device)[None, :]
        lens, span_start, r = meta.unbind(dim=1)
        attn = (index >= lens[:, None])[:, None, None, :].to(h.dtype) * torch.finfo(h.dtype).min
        for layer in self.body:
            h = layer(h, attention_mask=attn)[0]
        bi = torch.arange(len(h), device=h.device)
        mask = ((index >= span_start[:, None]) & (index < r[:, None])).to(h.dtype)
        pooled = torch.bmm(mask[:, None, :], h).squeeze(1) / (r - span_start)[:, None].to(h.dtype)
        feature = torch.cat([h[bi, span_start - 1], pooled, h[bi, r]], dim=-1)
        out = self.head(feature.float()).float()
        return out


def fit(rows, annotations, pre, dest):
    docs = {r["chat_id"]: json.loads(r["payload"]) for r in rows if r["vertical"] == "Services"}
    xs = []
    for r in annotations:
        item = rows[int(r["index"])]
        i = item["chat_id"]
        t, a, b = map(int, (r["turn"], r["start"], r["end"]))
        text = docs[i][t]["text"][a:b]
        assert text and not docs[i][t]["side"]
        xs.append(
            dict(
                chat_id=i,
                text=text,
                turn=t + 1,
                start=a,
                end=b,
                fold=item["fold"],
                cls=int(r["role"]),
                label=int(r["label"]),
            )
        )
    tokens, pos, _ = tokenize(xs, docs, pre)
    lens = list(map(len, tokens))
    base, reps = cache(tokens, lens, pre)
    meta = torch.tensor([[n, a, b] for n, (a, b) in zip(lens, pos)])
    allowed = torch.zeros((len(xs), 9), dtype=torch.bool)
    for i, x in enumerate(xs):
        allowed[i, [x["cls"]] if x["cls"] >= 0 else (POS if x["label"] == 1 else NEG)] = True
    for k in range(5):
        ck = dest / ("fold%d.safetensors" % k)
        if ck.exists():
            continue
        torch.manual_seed(SEED + k)
        torch.cuda.manual_seed_all(SEED + k)
        train = [i for i, x in enumerate(xs) if x["fold"] != k]
        model = Semantic(base).to(DEVICE)
        param_groups = defaultdict(list)
        for name, p in model.named_parameters():
            param_groups[
                HEAD_LR if name.startswith("head.") else LR, 0.01 if p.ndim > 1 else 0.0
            ].append(p)
        opt = torch.optim.AdamW(
            [dict(params=v, lr=lr, weight_decay=decay) for (lr, decay), v in param_groups.items()],
            eps=1.0e-6,
            fused=True,
        )
        plans = [batches(train, lens, seed=SEED + 10 * k + ep) for ep in range(EPOCHS)]
        steps = sum(map(len, plans))
        sched = get_linear_schedule_with_warmup(opt, math.ceil(0.08 * steps), steps)

        for ep, plan in enumerate(plans, 1):
            model.train()
            for batch in plan:
                opt.zero_grad(set_to_none=True)
                h, M = feed(batch, lens, reps, meta)
                with torch.autocast(DEVICE, dtype=DT):
                    out = model(h, M)
                    mask = allowed[batch].to(DEVICE)
                    loss = (
                        torch.logsumexp(out, 1)
                        - torch.logsumexp(out.masked_fill(~mask, -torch.inf), 1)
                    ).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            log("Semantic classifier", k, ep, float(loss.detach()))
        save_file(
            {n: t.detach().cpu().contiguous() for n, t in model.state_dict().items()}, str(ck)
        )
        del model, opt, sched, param_groups
        gc.collect()
        torch.cuda.empty_cache()


def feed(batch, lens, reps, meta):
    width = (max(lens[i] for i in batch) + 7) // 8 * 8
    h = torch.zeros((len(batch), width, 1024), dtype=DT)
    for j, i in enumerate(batch):
        h[j, : lens[i]].copy_(reps[i])
    return h.to(DEVICE), meta[batch].to(DEVICE)


@torch.inference_mode()
def probabilities(xs, docs, pre, dest):
    if not xs:
        return {}
    tokens, pos, _ = tokenize(xs, docs, pre)
    lens = list(map(len, tokens))
    tail, reps = cache(tokens, lens, pre)
    net = Semantic(tail).to(DEVICE).eval()
    meta = torch.tensor([[n, a, b] for n, (a, b) in zip(lens, pos)])
    out = defaultdict(list)
    for k in range(5):
        net.load_state_dict(load_file(str(dest / f"fold{k}.safetensors"), device="cpu"))
        for batch in batches(range(len(xs)), lens, budget=9216, limit=64):
            with torch.autocast(DEVICE, dtype=DT):
                z = net(*feed(batch, lens, reps, meta)).reshape(len(batch), 9).double().cpu()
            log_odds = z[:, POS].logsumexp(1) - z[:, NEG].logsumexp(1)
            for i, s in zip(batch, log_odds.tolist()):
                out[xs[i]["chat_id"]].append(s)
    assert all(len(v) == 5 for v in out.values())
    return {i: sigmoid(sum(ss) / len(ss)) for i, ss in out.items()}
