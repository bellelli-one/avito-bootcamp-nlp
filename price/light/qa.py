"""QA with a joint start+end score relative to CLS. One score per candidate occurrence."""

import json
import math
import random
import time
from collections import defaultdict

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    RobertaConfig,
    RobertaForQuestionAnswering,
    get_linear_schedule_with_warmup,
)

from .candidates import PAD, WINDOW


def span_logits(model, docs, pad_id, device):
    packed = [w for doc in docs for w in doc.ids]
    width = ((max(map(len, packed)) + 7) // 8) * 8
    ids = torch.tensor([w + [pad_id] * (width - len(w)) for w in packed], device=device)
    mask = (
        torch.arange(width, device=device)[None, :]
        < torch.tensor(list(map(len, packed)), device=device)[:, None]
    )
    logits = model(input_ids=ids, attention_mask=mask.long())
    starts, ends = logits.start_logits.float(), logits.end_logits.float()
    win, first, last = [], [], []
    offset = 0
    counts = []
    for doc in docs:
        for window, a, b, _ in doc.candidates:
            win.append(offset + window)
            first.append(a)
            last.append(b)
        offset += len(doc.ids)
        counts.append(len(doc.candidates))
    win = torch.tensor(win, device=device)
    score = starts[win, first] + ends[win, last] - starts[win, 0] - ends[win, 0]
    return score.split(counts)


def objective(scores, correct):
    padded = pad_sequence(scores, batch_first=True, padding_value=-torch.inf)
    logits = torch.cat((padded.new_zeros((len(correct), 1)), padded), dim=1)
    gold = torch.zeros_like(logits, dtype=torch.bool)
    rows = [i for i, labels in enumerate(correct) for _ in labels]
    cols = [j for labels in correct for j in labels]
    gold[rows, cols] = True
    return (logits.logsumexp(1) - logits.masked_fill(~gold, -torch.inf).logsumexp(1)).mean()


SEED = 73
EPOCHS = 3
FROZEN = 8
LR = 2.0e-5
HEAD_LR = 1.0e-4
MAX_TOKENS = 2048
EFFECTIVE_BATCH = 32
DEVICE = "cuda"


def plan(docs, epoch=None):
    rng = random.Random(SEED + (epoch or 0))
    order = list(range(len(docs)))
    if epoch is not None:
        rng.shuffle(order)
    order.sort(key=lambda i: max(map(len, docs[i].ids)))
    budget = MAX_TOKENS if epoch is not None else 4096
    packs = []
    pack = []
    nw = 0
    for i in order:
        size = (max(map(len, docs[i].ids)) + 7) // 8 * 8
        n = len(docs[i].ids)
        if pack and ((nw + n) * size > budget or len(pack) >= EFFECTIVE_BATCH):
            packs.append(pack)
            pack = []
            nw = 0
        pack.append(i)
        nw += n
    if pack:
        packs.append(pack)
    if epoch is not None:
        rng.shuffle(packs)
    groups = []
    current = []
    total = 0
    for pack in packs:
        current.append(pack)
        total += len(pack)
        if total >= EFFECTIVE_BATCH:
            groups.append(current)
            current = []
            total = 0
    if current:
        groups.append(current)
    return groups


def load_model(PRE, full=False):
    cfg = RobertaConfig.from_pretrained(PRE, local_files_only=True)
    cfg.pad_token_id = PAD
    cfg.num_labels = 2
    cfg.use_cache = False
    model, info = RobertaForQuestionAnswering.from_pretrained(
        PRE,
        config=cfg,
        local_files_only=True,
        weights_only=True,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    assert set(info["missing_keys"]) == {"qa_outputs.weight", "qa_outputs.bias"}, info
    model.roberta.embeddings.requires_grad_(False)
    for layer in model.roberta.encoder.layer[:FROZEN]:
        layer.requires_grad_(False)
    if full:
        model.requires_grad_(True)
    return model.to(DEVICE)


def optimizer(model):
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            lr = HEAD_LR if name.startswith("qa_outputs") else LR
            decay = 0 if p.ndim < 2 else 0.01
            groups.setdefault((lr, decay), []).append(p)
    return torch.optim.AdamW(
        [dict(params=v, lr=k[0], weight_decay=k[1]) for k, v in groups.items()],
        eps=1.0e-6,
        fused=True,
    )


DECAY = 0.95


def full_optimizer(net):
    groups = defaultdict(list)
    scales = {}
    for name, p in net.named_parameters():
        assert p.requires_grad
        if name.startswith("roberta.encoder.layer."):
            depth = int(name.split(".")[3])
            exp = 23 - depth
        elif name.startswith("roberta.embeddings."):
            exp = 24
        else:
            assert name.startswith("qa_outputs.")
            exp = -1
        lr = HEAD_LR if exp < 0 else LR * DECAY**exp
        groups[lr, 0.0 if p.ndim < 2 else 0.01].append(p)
        scales[exp] = lr
    assert len(scales) == 26
    opt = torch.optim.AdamW(
        [dict(params=v, lr=k[0], weight_decay=k[1]) for k, v in groups.items()],
        eps=1.0e-6,
        fused=True,
    )
    return opt


def train(data, k, dest, pre, full=False):
    start = time.monotonic()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    random.seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    docs = data["docs"]
    gold = data["labels"]
    plans = [plan(docs, e) for e in range(EPOCHS)]
    steps = sum(map(len, plans))
    model = load_model(pre, full)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = full_optimizer(model) if full else optimizer(model)
    sched = get_linear_schedule_with_warmup(opt, math.ceil(0.08 * steps), steps)
    print(
        "fold",
        k,
        "trainable",
        sum(p.numel() for p in params),
        "params",
        sum(p.numel() for p in model.parameters()),
        "optimizer steps",
        steps,
        "batches",
        sum(len(g) for ep in plans for g in ep),
        flush=True,
    )
    losses = []
    for epoch, batches in enumerate(plans, 1):
        model.train()
        running = torch.zeros((), device=DEVICE)
        count = 0
        for step, group in enumerate(batches, 1):
            opt.zero_grad(set_to_none=True)
            weight = sum(map(len, group))
            for ids in group:
                micro = [docs[i] for i in ids]
                tokens = sum(len(d.ids) for d in micro) * max(len(w) for d in micro for w in d.ids)
                ckpt = tokens > MAX_TOKENS
                if ckpt:
                    model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16):
                    scores = span_logits(model, micro, PAD, DEVICE)
                    loss = objective(scores, [gold[i] for i in ids])
                (loss * (len(ids) / weight)).backward()
                if ckpt:
                    model.gradient_checkpointing_disable()
                running += loss.detach() * len(ids)
                count += len(ids)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step in [1, 10] or step % 40 == 0 or step == len(batches):
                lossval = running.item() / count
                assert math.isfinite(lossval)
                print(
                    f"fold={k} epoch={epoch}/{EPOCHS} step={step}/{len(batches)} n={count} loss={lossval:.5f} "
                    f"grad={float(norm):.2f} time={time.monotonic() - start:.1f}s "
                    f"peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB",
                    flush=True,
                )
        assert count == len(docs)
        losses.append(lossval)
    opt.zero_grad(set_to_none=True)
    # Store only learned parameters. The exact frozen base revision is recorded in metadata.
    from safetensors.torch import save_file

    changed = {
        n: p.detach().cpu().contiguous() for n, p in model.named_parameters() if p.requires_grad
    }
    out = dest / "layers.tmp"
    save_file(changed, str(out))
    out.replace(dest / "layers.safetensors")
    meta = dict(
        pretrained="ai-forever/ruRoberta-large",
        revision="5192d064ca6ac67c14c40e017ce41612e010f05f",
        fold=k,
        seed=SEED,
        epochs=EPOCHS,
        frozen_lower_layers=0 if full else FROZEN,
        lr=LR,
        head_lr=HEAD_LR,
        max_tokens=MAX_TOKENS,
        window=WINDOW,
        pad_id=PAD,
        training=data["stats"],
        losses=losses,
        seconds=time.monotonic() - start,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    (dest / "training.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return model


def restore(dest, pre, full=False):
    from safetensors.torch import load_file

    model = load_model(pre, full)
    weights = load_file(str(dest / "layers.safetensors"))
    assert set(weights) == {n for n, p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(weights, strict=False)
    return model


@torch.inference_mode()
def infer(model, held):
    model.eval()
    docs = held["docs"]
    preds = {}
    positions = {}
    for group in plan(docs):
        for ids in group:
            with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16):
                scores = span_logits(model, [docs[i] for i in ids], PAD, DEVICE)
            for ix, t in zip(ids, scores, strict=True):
                cid = held["ids"][ix]
                values = t.tolist()
                assert all(math.isfinite(v) for v in values)
                j = max(range(len(values)), key=values.__getitem__)
                preds[cid] = docs[ix].candidates[j][3] if values[j] > 0 else "NONE"
                positions[cid] = [
                    (*loc, value) for loc, value in zip(held["locations"][ix], values, strict=True)
                ]
    return preds, positions
