"""Single-model greedy prediction with an exact buyer-substring check."""

import gc

import torch
from peft import PeftModel

from price.io import offered

from .data import prefix
from .model import load


def groups(rows):
    encoded = sorted(rows, key=lambda pair: len(pair[0]))
    i = 0
    while i < len(encoded):
        j = i + 1
        while j < len(encoded) and j - i < 8 and (j - i + 1) * len(encoded[j][0]) <= 1536:
            j += 1
        yield encoded[i:j]
        i = j


def generate(model, tok, batch):
    width = max(len(row[0]) for row in batch)
    ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long, device="cuda")
    attention = torch.zeros_like(ids)
    for n, (tokens, _) in enumerate(batch):
        ids[n, -len(tokens) :] = torch.tensor(tokens, device="cuda")
        attention[n, -len(tokens) :] = 1
    output = model.generate(
        input_ids=ids,
        attention_mask=attention,
        use_cache=True,
        do_sample=False,
        max_new_tokens=128,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    result = []
    for (p, k), tokens in zip(batch, output[:, width:].tolist(), strict=True):
        stop = tok.eos_token_id in tokens
        if stop:
            tokens = tokens[: tokens.index(tok.eos_token_id)]
        raw = tok.decode(tokens, skip_special_tokens=True)
        result.append(dict(chat_id=k, raw=raw, stopped=stop, tokens=len(p)))
    return result


def decode_batch(model, tok, batch):
    try:
        return generate(model, tok, batch)
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(batch) // 2
    return decode_batch(model, tok, batch[:mid]) + decode_batch(model, tok, batch[mid:])


def finalize(row, raw, stopped):
    return raw if stopped and offered(row, raw) else "NONE"


@torch.inference_mode()
def predict(rows, weights, base=None):
    torch.set_num_threads(4)
    if not (weights / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(weights)
    net, tok = load(base)
    model = PeftModel.from_pretrained(net, weights).eval()
    torch.cuda.empty_cache()
    by = {r["chat_id"]: r for r in rows}
    seq = [(prefix(r, tok), i) for i, r in by.items()]
    answers = {}
    for step, group in enumerate(groups(seq), 1):
        for ans in decode_batch(model, tok, group):
            key = ans["chat_id"]
            answers[key] = finalize(by[key], ans["raw"], ans["stopped"])
        if step % 25 == 0:
            print("Processed", len(answers), "/", len(rows), flush=True)
    return answers
