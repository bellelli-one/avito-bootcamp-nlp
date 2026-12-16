"""Optional recipe for rebuilding the train-only and final adapters on a 12 GB GPU."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .data import minibatches, prefix, prepare
from .model import load


def loss_for_batch(base, records, pad, checkpoint_head=True):
    length = max(len(p) + len(a) for p, a in records)
    ids = torch.tensor(
        [p + a + [pad] * (length - len(p) - len(a)) for p, a in records], dtype=torch.long
    )
    mask = torch.tensor(
        [[1] * (len(p) + len(a)) + [0] * (length - len(p) - len(a)) for p, a in records],
        dtype=torch.long,
        device="cuda",
    )
    pos = torch.tensor(
        [
            i * length + j
            for i, (p, a) in enumerate(records)
            for j in range(len(p) - 1, len(p) + len(a) - 1)
        ],
        dtype=torch.long,
    )
    labels = ids.view(-1).index_select(0, pos + 1).to("cuda")
    # Keeping the frozen table in RAM frees about 1.9 GiB without changing any input vectors.
    with torch.no_grad():
        embeds = base.model.embed_tokens(ids).detach().to("cuda")
    hidden = base.model(
        inputs_embeds=embeds, attention_mask=mask, use_cache=False
    ).last_hidden_state
    selected = hidden.flatten(0, 1).index_select(0, pos.to("cuda"))

    def token_loss(h, y):
        return F.cross_entropy(base.lm_head(h).float(), y, reduction="sum")

    return sum(
        checkpoint(token_loss, h, y, use_reentrant=False) if checkpoint_head else token_loss(h, y)
        for h, y in zip(selected.split(96), labels.split(96))
    ) / len(labels)


def step_batch(base, pad, records, group_size, limit, safe=False):
    length = max(len(p) + len(a) for p, a in records)
    tokens = len(records) * length
    keep = 0 if safe or length > 768 else min(32, limit // tokens)
    for j, layer in enumerate(base.model.layers):
        layer.gradient_checkpointing = j >= keep
    with torch.autograd.graph.save_on_cpu() if length > 768 or safe else nullcontext():
        loss = loss_for_batch(base, records, pad, checkpoint_head=(limit == 0 or length > 768))
    (loss / group_size).backward()
    return loss.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "final"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--base", type=Path)
    parser.add_argument("--output", type=Path, default=Path("weights/qwen"))
    args = parser.parse_args()
    first = args.stage == "train"
    dest = args.output / args.stage
    if dest.exists():
        raise FileExistsError(dest)
    seed = 231 if first else 232
    train, extra = prepare(args.data)
    rows = train if first else extra
    print("Examples", len(rows))
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    base, tok = load(args.base, cpu_embed=True)
    torch.cuda.empty_cache()
    if first:
        torch.manual_seed(seed)
        spec = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base, spec)
    else:
        model = PeftModel.from_pretrained(base, args.output / "train", is_trainable=True)
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 9502720
    for p in params:
        p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW(params, lr=1e-4 if first else 3e-5)
    examples = [
        (prefix(r, tok), tok.encode(r["target"], add_special_tokens=False) + [tok.eos_token_id])
        for r in rows
    ]
    order = minibatches([len(p) + len(a) for p, a in examples], seed)
    for s in range(0, len(order), 4):
        bags = order[s : s + 4]
        optimizer.zero_grad(set_to_none=True)
        for indices in bags:
            records = [examples[i] for i in indices]
            big = max(len(p) + len(a) for p, a in records) > 1500
            if big:
                torch.cuda.empty_cache()
            loss = step_batch(base, tok.pad_token_id, records, len(bags), 0 if first else 16384)
            if big:
                torch.cuda.empty_cache()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if s % 100 == 0:
            print("Batch", s, "/", len(order), "loss", float(loss), flush=True)
    model.save_pretrained(dest, save_embedding_layers=False)


if __name__ == "__main__":
    main()
