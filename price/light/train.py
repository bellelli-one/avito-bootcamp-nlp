"""Rebuild v5 neural weights from the original CSV and numeric train annotations."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch

from price.io import ASSETS, read_csv, unique

from . import candidates, qa, semantic, synthetic
from .infer import configure, resolve_base


def load_train(folder):
    raw = read_csv(folder / "train.csv")
    order = json.dumps([r["chat_id"] for r in raw]).encode()
    if (
        hashlib.sha256(order).hexdigest()
        != json.loads((ASSETS / "manifest.json").read_bytes())["train_order"]
    ):
        raise ValueError("Use the original train.csv with the original row order.")
    rows = []
    for entry in read_csv(ASSETS / "train_index.csv"):
        n, k, t, a, b, restored, skip = map(
            int, (entry[key] for key in ("row", "fold", "turn", "start", "end", "restored", "skip"))
        )
        r = raw[n].copy()
        if t == -2:
            r["target"] = "NONE"
        if t >= 0:
            r["target"] = json.loads(r["payload"])[t]["text"][a:b]
            assert r["target"]
        rows.append(
            dict(r, base_target="NONE" if restored else r["target"], skip=bool(skip), fold=k)
        )
    unique(rows)
    return rows


def training_set(real, k):
    fit = [r for r in real if r["fold"] != k] + synthetic.generate()
    held = {r["payload"] for r in real if r["fold"] == k}
    assert held.isdisjoint(r["payload"] for r in fit)
    patterns = [
        candidates.AttachedPriceForms.from_train(
            r[key] for r in fit if key in r and r[key] != "NONE" and not r.get("skip")
        )
        for key in ("base_target", "target")
    ]
    return fit, patterns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("weights/light"))
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    configure()
    real = load_train(args.data)
    pre = resolve_base(args.base)
    for k in range(5):
        data = None
        for name in ["qa", "full"]:
            dest = args.output / name / str(k)
            dest.mkdir(exist_ok=True, parents=True)
            if (dest / "layers.safetensors").exists():
                continue
            if data is None:
                rows, patterns = training_set(real, k)
                data = candidates.inputs(rows, pre, patterns, training=True)
                print("Fold", k, "training dialogues", len(data["docs"]))
            model = qa.train(data, k, dest, pre, full=name == "full")
            del model
            gc.collect()
            torch.cuda.empty_cache()
    dest = args.output / "semantic"
    dest.mkdir(exist_ok=True, parents=True)
    semantic.fit(real, read_csv(ASSETS / "semantics.csv"), pre, dest)


if __name__ == "__main__":
    main()
