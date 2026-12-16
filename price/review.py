"""CPU-only replay of recorded validation offsets. Never invoked by inference or training."""

import json

from .io import CATEGORIES, ROOT, read_csv, unique
from .resources import MANIFEST, sha, verify_adapter
from .score import evaluate


def restore(rows, records):
    """Use only the original buyer substring, without consulting the target column."""
    ids = list(unique(rows))
    results = {m: dict.fromkeys(ids, "NONE") for m in ("v5", "qwen")}
    for item in records:
        i, t, a, b = (int(item[k]) for k in ("row", "turn", "start", "end"))
        if not (0 <= i < len(rows)):
            raise ValueError("Invalid row index in val_offsets.csv")
        messages = json.loads(rows[i]["payload"])
        if not (0 <= t < len(messages)) or messages[t]["side"]:
            raise ValueError("Expected a buyer message")
        text = messages[t]["text"]
        by_id = results[item["model"]]
        if by_id[ids[i]] != "NONE" or not 0 <= a < b <= len(text):
            raise ValueError("Duplicate or invalid validation span")
        by_id[ids[i]] = text[a:b]
    return results


def check(path):
    if sha(path) != MANIFEST["data"]["val.csv"]:
        raise ValueError("Offsets require the unmodified val.csv from the task ZIP.")
    for stage in ("train", "final"):
        verify_adapter(stage)
    gold = read_csv(path)
    predictions = restore(gold, read_csv(ROOT / "reports" / "val_offsets.csv"))
    metrics = {m: evaluate(gold, ans) for m, ans in predictions.items()}
    for reference in read_csv(ROOT / "reports" / "validation.csv"):
        counts = metrics[reference["model"]][0][reference["vertical"]]
        if any(counts[key] != int(reference[key]) for key in ("P", "T", "C")):
            raise ValueError("Validation counts differ from the original run")
    print(f"CPU check: {len(gold)} validation rows, saved spans only. No model inference.")
    print(f"{'Category':12} {'v5':>9} {'Qwen':>9}")
    for cat in CATEGORIES:
        print(f"{cat:12}", *(f"{metrics[m][0][cat]['F1']:9.5f}" for m in predictions))
    print("Macro-F1    ", *(f"{metrics[m][1]:9.5f}" for m in predictions))
    print("OK: both adapter hashes and all validation counts match.")
