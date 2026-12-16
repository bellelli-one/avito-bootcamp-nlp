"""CSV/JSON contract, shared by both inference paths and the local scorer."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
CATEGORIES = ("Goods", "Realty", "Services", "Transport")
csv.field_size_limit(32_000_000)


def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def unique(rows):
    by_id = {r["chat_id"]: r for r in rows}
    if not rows or len(by_id) != len(rows) or not all(by_id):
        raise ValueError("Empty file, duplicate or missing chat_id")
    return by_id


def unlabeled(path):
    rows = read_csv(path)
    unique(rows)
    for row in rows:
        if row["vertical"] not in CATEGORIES:
            raise ValueError("Unexpected category")
        msgs = json.loads(row["payload"])
        if not isinstance(msgs, list) or any(
            type(m["side"]) is not bool or not isinstance(m["text"], str) for m in msgs
        ):
            raise ValueError("Malformed dialogue")
    return [{k: r[k] for k in ("chat_id", "vertical", "payload")} for r in rows]


def offered(row, value):
    return value == "NONE" or (
        bool(value)
        and value == value.strip()
        and any(not m["side"] and value in m["text"] for m in json.loads(row["payload"]))
    )


def write_answer(path, rows, answers):
    if set(answers) != set(unique(rows)):
        raise ValueError("Predictions and input have different IDs")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\r\n")
        writer.writerow(["chat_id", "target_price"])
        for row in rows:
            key = row["chat_id"]
            p = answers[key]
            if not offered(row, p):
                raise ValueError(f"Invalid price fragment in {key}")
            writer.writerow([key, p])
    if read_answer(tmp) != answers:
        raise ValueError("CSV round trip failed")
    tmp.replace(path)
    print(f"{path} · {len(rows)} rows · {sum(p != 'NONE' for p in answers.values())} prices")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_answer(path):
    rows = read_csv(path)
    if (
        not rows
        or list(rows[0]) != ["chat_id", "target_price"]
        or any(
            len(r) != 2 or not r["target_price"] or r["target_price"] != r["target_price"].strip()
            for r in rows
        )
    ):
        raise ValueError("Expected chat_id,target_price with nonempty fields")
    return {i: r["target_price"] for i, r in unique(rows).items()}
