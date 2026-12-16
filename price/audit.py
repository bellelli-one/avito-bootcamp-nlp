"""Descriptive statistics only. Run on the original CSVs before deduplication."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from .io import CATEGORIES, read_csv

MARKUP = re.compile(r"<[A-Za-z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}")


def has_digit(row):
    return any(
        not m["side"] and re.search(r"\d", MARKUP.sub(" ", m["text"]))
        for m in json.loads(row["payload"])
    )


def audit(name, rows):
    for category in (*CATEGORIES, "all"):
        block = [r for r in rows if category == "all" or r["vertical"] == category]
        none = [r for r in block if r["target"] == "NONE"]
        prices = [r for r in block if r["target"] != "NONE"]
        yield [
            name,
            category,
            len(block),
            len(block) - len(set(r["chat_id"] for r in block)),
            len(none),
            f"{len(none) / len(block):.4%}",
            sum(map(has_digit, none)),
            len(prices),
            sum(not re.search(r"\d", r["target"]) for r in prices),
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    table = [
        [
            "split",
            "vertical",
            "rows",
            "duplicate_rows",
            "NONE",
            "NONE_share",
            "NONE_buyer_digit",
            "price",
            "price_without_digits",
        ]
    ]
    for name in ("train", "val"):
        table.extend(audit(name, read_csv(args.data / (name + ".csv"))))
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(table)
    else:
        csv.writer(sys.stdout, lineterminator="\n").writerows(table)


if __name__ == "__main__":
    main()
