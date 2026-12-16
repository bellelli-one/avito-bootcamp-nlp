"""Exact strings by chat ID. Correct abstentions add nothing to F1."""

import argparse

from .io import CATEGORIES, read_answer, read_csv, unique


def evaluate(gold, answers):
    by = unique(gold)
    if set(by) != set(answers):
        raise ValueError("Mismatching IDs")
    if any(r["vertical"] not in CATEGORIES or not r["target"] for r in gold):
        raise ValueError("Invalid reference")
    out = {}
    for cat in CATEGORIES:
        pairs = [(r["target"], answers[i]) for i, r in by.items() if r["vertical"] == cat]
        p = sum(a != "NONE" for t, a in pairs)
        t = sum(y != "NONE" for y, a in pairs)
        c = sum(y == a != "NONE" for y, a in pairs)
        if p + t == 0:
            raise ValueError(f"No prices for {cat}")
        out[cat] = {"n": len(pairs), "P": p, "T": t, "C": c, "F1": 2 * c / (p + t)}
    return out, sum(s["F1"] for s in out.values()) / len(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("predictions")
    args = parser.parse_args()
    scores, macro = evaluate(read_csv(args.reference), read_answer(args.predictions))
    for k, s in scores.items():
        print(f"{k:11}  P={s['P']:4}  T={s['T']:4}  C={s['C']:4}  F1={s['F1']:.5f}")
    print(f"Macro-F1 = {macro:.5f}")


if __name__ == "__main__":
    main()
