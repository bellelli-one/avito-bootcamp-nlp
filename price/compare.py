"""Paired bootstrap of the difference in Stepik scores on the same chats."""

import argparse
from collections import Counter

import numpy as np

from .io import CATEGORIES, read_answer, read_csv
from .score import evaluate


def deltas(triples, rng, repetitions):
    # A multinomial over identical (T,P1,C1,P2,C2) vectors reproduces resampling
    # chats with replacement without materializing a repetitions x chats matrix.
    counts = Counter(
        (y != "NONE", a != "NONE", a == y != "NONE", b != "NONE", b == y != "NONE")
        for y, a, b in triples
    )
    prob = np.asarray(list(counts.values()), dtype=float) / len(triples)
    bootstrap = rng.multinomial(len(triples), prob, size=repetitions) @ np.array(
        list(counts), dtype=int
    )
    t, p, c, q, d = bootstrap.T
    return 2 * d / np.maximum(t + q, 1) - 2 * c / np.maximum(t + p, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("first")
    parser.add_argument("second")
    args = parser.parse_args()
    rows = read_csv(args.reference)
    a, b = read_answer(args.first), read_answer(args.second)
    x, first = evaluate(rows, a)
    y, second = evaluate(rows, b)
    rng = np.random.default_rng(5353)
    grouped = []
    paired = []
    for category in CATEGORIES:
        triples = [
            (r["target"], a[r["chat_id"]], b[r["chat_id"]])
            for r in rows
            if r["vertical"] == category
        ]
        grouped.extend(triples)
        paired.append(deltas(triples, rng, 100_000))
        report(category, triples, y[category]["F1"] - x[category]["F1"], paired[-1])
    report("macro", grouped, second - first, np.mean(paired, axis=0))


def report(name, triples, delta, distribution):
    lo, hi = np.quantile(distribution, [0.025, 0.975])
    changed = [(t, a, b) for t, a, b in triples if a != b]
    wins = sum(t == b for t, a, b in changed)
    losses = sum(t == a for t, a, b in changed)
    print(
        f"{name:10}  delta={delta:+.5f}  95%=[{lo:+.5f}, {hi:+.5f}]  "
        f"fixed={wins}  lost={losses}  both wrong={len(changed) - wins - losses}"
    )


if __name__ == "__main__":
    main()
