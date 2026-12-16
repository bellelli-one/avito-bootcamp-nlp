"""Run one frozen solution. Does not read the target column or submit anything."""

import argparse
import json
from pathlib import Path

from .io import ASSETS, unlabeled, write_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["light", "heavy"])
    parser.add_argument("--input", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument(
        "--weights", type=Path, help="Local directory with layer files or a PEFT adapter"
    )
    parser.add_argument("--base", type=Path, help="Already downloaded base model")
    parser.add_argument(
        "--validation", action="store_true", help="Choose the pre-val adapter for Qwen"
    )
    parser.add_argument(
        "--expect-reference",
        action="store_true",
        help="Check byte identity of the official test CSV in original order",
    )
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a separate output file")
    rows = unlabeled(args.input)
    if args.model == "heavy":
        if args.input.name.lower() == "val.csv" and not args.validation:
            parser.error("Use --validation for val.csv. The final adapter was trained on val.")
        from .heavy.infer import predict

        weights = args.weights or ASSETS / "qwen" / ("train" if args.validation else "final")
        result = predict(rows, weights, args.base)
    else:
        from .light.infer import predict

        result = predict(rows, args.weights or Path("weights/light"), args.base)
    sig = write_answer(args.output, rows, result)
    print("SHA-256", sig)
    if args.expect_reference:
        expected = json.loads((ASSETS / "manifest.json").read_text())["answers"][args.model]
        if expected != sig:
            raise SystemExit(
                "Valid CSV but different from the submitted run. Check row order, model revisions and numerical precision."
            )


if __name__ == "__main__":
    main()
