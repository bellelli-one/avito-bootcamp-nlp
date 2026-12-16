"""Small constructed examples only. No competition data, GPU or model download."""

import json
import tempfile
import unittest
from pathlib import Path

from price.audit import has_digit
from price.heavy.data import norm
from price.io import CATEGORIES, offered, read_answer, unlabeled, write_answer
from price.score import evaluate


def case(buyer="За 12,5к заберу", seller="Хочу 15к"):
    return {
        "chat_id": "007",
        "vertical": "Goods",
        "payload": json.dumps(
            [{"text": seller, "side": True}, {"text": buyer, "side": False}], ensure_ascii=False
        ),
    }


class Contract(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "answer.csv"
            write_answer(output, [case()], {"007": "12,5к"})
            self.assertIn('007,"12,5к"', output.read_text(encoding="utf-8"))
            self.assertEqual(read_answer(output), {"007": "12,5к"})

    def test_buyer_only(self):
        self.assertTrue(offered(case(), "NONE"))
        self.assertTrue(offered(case(), "12,5к"))
        for bad in ["12,5К", "12500", "15к", "", "12,5к "]:
            self.assertFalse(offered(case(), bad))

    def test_key_contract(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "answer.csv"
            with self.assertRaises(ValueError):
                write_answer(output, [case(), case()], {"007": "NONE"})
            with self.assertRaises(ValueError):
                write_answer(output, [case()], {"7": "NONE"})

    def test_metric(self):
        gold = []
        answers = {}
        for cat in CATEGORIES:
            for j, (target, answer) in enumerate(
                [("NONE", "NONE"), ("1", "1"), ("NONE", "2"), ("3", "NONE"), ("4", "5")]
            ):
                key = cat + str(j)
                gold.append(dict(vertical=cat, chat_id=key, target=target))
                answers[key] = answer if cat == "Goods" else target
        stats, macro = evaluate(gold, answers)
        self.assertEqual(stats["Goods"]["C"], 1)
        self.assertAlmostEqual(stats["Goods"]["F1"], 1 / 3)
        self.assertAlmostEqual(macro, 5 / 6)

    def test_ignore_markup_and_seller_numbers(self):
        self.assertFalse(has_digit(case(r"<URL-#1> \u1234")))
        self.assertTrue(has_digit(case()))

    def test_no_target_in_model_input(self):
        import csv

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "val.csv"
            row = dict(case(), target="12,5к")
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
                writer.writerow(row)
            self.assertEqual(unlabeled(path), [case()])

    def test_speakers_and_grouping(self):
        self.assertEqual(norm(case("  До   900  "))[1], norm(case("до 900"))[1])
        self.assertNotEqual(norm(case("900", "800"))[1], norm(case("800", "900"))[1])


if __name__ == "__main__":
    unittest.main()
