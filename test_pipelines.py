"""Automated checks on the pipeline. Run after the pipeline: python -m unittest discover -s tests -v"""
import csv
import json
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read(path):
    with open(ROOT / path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class PipelineTests(unittest.TestCase):
    def test_raw_data_is_sane(self):
        rows = read("data/transactions.csv")
        self.assertEqual(len({r["txn_id"] for r in rows}), len(rows), "duplicate transaction IDs")
        rate = sum(r["is_fraud"] == "1" for r in rows) / len(rows)
        self.assertTrue(0.015 <= rate <= 0.025, f"fraud rate {rate:.3f} is outside 1.5% to 2.5%")
        self.assertTrue(all(float(r["amount"]) > 0 for r in rows), "amount is not positive")

    def test_features_use_only_the_past(self):
        """The usual-spend ratio must equal amount / average of EARLIER transactions only."""
        raw = sorted(read("data/transactions.csv"), key=lambda r: r["timestamp"])
        feats = {r["txn_id"]: r for r in read("data/features.csv")}
        earlier = defaultdict(list)
        checked = 0
        for r in raw:
            history = earlier[r["customer_id"]]
            if len(history) >= 3:
                expected = float(r["amount"]) / (sum(history) / len(history))
                self.assertAlmostEqual(float(feats[r["txn_id"]]["amount_ratio"]), expected, places=2)
                checked += 1
            else:
                self.assertEqual(feats[r["txn_id"]]["has_history"], "0")
            history.append(float(r["amount"]))
        self.assertGreater(checked, 1000)

    def test_test_set_is_in_the_future(self):
        preds = read("data/predictions.csv")
        self.assertTrue(all(r["timestamp"] >= "2026-05-01" for r in preds), "test data overlaps training months")

    def test_threshold_is_consistent(self):
        preds = read("data/predictions.csv")
        flagged = [float(r["score"]) for r in preds if r["flagged"] == "1"]
        not_flagged = [float(r["score"]) for r in preds if r["flagged"] == "0"]
        self.assertGreater(min(flagged), max(not_flagged), "flags do not follow one score threshold")

    def test_model_beats_the_simple_rule(self):
        with open(ROOT / "reports/metrics.json", encoding="utf-8") as f:
            metrics = {m["model"]: m for m in json.load(f)}
        baseline, forest = metrics["Baseline: amount over R5,000"], metrics["Random forest"]
        self.assertGreater(forest["f1"], baseline["f1"], "model is no better than the simple rule")


if __name__ == "__main__":
    unittest.main()