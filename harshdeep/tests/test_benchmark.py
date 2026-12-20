import unittest

from acoustic_robotics.benchmark import LABELS, evaluation_key, score


def manifest():
    return {"reference": [{"clip_id": 2, "path": "reference.wav", "label": LABELS[0]}],
            "heldout": [{"clip_id": 1, "path": f"{label}.wav", "label": label}
                        for label in LABELS]}


class BenchmarkTests(unittest.TestCase):
    def test_perfect_predictions(self):
        data = manifest()
        predictions = [{"interval_id": row["interval_id"], "label": row["label"], "latency_ms": 10}
                       for row in evaluation_key(data)]
        result = score(data, predictions)
        self.assertEqual(result["macro_f1_all_six_classes"], 1)
        self.assertEqual(result["coverage"], 1)
        self.assertEqual(result["latency_ms"], {"count": 6, "median": 10, "max": 10})

    def test_wrong_missing_and_explicit_abstention(self):
        result = score(manifest(), [
            {"interval_id": "interval_0001", "label": LABELS[0]},
            {"interval_id": "interval_0002", "label": LABELS[0]},
            {"interval_id": "interval_0003", "label": "abstain"}])
        self.assertEqual(result["missing_predictions"], 3)
        self.assertAlmostEqual(result["coverage"], 2 / 6)
        self.assertEqual(result["selective_accuracy"], .5)
        self.assertAlmostEqual(result["macro_f1_all_six_classes"], (2 / 3) / 6)
        self.assertEqual(result["confusion_matrix"][LABELS[2]]["abstain"], 1)

    def test_all_missing(self):
        result = score(manifest(), [])
        self.assertEqual(result["macro_f1_all_six_classes"], 0)
        self.assertEqual(result["coverage"], 0)
        self.assertIsNone(result["selective_accuracy"])
        self.assertIsNone(result["latency_ms"]["median"])

    def test_reject_reference_leakage_and_duplicates(self):
        for source in (2, 15, 17):
            data = manifest()
            data["heldout"][0]["clip_id"] = source
            with self.assertRaises(ValueError):
                evaluation_key(data)
        data = manifest()
        data["heldout"].append(data["heldout"][0])
        with self.assertRaises(ValueError):
            evaluation_key(data)

    def test_reject_bad_predictions(self):
        row = {"interval_id": "interval_0001", "label": LABELS[0]}
        cases = [[row, row], [dict(row, interval_id="unknown")], [dict(row, label="seated")]]
        cases += [[dict(row, latency_ms=value)] for value in (-1, float("nan"), float("inf"), True, "10")]
        for predictions in cases:
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                score(manifest(), predictions)

    def test_reject_empty_and_unknown_label(self):
        data = manifest()
        data["heldout"] = []
        with self.assertRaises(ValueError):
            evaluation_key(data)
        data = manifest()
        data["heldout"][0]["label"] = "unknown"
        with self.assertRaises(ValueError):
            evaluation_key(data)
