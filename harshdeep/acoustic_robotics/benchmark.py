"""Local held-out interval scoring; never calls a model or controls hardware.

The dataset manifest and its label-bearing paths are evaluator-only. Predictions
use opaque interval IDs assigned by this module, never source filenames.
"""
from __future__ import annotations

import math
import statistics

from .dataset import REFERENCE_IDS

LABELS = ("no_contact", "preinsertion_contact", "insertion_transition",
          "seated_manipulation", "withdrawal", "seated_idle")
ABSTAIN = "abstain"


def evaluation_key(manifest: dict) -> list[dict]:
    """Assign IDs to held-out rows; keep the returned answer key private.

    IDs are local to this manifest's row order. A future inference runner must
    load each WAV itself and send audio plus ID, never this key or WAV paths.
    """
    reference = manifest["reference"]
    heldout = manifest["heldout"]
    if not heldout:
        raise ValueError("No held-out intervals")
    ref_ids = {row["clip_id"] for row in reference} | REFERENCE_IDS
    if any(row["clip_id"] in ref_ids for row in heldout):
        raise ValueError("Reference source recording appears in held-out set")
    paths = [row["path"] for row in reference + heldout]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate excerpt path")
    if any(row["label"] not in LABELS for row in reference + heldout):
        raise ValueError("Unknown dataset label")
    return [dict(row, interval_id=f"interval_{i:04d}")
            for i, row in enumerate(heldout, 1)]


def score(manifest: dict, predictions: list[dict]) -> dict:
    """Score one prediction per held-out interval; missing rows are abstentions.

    Macro-F1 includes all six classes. Abstentions count as false negatives;
    selective accuracy includes only answered intervals. Latency is optional,
    supplied by the caller, and reported separately from missing responses.
    """
    key = evaluation_key(manifest)
    expected = {row["interval_id"] for row in key}
    responses = {}
    latencies = []
    for row in predictions:
        interval_id = row["interval_id"]
        if interval_id not in expected or interval_id in responses:
            raise ValueError(f"Unknown or duplicate interval ID: {interval_id}")
        if row["label"] not in (*LABELS, ABSTAIN):
            raise ValueError(f"Unknown prediction label: {row['label']}")
        latency = row.get("latency_ms")
        if latency is not None:
            if (isinstance(latency, bool) or not isinstance(latency, (int, float))
                    or not math.isfinite(latency) or latency < 0):
                raise ValueError("latency_ms must be finite and nonnegative")
            latencies.append(latency)
        responses[interval_id] = row
    matrix = {label: {pred: 0 for pred in (*LABELS, ABSTAIN)} for label in LABELS}
    for row in key:
        prediction = responses.get(row["interval_id"], {"label": ABSTAIN})
        matrix[row["label"]][prediction["label"]] += 1
    per_class = {}
    for label in LABELS:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predicted = sum(matrix[truth][label] for truth in LABELS)
        per_class[label] = {"support": support,
                            "precision": tp / predicted if predicted else 0.0,
                            "recall": tp / support if support else 0.0,
                            "f1": 2 * tp / (support + predicted) if support + predicted else 0.0}
    total = len(key)
    abstained = sum(matrix[label][ABSTAIN] for label in LABELS)
    answered = total - abstained
    correct = sum(matrix[label][label] for label in LABELS)
    return {"scope": "offline interval recognition; physical success not measured",
            "intervals": total, "source_recordings": len({r["clip_id"] for r in key}),
            "received_predictions": len(responses), "missing_predictions": total - len(responses),
            "coverage": answered / total, "abstention_rate": abstained / total,
            "accuracy_all_intervals": correct / total,
            "selective_accuracy": correct / answered if answered else None,
            "macro_f1_all_six_classes": statistics.mean(p["f1"] for p in per_class.values()),
            "confusion_matrix": matrix, "per_class": per_class,
            "latency_ms": {"count": len(latencies),
                           "median": statistics.median(latencies) if latencies else None,
                           "max": max(latencies) if latencies else None},
            "notes": "Equal interval weighting; approximate visual labels. Missing responses count as abstentions. "
                     "Latency is caller-reported. Scores do not establish independent hardware generalization."}
