"""Inspect the previously generated acoustic dataset locally. No uploads."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

REFERENCE_IDS = {2, 15, 17}


def inventory(path: Path) -> dict:
    """Validate WAV references and source-level split in dataset ZIP or directory."""
    def inspect(rows: list[dict], names: set[str]):
        if not rows:
            raise ValueError("Missing segment rows")
        reference, heldout = [], []
        for row in rows:
            clip = int(row["clip_id"])
            name = row["wav_excerpt"].replace("\\", "/")
            safe = PurePosixPath(name)
            if safe.is_absolute() or ".." in safe.parts or name not in names:
                raise ValueError(f"Missing or invalid excerpt: {name}")
            item = {"clip_id": clip, "path": name, "label": row["label"]}
            (reference if clip in REFERENCE_IDS else heldout).append(item)
        ref_ids, test_ids = {r["clip_id"] for r in reference}, {r["clip_id"] for r in heldout}
        assert not ref_ids & test_ids
        return {"source_clips": len(ref_ids | test_ids), "segments": len(rows),
                "reference_source_ids": sorted(ref_ids), "heldout_source_ids": sorted(test_ids),
                "reference": reference, "heldout": heldout, "notes":
                    "Approximate visual labels. Initial references vs additional review; not an independent dataset."}

    if path.is_dir():
        rows = list(csv.DictReader((path/"segment_features.csv").open(encoding="utf-8-sig")))
        names = {p.relative_to(path).as_posix() for p in path.rglob("*.wav")}
        return inspect(rows, names)
    with ZipFile(path) as z:
        names = {n.replace("\\", "/") for n in z.namelist()}
        with z.open("segment_features.csv") as f:
            rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))
        return inspect(rows, names)


def write_manifest(dataset: Path, out: Path):
    profile = inventory(dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile
