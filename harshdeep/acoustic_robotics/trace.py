"""Portable event trace. Never stores raw microphone or camera content."""
from __future__ import annotations

import json
import time
from pathlib import Path
from uuid import uuid4

from .contracts import Phase


STAGE_INDEX = {
    Phase.READY: 0, Phase.PICKUP: 1, Phase.APPROACH: 2, Phase.HANDOFF: 3,
    Phase.LISTEN: 4, Phase.REASSESS: 5, Phase.VERIFY: 6,
    Phase.COMPLETE: 6, Phase.ABORTED: 5,
}


class Trace:
    def __init__(self, scenario: str):
        self.scenario = scenario
        self.trial_id = str(uuid4())
        self.start = time.monotonic()
        self.events: list[dict] = []

    def record(self, kind: str, phase: Phase, title: str, details: str, **extra):
        self.events.append({
            "t_seconds": round(time.monotonic() - self.start, 3),
            "kind": kind, "phase": phase.value, "stage": STAGE_INDEX[phase],
            "title": title, "details": details, **extra,
        })

    def payload(self, result: Phase) -> dict:
        return {"schema_version": 1, "simulation": True, "source": "python_offline_controller",
                "trial_id": self.trial_id, "scenario": self.scenario,
                "result": result.value, "physical_success": None, "events": self.events}

    def write(self, path: Path, result: Phase):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.payload(result), indent=2), encoding="utf-8")
