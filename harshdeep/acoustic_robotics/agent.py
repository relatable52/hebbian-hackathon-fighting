"""Mock policy only. No OpenAI client or network access."""
from .contracts import Action, Decision, Mode, Observation, Phase


class MockAgent:
    """Scripted state-machine decisions; deliberately does not classify audio."""
    def __init__(self, scenario: str = "success"):
        if scenario not in {"success", "uncertain"}:
            raise ValueError("Unknown scenario")
        self.scenario = scenario
        self.mode = Mode.AV
        self.session = 0

    def reset(self, mode: Mode) -> None:
        self.mode = mode
        self.session += 1

    def decide(self, observation: Observation) -> Decision:
        if observation.mode is not self.mode:
            raise ValueError("Model session modality mismatch")
        if observation.mode is Mode.AUDIO and observation.images:
            raise ValueError("Image leakage")
        # This is a deterministic integration test, NOT learned audio reasoning.
        if self.scenario == "uncertain" and observation.phase is Phase.LISTEN:
            return Decision(Action.ABORT, "Scripted ambiguity scenario; no completion claim", "low")
        table = {
            Phase.READY: (Action.PICKUP, "Illustrate designated-key pickup"),
            Phase.PICKUP: (Action.APPROACH, "Illustrate approach to vicinity"),
            Phase.APPROACH: (Action.HANDOFF, "Remove visual input and start fresh mock session"),
            Phase.HANDOFF: (Action.LISTEN, "Capture a mock acoustic observation"),
            Phase.LISTEN: (Action.REASSESS, "Illustrate reevaluation of interaction state"),
            Phase.REASSESS: (Action.VERIFY, "Ask for independent simulated completion check"),
        }
        action, reason = table[observation.phase]
        return Decision(action, reason, "scripted")
