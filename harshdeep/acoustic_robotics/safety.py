from .contracts import Action, Decision, Mode, Observation, Phase


VISUAL_MOTION = {Action.MOVE, Action.OPEN_GRIPPER, Action.CLOSE_GRIPPER}

ALLOWED_ACTIONS = {
    Phase.READY: {Action.PICKUP} | VISUAL_MOTION,
    Phase.PICKUP: {Action.APPROACH} | VISUAL_MOTION,
    Phase.APPROACH: {Action.HANDOFF} | VISUAL_MOTION,
    Phase.HANDOFF: {Action.LISTEN},
    Phase.LISTEN: {Action.REASSESS, Action.LISTEN, Action.MOVE},
    Phase.REASSESS: {Action.VERIFY, Action.REASSESS, Action.MOVE},
}


class SafetyError(RuntimeError):
    pass


class SafetyGate:
    """Validates state and modality. This is not a physical force/collision limit."""
    def __init__(self, max_actions: int = 10):
        if max_actions < 1:
            raise ValueError("max_actions must be positive")
        self.max_actions = max_actions
        self.actions = 0
        self.stopped = False

    def validate(self, decision: Decision, observation: Observation, *, simulated: bool):
        if self.stopped or not simulated or not decision.simulated:
            raise SafetyError("Only mock decisions on a mock robot are allowed in this build")
        if self.actions >= self.max_actions:
            raise SafetyError("Action budget exhausted")
        blind = observation.phase in (Phase.HANDOFF, Phase.LISTEN, Phase.REASSESS, Phase.VERIFY)
        if blind and (observation.mode is not Mode.AUDIO or observation.images):
            raise SafetyError("Audio-only boundary violated")
        if observation.mode is Mode.AUDIO and not observation.audio.pcm16:
            raise SafetyError("No audio observation")
        if decision.action is not Action.ABORT and decision.action not in ALLOWED_ACTIONS.get(observation.phase, set()):
            raise SafetyError(f"Action {decision.action} not permitted in {observation.phase}")
        if decision.action in VISUAL_MOTION and decision.confidence == "low":
            raise SafetyError("Low-confidence movement proposal")
        self.actions += 1

    def stop(self):
        self.stopped = True
