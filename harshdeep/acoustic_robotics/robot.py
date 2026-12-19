"""Backend boundary. Hardware motion intentionally unavailable in this version."""
from .contracts import Action, Execution


class MockRobot:
    simulated = True

    def __init__(self, verification_passes: bool = True):
        self.stopped = False
        self.history: list[Action] = []
        self.verification_passes = verification_passes

    def execute(self, action: Action) -> Execution:
        if self.stopped:
            return Execution(False, "stopped", "Mock backend stopped")
        if action is Action.ABORT:
            self.stop()
            return Execution(True, "stopped", "Mock hold")
        self.history.append(action)
        return Execution(True, "mock_completed", f"Illustrative {action.value}; no hardware command")

    def verify(self) -> bool:
        return self.verification_passes and not self.stopped

    def stop(self) -> None:
        self.stopped = True


class RuaBackend:
    """Reserved adapter. The stub fails closed instead of sending unsafe moves."""
    simulated = False

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "RUA hardware adapter is disabled until connection and physical calibration "
            "are verified; use MockRobot."
        )
