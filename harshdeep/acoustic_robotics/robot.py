"""Backend boundary. Hardware motion intentionally unavailable in this version."""
from .contracts import Action, CartesianTarget, Execution


class MockRobot:
    simulated = True

    def __init__(self, verification_passes: bool = True):
        self.stopped = False
        self.history: list[Action] = []
        self.targets: list[CartesianTarget] = []
        self.verification_passes = verification_passes

    def execute(self, action: Action, target: CartesianTarget | None = None) -> Execution:
        if self.stopped:
            return Execution(False, "stopped", "Mock backend stopped")
        if action is Action.ABORT:
            self.stop()
            return Execution(True, "stopped", "Mock hold")
        if action is Action.MOVE:
            if target is None:
                return Execution(False, "invalid_target", "Cartesian target required")
            self.targets.append(target)
        self.history.append(action)
        detail = f"Illustrative {action.value}; no hardware command"
        if target is not None:
            detail += " | " + target.describe()
        return Execution(True, "mock_completed", detail)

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
