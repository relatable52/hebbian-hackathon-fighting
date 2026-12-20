"""Offline end-to-end state machine. Separate perception, planner, gate, execution."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .audio import AudioSource, rms_dbfs
from .contracts import Action, Agent, Mode, Observation, Phase, RobotBackend
from .safety import SafetyError, SafetyGate
from .trace import STAGE_INDEX, Trace


@dataclass
class ObservationManager:
    audio: AudioSource
    camera: Callable[[], tuple[bytes, ...]] | None = None
    mode: Mode = Mode.AV

    def handoff(self):
        self.mode = Mode.AUDIO
        self.camera = None  # irreversibly detach live and cached frame supplier

    def capture(self, phase: Phase, previous_action: Action | None) -> Observation:
        wave = self.audio.capture(phase)
        images = self.camera() if self.mode is Mode.AV and self.camera is not None else ()
        return Observation(phase, self.mode, wave, images, previous_action)


TRANSITIONS = {
    Action.PICKUP: Phase.PICKUP, Action.APPROACH: Phase.APPROACH,
    Action.HANDOFF: Phase.HANDOFF, Action.LISTEN: Phase.LISTEN,
    Action.REASSESS: Phase.REASSESS, Action.VERIFY: Phase.VERIFY,
}


class Controller:
    def __init__(self, agent: Agent, robot: RobotBackend, observations: ObservationManager,
                 trace: Trace, *, max_actions: int = 10, max_seconds: float = 15.0):
        if not robot.simulated:
            raise SafetyError("Physical robot disabled in the offline build")
        if max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        self.agent, self.robot, self.observations, self.trace = agent, robot, observations, trace
        self.safety = SafetyGate(max_actions)
        self.phase = Phase.READY
        self.previous_action: Action | None = None
        self.max_seconds = max_seconds
        self._started = time.monotonic()
        self.agent.reset(Mode.AV)
        self.trace.record("system", self.phase, "Offline trial initialized",
                          "Offline decision source and mock robot; no network or physical actuation",
                          agent=type(agent).__name__)

    def abort(self, reason: str):
        last_phase = self.phase
        self.safety.stop()
        self.robot.stop()
        self.phase = Phase.ABORTED
        self.trace.record("guard", self.phase, "Trial aborted", reason,
                          aborted_from=last_phase.value, stage=STAGE_INDEX[last_phase])
        return self.phase

    def step(self) -> Phase:
        if self.phase in (Phase.COMPLETE, Phase.ABORTED):
            return self.phase
        if time.monotonic() - self._started >= self.max_seconds:
            return self.abort("Trial deadline exceeded")
        try:
            observation = self.observations.capture(self.phase, self.previous_action)
            self.trace.record("audio", self.phase, "Observation captured",
                              f"{observation.mode.value}; {observation.audio.source}",
                              sample_rate=observation.audio.sample_rate,
                              audio_duration_s=observation.audio.duration_s,
                              rms_dbfs=round(rms_dbfs(observation.audio), 2),
                              mode=observation.mode.value, image_count=len(observation.images))
            decision = self.agent.decide(observation)
            self.safety.validate(decision, observation, simulated=self.robot.simulated)
            if decision.action is Action.ABORT:
                return self.abort(decision.rationale)
            target = TRANSITIONS.get(decision.action, self.phase)
            details = decision.rationale
            proposal = {}
            if decision.target is not None:
                details += " | " + decision.target.describe()
                proposal["target"] = asdict(decision.target)
            self.trace.record("model", target, decision.action.value, details,
                              confidence=decision.confidence, simulated=decision.simulated,
                              **proposal)
            if decision.action is Action.HANDOFF:
                self.observations.handoff()
                self.agent.reset(Mode.AUDIO)
                self.trace.record("guard", target, "Camera detached",
                                  "New mock model session; images forbidden", mode=Mode.AUDIO.value)
            elif decision.action is Action.VERIFY:
                self.phase = Phase.VERIFY
                if not self.robot.verify():
                    return self.abort("Independent mock verification failed")
                self.phase = Phase.COMPLETE
                self.trace.record("guard", self.phase, "Mock verification passed",
                                  "Illustrative endpoint, not physical success", independent_mock=True)
                return self.phase
            else:
                result = self.robot.execute(decision.action, decision.target)
                if not result.accepted or result.status != "mock_completed":
                    return self.abort("Execution rejected or incomplete")
                self.trace.record("rua", target, result.status, result.detail, simulated=True)
            self.phase = target
            self.previous_action = decision.action
            return self.phase
        except (SafetyError, ValueError, KeyError, RuntimeError) as error:
            return self.abort(f"Fail closed: {error}")

    def run(self) -> Phase:
        while self.phase not in (Phase.COMPLETE, Phase.ABORTED):
            self.step()
        return self.phase
