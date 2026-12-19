from dataclasses import dataclass

from .observations import Observation


@dataclass(frozen=True)
class Result:
    phase: str
    observation: Observation
