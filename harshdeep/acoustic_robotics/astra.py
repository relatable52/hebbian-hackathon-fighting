"""Astra Responses API adapter for observation-to-decision proposals."""
from __future__ import annotations

import base64
import http.client
import json
import re

from .contracts import Action, Decision, Mode, Observation
from .safety import ALLOWED_ACTIONS

MODEL = "gpt-6.3-astra"


class AstraAPIError(RuntimeError):
    pass


class AstraClient:
    """Send requests to the official API; the key is held in memory only."""

    def __init__(self, api_key: str, *, timeout: float = 30.0):
        if not api_key or not api_key.strip():
            raise ValueError("An OpenAI API key is required")
        self._api_key = api_key.strip()
        self.timeout = timeout

    def request(self, method: str, path: str, body: dict | None = None) -> dict:
        connection = http.client.HTTPSConnection("api.openai.com", timeout=self.timeout)
        try:
            connection.request(method, path, body=json.dumps(body) if body is not None else None,
                               headers={"Authorization": f"Bearer {self._api_key}",
                                        "Content-Type": "application/json"})
            response = connection.getresponse()
            raw = response.read()
        except (OSError, http.client.HTTPException) as error:
            raise AstraAPIError(f"OpenAI connection failed: {type(error).__name__}") from None
        finally:
            connection.close()
        try:
            result = json.loads(raw)
        except ValueError:
            raise AstraAPIError(f"OpenAI returned non-JSON data (HTTP {response.status})") from None
        if not 200 <= response.status < 300:
            error = result.get("error", {}) if isinstance(result, dict) else {}
            code = error.get("code") if isinstance(error, dict) else None
            # Avoid exposing credentials or sensor data from server error messages.
            suffix = f" ({code})" if isinstance(code, str) and re.fullmatch(r"[a-z0-9_]{1,80}", code) else ""
            raise AstraAPIError(f"OpenAI returned HTTP {response.status}{suffix}")
        if not isinstance(result, dict):
            raise AstraAPIError("Unexpected API response shape")
        return result

    def verify_model(self) -> str:
        result = self.request("GET", f"/v1/models/{MODEL}")
        if result.get("id") != MODEL:
            raise AstraAPIError("Unexpected model identifier")
        return MODEL

    def respond_json(self, payload: dict):
        result = self.request("POST", "/v1/responses", payload)
        if result.get("status") != "completed":
            raise AstraAPIError("Astra response was incomplete")
        content = [part for item in result.get("output", []) if item.get("type") == "message"
                   for part in item.get("content", [])]
        if any(part.get("type") == "refusal" for part in content):
            raise AstraAPIError("Astra declined the request")
        texts = [part.get("text") for part in content if part.get("type") == "output_text"]
        if len(texts) != 1 or not isinstance(texts[0], str):
            raise AstraAPIError("Expected one structured response")
        try:
            return json.loads(texts[0])
        except ValueError as error:
            raise AstraAPIError("Astra returned invalid JSON") from error

    def respond(self, payload: dict) -> Decision:
        try:
            return Decision.from_payload(self.respond_json(payload), simulated=False)
        except ValueError as error:
            raise AstraAPIError("Astra returned an invalid decision") from error


def decision_schema(allowed: set[Action]) -> dict:
    triplet = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    target = {"type": "object", "properties": {
        "frame": {"type": "string", "enum": ["base_link"]},
        "xyz_m": triplet,
        "rpy_deg": {"anyOf": [triplet, {"type": "null"}]},
    }, "required": ["frame", "xyz_m", "rpy_deg"], "additionalProperties": False}
    return {"type": "object", "properties": {
        "action": {"type": "string", "enum": sorted(action.value for action in allowed)},
        "target": {"anyOf": [target, {"type": "null"}]},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "rationale": {"type": "string"},
    }, "required": ["action", "target", "confidence", "rationale"], "additionalProperties": False}


def image_input(image: bytes) -> dict:
    if image.startswith(b"\x89PNG\r\n\x1a\n"):
        media_type = "image/png"
    elif image.startswith(b"\xff\xd8\xff"):
        media_type = "image/jpeg"
    else:
        raise ValueError("Camera image must be PNG or JPEG")
    data = base64.b64encode(image).decode("ascii")
    return {"type": "input_image", "image_url": f"data:{media_type};base64,{data}"}


class AstraAgent:
    """Proposals only. Each request is independent, including after handoff."""

    def __init__(self, client: AstraClient, *, visual_context: str = ""):
        self.client = client
        self.visual_context = visual_context
        self.mode = Mode.AV

    def reset(self, mode: Mode) -> None:
        self.mode = mode

    def payload(self, observation: Observation) -> dict:
        if observation.mode is not self.mode or (self.mode is Mode.AUDIO and observation.images):
            raise ValueError("Astra observation modality mismatch")
        allowed = ALLOWED_ACTIONS.get(observation.phase, set()) | {Action.ABORT}
        instruction = (
            "Propose one next action for a supervised SO-101 practice-fixture experiment using the designated key. "
            "Describe your evidence and uncertainty in the rationale. "
            "If coordinates are not supported by the observation and supplied calibration, do not invent them. "
            "Choose abort when you cannot justify a safe action. A move_cartesian target is absolute XYZ in metres "
            "of gripper_frame_link relative to base_link (+X forward, +Y left, +Z up). "
            "An optional orientation is fixed-axis roll, pitch and yaw in degrees. Only move_cartesian has a target. "
            "The controller separately validates proposals and independently verifies the outcome. "
            f"Current phase: {observation.phase.value}. Modality: {observation.mode.value}. "
            f"Previous action: {observation.previous_action or 'none'}."
        )
        if self.mode is Mode.AV and self.visual_context:
            instruction += "\nSupplied visual-phase context: " + self.visual_context
        if self.mode is Mode.AUDIO:
            instruction += "\nUse audio evidence only. A single microphone cannot establish an absolute tool position."
        audio = observation.audio
        encoded = base64.b64encode(audio.pcm16).decode("ascii")
        content = [{"type": "input_text", "text": instruction},
                   {"type": "input_audio", "audio_url": f"data:audio/pcm;base64,{encoded}",
                    "format": {"type": "audio/pcm", "sample_rate": audio.sample_rate}}]
        if self.mode is Mode.AV:
            content.extend(image_input(image) for image in observation.images)
        return {"model": MODEL, "store": False, "reasoning": {"effort": "low"},
                "max_output_tokens": 1024,
                "input": [{"role": "user", "content": content}],
                "text": {"format": {"type": "json_schema", "name": "robot_decision", "strict": True,
                                    "schema": decision_schema(allowed)}}}

    def decide(self, observation: Observation) -> Decision:
        decision = self.client.respond(self.payload(observation))
        if decision.action not in ALLOWED_ACTIONS.get(observation.phase, set()) | {Action.ABORT}:
            raise AstraAPIError("Astra returned an action outside the current phase")
        return decision
