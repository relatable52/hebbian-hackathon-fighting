"""Audio IO. Synthetic/replay are offline; real microphone capture is opt-in."""
from __future__ import annotations

import io
import math
import random
import struct
import threading
import time
import wave
from collections import deque
from pathlib import Path
from typing import Protocol

from .contracts import AudioWindow, Phase


class AudioSource(Protocol):
    def capture(self, phase: Phase) -> AudioWindow: ...


def wav_bytes(window: AudioWindow) -> bytes:
    """Encode untouched mono PCM16 samples in a WAV container."""
    dest = io.BytesIO()
    with wave.open(dest, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(window.sample_rate)
        out.writeframes(window.pcm16)
    return dest.getvalue()


def read_wav(path: Path) -> AudioWindow:
    with wave.open(str(path), "rb") as inp:
        if inp.getnchannels() != 1 or inp.getsampwidth() != 2:
            raise ValueError(f"{path.name}: expected mono PCM16 WAV")
        rate = inp.getframerate()
        raw = inp.readframes(inp.getnframes())
    now = time.monotonic_ns()
    return AudioWindow(raw, rate, now, now + round(len(raw) / (2 * rate) * 1e9),
                       f"replay:{path.name}")


def rms_dbfs(window: AudioWindow) -> float:
    power = sum((v / 32768) ** 2 for v, in struct.iter_unpack("<h", window.pcm16))
    return 10 * math.log10(max(power / (len(window.pcm16) / 2), 1e-12))


class SyntheticAudio:
    """Mock sounds for testing serialization, never an acoustic prediction."""
    def __init__(self, sample_rate: int = 48_000, duration_s: float = 0.7, seed: int = 42):
        self.sample_rate = sample_rate
        self.duration_s = duration_s
        self.random = random.Random(seed)

    def capture(self, phase: Phase) -> AudioWindow:
        n = round(self.sample_rate * self.duration_s)
        click_times = (0.2, 0.42) if phase in (Phase.LISTEN, Phase.REASSESS) else ()
        data = bytearray()
        for i in range(n):
            t = i / self.sample_rate
            value = self.random.uniform(-0.009, 0.009)
            for when in click_times:
                if t >= when:
                    dt = t - when
                    value += .22 * math.sin(2 * math.pi * 2800 * dt) * math.exp(-dt * 90)
            data.extend(struct.pack("<h", int(max(-1, min(.999, value)) * 32768)))
        now = time.monotonic_ns()
        return AudioWindow(bytes(data), self.sample_rate, now,
                           now + round(n / self.sample_rate * 1e9), "synthetic")


class ReplayAudio:
    """Replay a local WAV list without revealing source names to agent prompts."""
    def __init__(self, paths: list[Path]):
        if not paths:
            raise ValueError("At least one WAV required")
        self.paths = paths
        self.index = 0

    def capture(self, phase: Phase) -> AudioWindow:
        window = read_wav(self.paths[self.index % len(self.paths)])
        self.index += 1
        # Neutral source string avoids leaking labels embedded in filenames.
        return AudioWindow(window.pcm16, window.sample_rate, window.start_monotonic_ns,
                           window.end_monotonic_ns, "replay")


class PCMBuffer:
    """Thread-safe sample ring with monotonic timestamps and whole-frame eviction."""
    def __init__(self, rate: int, capacity_s: float = 8):
        self.rate = rate
        self.capacity_samples = int(rate * capacity_s)
        if self.capacity_samples <= 0:
            raise ValueError("Non-positive capacity")
        self._chunks: deque[tuple[int, bytes]] = deque()
        self._samples = 0
        self._lock = threading.Lock()

    def append(self, pcm: bytes, start_ns: int) -> None:
        if len(pcm) % 2:
            raise ValueError("PCM chunk not frame-aligned")
        if not pcm:
            return
        with self._lock:
            self._chunks.append((start_ns, bytes(pcm)))
            self._samples += len(pcm) // 2
            excess = self._samples - self.capacity_samples
            while excess > 0:
                start, data = self._chunks.popleft()
                take = min(excess, len(data) // 2)
                if take < len(data) // 2:
                    self._chunks.appendleft((start + round(take / self.rate * 1e9), data[take*2:]))
                self._samples -= take
                excess -= take

    def latest(self, duration_s: float) -> AudioWindow:
        need = round(self.rate * duration_s)
        if need <= 0:
            raise ValueError("Non-positive duration")
        with self._lock:
            samples = min(need, self._samples)
            if not samples:
                raise ValueError("Empty audio buffer")
            selected = []
            remaining = samples
            first_ns = 0
            for start, pcm in reversed(self._chunks):
                take = min(remaining, len(pcm)//2)
                selected.append(pcm[-take*2:])
                first_ns = start + round((len(pcm)//2-take)/self.rate*1e9)
                remaining -= take
                if not remaining:
                    break
        return AudioWindow(b"".join(reversed(selected)), self.rate, first_ns,
                           first_ns + round(samples/self.rate*1e9), "microphone")


def list_devices():
    """Only imports the optional driver on explicit user command."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Install optional microphone dependency: pip install sounddevice") from exc
    return sd.query_devices()


def record_microphone(*, seconds: float, rate: int, device: int | None) -> AudioWindow:
    """Explicit opt-in microphone test. Capture, do not transcribe or transmit."""
    if not 0.1 <= seconds <= 60 or not 8000 <= rate <= 48000:
        raise ValueError("Capture must be 0.1–60 s at 8–48 kHz")
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Install optional microphone dependency: pip install sounddevice") from exc
    # Fail rather than silently resample, normalize, or select another device.
    sd.check_input_settings(device=device, channels=1, dtype="int16", samplerate=rate)
    buffer = PCMBuffer(rate, seconds + 1)
    warnings: list[str] = []

    def callback(indata, frames, timing, status):
        if status:
            warnings.append(str(status))
        start = time.monotonic_ns() - round(frames / rate * 1e9)
        buffer.append(bytes(indata), start)

    with sd.RawInputStream(device=device, channels=1, dtype="int16", samplerate=rate,
                           callback=callback):
        sd.sleep(round(seconds * 1000))
    if warnings:
        raise RuntimeError("Microphone reported stream errors: " + "; ".join(warnings))
    return buffer.latest(seconds)
