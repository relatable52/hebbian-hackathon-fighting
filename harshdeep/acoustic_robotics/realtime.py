"""Paced replay of local PCM16 WAVs; common interface for a future live stream.

Unlike ReplayAudio, this emits contiguous sample windows on a monotonic 1x clock.
The source never loops silently, pads with fabricated samples, or reveals labels.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
import wave
from pathlib import Path
from typing import Callable, Iterator

from .audio import PCMBuffer, rms_dbfs
from .contracts import AudioWindow, Phase


class TimedReplayAudio:
    def __init__(self, path: Path, *, window_s: float = .25,
                 clock_ns: Callable[[], int] = time.monotonic_ns,
                 sleep: Callable[[float], None] = time.sleep):
        if not .02 <= window_s <= 3:
            raise ValueError("window_s must be between 0.02 and 3")
        self._stream = wave.open(str(path), "rb")
        if self._stream.getnchannels() != 1 or self._stream.getsampwidth() != 2:
            self._stream.close()
            raise ValueError("Replay requires mono PCM16 WAV")
        self.rate = self._stream.getframerate()
        if not 8000 <= self.rate <= 48000:
            self._stream.close()
            raise ValueError("Replay requires sample rate 8-48 kHz")
        self.total_frames = self._stream.getnframes()
        self.window_frames = round(window_s * self.rate)
        self.offset_frames = 0
        self._clock_ns, self._sleep = clock_ns, sleep
        self._origin_ns: int | None = None
        self._closed = False

    @property
    def media_time_s(self) -> float:
        return self.offset_frames / self.rate

    @property
    def eof(self) -> bool:
        return self.offset_frames >= self.total_frames

    def capture(self, phase: Phase) -> AudioWindow:
        if self._closed or self.eof:
            raise RuntimeError("Replay ended; no further acoustic samples")
        if self._origin_ns is None:
            self._origin_ns = self._clock_ns()
        begin = self.offset_frames
        raw = self._stream.readframes(self.window_frames)
        n = len(raw) // 2
        if n == 0:
            raise RuntimeError("Unexpected EOF")
        end = begin + n
        start_ns = self._origin_ns + round(begin / self.rate * 1e9)
        end_ns = self._origin_ns + round(end / self.rate * 1e9)
        # Schedule each window from the original sample index to prevent drift.
        # If processing falls behind, preserve samples and report lag, not skip data.
        remaining = end_ns - self._clock_ns()
        while remaining > 0:
            self._sleep(remaining / 1e9)
            remaining = end_ns - self._clock_ns()
        self.offset_frames = end
        return AudioWindow(raw, self.rate, start_ns, end_ns, "timed_replay")

    def windows(self) -> Iterator[AudioWindow]:
        while not self.eof and not self._closed:
            yield self.capture(Phase.LISTEN)

    def close(self):
        if not self._closed:
            self._stream.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def prepare_recordings(source: Path, annotations: Path, out: Path) -> dict:
    """Decode the known 18 videos into ignored local-only WAV files and manifest."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for MP4 decoding")
    profile = json.loads(annotations.read_text(encoding="utf-8"))
    if profile.get("schema_version") != 1 or not isinstance(profile.get("clips"), list):
        raise ValueError("Invalid replay annotations")
    clips = profile["clips"]
    for c in clips:
        if Path(c["source_file"]).name != c["source_file"] or Path(c["wav"]).name != c["wav"]:
            raise ValueError("Invalid recording filename")
        if not (source / c["source_file"]).is_file():
            raise FileNotFoundError(f"Recording missing: {c['source_file']}")
    out.mkdir(parents=True, exist_ok=True)
    # Avoid replacing an already prepared recording set silently.
    if any((out/c["wav"]).exists() for c in clips) or (out/"replay_manifest.json").exists():
        raise FileExistsError("Output already contains recordings; use a new output directory")
    manifest = {"schema_version": 1, "source": "local_recordings", "sample_rate": 48000,
                "notes": profile["description"], "clips": []}
    for c in clips:
        dest = out / c["wav"]
        result = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-n", "-i",
                                 str(source/c["source_file"]), "-map", "0:a:0",
                                 "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(dest)],
                                check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg failed for {c['source_file']}: {result.stderr.strip()}")
        with wave.open(str(dest), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
        manifest["clips"].append({**c, "decoded_duration_s": duration})
        print(f"Decoded recording {c['clip_id']:02d} ({duration:.2f} s)", flush=True)
    (out/"replay_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def inspect_stream(path: Path, window_s: float, out: Path) -> dict:
    """Run the paced sample source, log timestamps and measured RMS; no model."""
    rows = []
    with TimedReplayAudio(path, window_s=window_s) as source:
        ring = PCMBuffer(source.rate, capacity_s=3)
        for seq, chunk in enumerate(source.windows()):
            ring.append(chunk.pcm16, chunk.start_monotonic_ns)
            current = ring.latest(.5)
            lag_ms = max(0, (time.monotonic_ns()-chunk.end_monotonic_ns)/1e6)
            row = {"seq": seq, "media_end_s": round(source.media_time_s, 6),
                   "frames": len(chunk.pcm16)//2,
                   "start_monotonic_ns": chunk.start_monotonic_ns,
                   "end_monotonic_ns": chunk.end_monotonic_ns,
                   "duration_s": chunk.duration_s, "rolling_rms_dbfs": round(rms_dbfs(current), 2),
                   "delivery_lag_ms": round(lag_ms, 2)}
            rows.append(row)
            print(f"{row['media_end_s']:7.2f}s | {row['rolling_rms_dbfs']:7.2f} dBFS | lag {lag_ms:.1f} ms", flush=True)
    payload = {"source": "timed_replay", "file": path.name, "sample_rate": source.rate,
               "frames": sum(r["frames"] for r in rows), "windows": rows,
               "simulation": True, "model_inference": False}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
