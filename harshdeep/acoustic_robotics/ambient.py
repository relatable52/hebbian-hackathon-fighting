"""Measure an ambient-only recording for comparison with later observations."""
from __future__ import annotations

from .contracts import AudioWindow


def profile_ambient(audio: AudioWindow) -> dict:
    """Return digital noise statistics; contact classification is not performed."""
    try:
        import numpy as np
        from scipy import signal
    except ImportError as error:
        raise RuntimeError("Ambient calibration requires numpy and scipy") from error

    rate = audio.sample_rate
    samples = np.frombuffer(audio.pcm16, dtype="<i2").astype(float) / 32768
    if len(samples) < rate // 4:
        raise ValueError("Ambient recording needs at least 250 ms of audio")

    def dbfs(power):
        return 10 * np.log10(np.maximum(power, 1e-14))

    def percentiles(values):
        return {f"p{p}": round(float(np.percentile(values, p)), 3)
                for p in (10, 20, 50, 90, 95, 99, 100)}

    def bandpass(low, high):
        sos = signal.butter(4, [low, high], btype="bandpass", fs=rate, output="sos")
        return signal.sosfiltfilt(sos, samples)

    def frame_levels(values, frame_s):
        size = round(rate * frame_s)
        frames = values[:len(values) // size * size].reshape(-1, size)
        return dbfs(np.mean(frames ** 2, axis=1))

    upper = min(12000, rate * .49)
    filtered = bandpass(300, upper)
    band_5ms = frame_levels(filtered, .005)
    quiet = float(np.percentile(band_5ms, 20))
    # Match the earlier reference dataset's exploratory transient detector.
    step_s = round(rate * .005) / rate
    peaks, _ = signal.find_peaks(band_5ms, height=quiet + 12, prominence=8,
                                 distance=int(np.ceil(.08 / step_s)))
    full_range = upper == 12000
    freq, power = signal.welch(samples, rate, nperseg=min(2048, len(samples)))
    keep = (freq >= 300) & (freq <= upper)
    total = max(float(power[keep].sum()), 1e-14)
    centroid = float(np.sum(freq[keep] * power[keep]) / total)
    bands = {}
    for low, high in [(300, 1000), (1000, 2500), (2500, 5000), (5000, 8000), (8000, 12001)]:
        if high - 1 > upper:
            continue
        mask = (freq >= low) & (freq < high) & keep
        bands[f"{low}_{min(high, 12000)}"] = round(float(100 * power[mask].sum() / total), 3)

    high_band = frame_levels(bandpass(5000, 12000), .005) if full_range else None
    window_high_fraction = None
    high_gate = None
    if full_range:
        size = round(rate * .25)
        frames = samples[:len(samples) // size * size].reshape(-1, size)
        window_freq, window_power = signal.welch(frames, rate, nperseg=min(2048, size), axis=1)
        window_total = np.maximum(window_power[:, (window_freq >= 300) & (window_freq <= 12000)].sum(axis=1), 1e-14)
        window_high_fraction = percentiles(100 * window_power[:, (window_freq >= 5000) & (window_freq <= 12000)].sum(axis=1) / window_total)
        threshold = float(np.percentile(high_band, 99) + 3)
        over = high_band > threshold
        high_gate = {"threshold_dbfs": round(threshold, 3),
                     "above_threshold_5ms_frames": int(np.count_nonzero(over)),
                     "above_threshold_groups": int(np.count_nonzero(over & ~np.r_[False, over[:-1]])),
                     "notes": "Exploratory 5-12 kHz gate at ambient p99 + 3 dB; validate on matched contact recordings."}
    return {
        "scope": "ambient-only digital noise baseline",
        "sample_rate": rate,
        "duration_s": round(len(samples) / rate, 3),
        "peak_dbfs": round(float(dbfs(np.max(samples ** 2))), 3),
        "rms_dbfs": round(float(dbfs(np.mean(samples ** 2))), 3),
        "clipped_sample_pct": round(float(100 * np.mean(np.abs(samples) >= 32767 / 32768)), 5),
        "fullband_250ms_rms_dbfs": percentiles(frame_levels(samples, .25)),
        "analysis_band_hz": [300, upper],
        "band_250ms_rms_dbfs": percentiles(frame_levels(filtered, .25)),
        "band_5ms_rms_dbfs": percentiles(band_5ms),
        "high_band_5ms_rms_dbfs": percentiles(high_band) if high_band is not None else None,
        "spectral_centroid_hz": round(centroid, 3),
        "dominant_bin_hz": round(float(freq[keep][np.argmax(power[keep])]), 3),
        "band_energy_pct": bands,
        "energy_5_12khz_pct": round(float(100 * power[(freq >= 5000) & keep].sum() / total), 3) if full_range else None,
        "energy_5_12khz_pct_250ms": window_high_fraction,
        "provisional_high_band_gate": high_gate,
        "quiet_reference_5ms_dbfs": round(quiet, 3),
        "candidate_transients": int(len(peaks)),
        "candidate_transients_per_s": round(len(peaks) / (len(samples) / rate), 3),
        "candidate_transient_times_s": [round(float((p + .5) * step_s), 3) for p in peaks],
        "notes": ["Levels are digital dBFS, not calibrated sound pressure.",
                  "Candidate transients are background events, not verified contact.",
                  "Compare later audio captured with the same microphone, gain, processing and placement.",
                  "A high sample rate alone does not establish effective microphone bandwidth."],
    }
