"""Pure-Python WAV audio I/O and basic signal processing utilities.

Supports uncompressed PCM WAV files (8-bit unsigned, 16-bit signed,
24-bit signed, 32-bit signed) with any channel count and sample rate.
Uses only Python's standard library (`wave`, `struct`, `math`, `array`).
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from typing import List, Sequence, Tuple

TARGET_SAMPLE_RATE = 16000


def read_wav(path: str | Path) -> Tuple[List[float], int]:
    """Read a PCM WAV file and return (mono_samples_in_minus1_to_1, sample_rate)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    if p.suffix.lower() not in {".wav", ".wave"}:
        raise ValueError(
            f"Unsupported audio format '{p.suffix}'. Because LyreBird uses zero "
            "external libraries or tools, please provide an uncompressed PCM .wav file."
        )

    try:
        with wave.open(str(p), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except wave.Error as exc:
        raise ValueError(
            f"Could not read '{p}' as PCM WAV ({exc}). Ensure it is uncompressed PCM WAV."
        ) from exc

    if n_frames == 0 or not raw:
        return [], sample_rate

    samples: List[float]
    if sample_width == 1:
        # Unsigned 8-bit PCM
        vals = struct.unpack(f"<{len(raw)}B", raw)
        samples = [(v - 128) / 128.0 for v in vals]
    elif sample_width == 2:
        count = len(raw) // 2
        vals = struct.unpack(f"<{count}h", raw)
        samples = [v / 32768.0 for v in vals]
    elif sample_width == 3:
        # Signed 24-bit little-endian PCM
        samples = []
        mv = memoryview(raw)
        for i in range(0, len(raw) - 2, 3):
            b0 = mv[i]
            b1 = mv[i + 1]
            b2 = mv[i + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            samples.append(val / 8388608.0)
    elif sample_width == 4:
        count = len(raw) // 4
        vals = struct.unpack(f"<{count}i", raw)
        samples = [v / 2147483648.0 for v in vals]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width * 8}-bit")

    if n_channels > 1:
        mono: List[float] = []
        inv_ch = 1.0 / n_channels
        total = len(samples)
        for i in range(0, total - n_channels + 1, n_channels):
            acc = 0.0
            for c in range(n_channels):
                acc += samples[i + c]
            mono.append(acc * inv_ch)
        samples = mono

    return samples, sample_rate


def write_wav(
    path: str | Path,
    samples: Sequence[float],
    sample_rate: int = TARGET_SAMPLE_RATE,
    normalize_peak: float | None = 0.92,
) -> Path:
    """Write mono float samples to a 16-bit PCM WAV file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    data = list(samples)
    if data and normalize_peak is not None:
        peak = max(abs(x) for x in data)
        if peak > 1e-8:
            gain = normalize_peak / peak
            data = [x * gain for x in data]

    clipped = [max(-1.0, min(1.0, x)) for x in data]
    pcm = [int(round(x * 32767.0)) for x in clipped]
    raw = struct.pack(f"<{len(pcm)}h", *pcm) if pcm else b""

    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)

    return p


def remove_dc(samples: Sequence[float]) -> List[float]:
    """Remove DC offset from a signal."""
    if not samples:
        return []
    mean = sum(samples) / len(samples)
    return [x - mean for x in samples]


def normalize_audio(samples: Sequence[float], target_peak: float = 0.9) -> List[float]:
    """Peak-normalize audio to target_peak."""
    if not samples:
        return []
    peak = max(abs(x) for x in samples)
    if peak < 1e-8:
        return list(samples)
    scale = target_peak / peak
    return [x * scale for x in samples]


def resample_linear_cubic(
    samples: Sequence[float], src_rate: int, dst_rate: int = TARGET_SAMPLE_RATE
) -> List[float]:
    """Resample audio using Catmull-Rom cubic interpolation with light anti-aliasing."""
    if src_rate == dst_rate or not samples:
        return list(samples)

    work = list(samples)
    # Apply a simple low-pass filter when downsampling to reduce aliasing.
    if dst_rate < src_rate:
        cutoff = 0.45 * dst_rate / src_rate
        work = simple_lowpass(work, cutoff)

    n_src = len(work)
    n_dst = max(1, int(round(n_src * dst_rate / src_rate)))
    ratio = src_rate / dst_rate
    out: List[float] = [0.0] * n_dst

    for i in range(n_dst):
        pos = i * ratio
        idx = int(pos)
        t = pos - idx
        p0 = work[max(0, min(n_src - 1, idx - 1))]
        p1 = work[max(0, min(n_src - 1, idx))]
        p2 = work[max(0, min(n_src - 1, idx + 1))]
        p3 = work[max(0, min(n_src - 1, idx + 2))]
        # Catmull-Rom spline
        t2 = t * t
        t3 = t2 * t
        out[i] = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
    return out


def simple_lowpass(samples: Sequence[float], norm_cutoff: float) -> List[float]:
    """Zero-phase 2-pass single-pole RC low-pass filter (norm_cutoff in (0, 0.5))."""
    if not samples:
        return []
    fc = max(0.01, min(0.49, norm_cutoff))
    alpha = 1.0 - math.exp(-2.0 * math.pi * fc)
    n = len(samples)
    y = [0.0] * n
    acc = samples[0]
    for i in range(n):
        acc += alpha * (samples[i] - acc)
        y[i] = acc
    acc = y[-1]
    for i in range(n - 1, -1, -1):
        acc += alpha * (y[i] - acc)
        y[i] = acc
    return y


def pre_emphasis(samples: Sequence[float], coef: float = 0.97) -> List[float]:
    """First-order high-pass pre-emphasis filter: y[n] = x[n] - coef * x[n-1]."""
    if not samples:
        return []
    out = [samples[0]]
    prev = samples[0]
    for x in samples[1:]:
        out.append(x - coef * prev)
        prev = x
    return out


def de_emphasis(samples: Sequence[float], coef: float = 0.97) -> List[float]:
    """Inverse of pre-emphasis filter."""
    if not samples:
        return []
    out = [0.0] * len(samples)
    acc = 0.0
    for i, x in enumerate(samples):
        acc = x + coef * acc
        out[i] = acc
    return out


def rms_energy(frame: Sequence[float]) -> float:
    """Root-mean-square energy of a frame."""
    if not frame:
        return 0.0
    return math.sqrt(sum(x * x for x in frame) / len(frame))


def zero_crossing_rate(frame: Sequence[float]) -> float:
    """Fraction of adjacent sample pairs that cross zero."""
    n = len(frame)
    if n < 2:
        return 0.0
    crossings = 0
    prev = frame[0] >= 0.0
    for x in frame[1:]:
        cur = x >= 0.0
        if cur != prev:
            crossings += 1
            prev = cur
    return crossings / (n - 1)


def hann_window(length: int) -> List[float]:
    """Generate a Hann window of given length."""
    if length <= 1:
        return [1.0] * max(0, length)
    scale = 2.0 * math.pi / (length - 1)
    return [0.5 * (1.0 - math.cos(scale * i)) for i in range(length)]


def hamming_window(length: int) -> List[float]:
    """Generate a Hamming window of given length."""
    if length <= 1:
        return [1.0] * max(0, length)
    scale = 2.0 * math.pi / (length - 1)
    return [0.54 - 0.46 * math.cos(scale * i) for i in range(length)]


def soft_limit(x: float, drive: float = 1.0) -> float:
    """Smooth soft-clipping limiter using tanh."""
    return math.tanh(x * drive)


def hz_to_mel(hz: float) -> float:
    """Convert frequency in Hz to Mel scale."""
    return 2595.0 * math.log10(1.0 + max(0.0, hz) / 700.0)


def mel_to_hz(mel: float) -> float:
    """Convert Mel value back to Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def hz_to_semitones(hz: float, ref_hz: float = 100.0) -> float:
    """Convert frequency to semitones relative to ref_hz."""
    return 12.0 * math.log2(max(1e-6, hz) / max(1e-6, ref_hz))


def semitones_to_hz(st: float, ref_hz: float = 100.0) -> float:
    """Convert semitones offset relative to ref_hz back to Hz."""
    return ref_hz * (2.0 ** (st / 12.0))


def hz_to_note_name(hz: float) -> str:
    """Convert a pitch frequency in Hz to the nearest musical note name (e.g. A3)."""
    if hz <= 0:
        return "N/A"
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    midi = int(round(69.0 + 12.0 * math.log2(hz / 440.0)))
    octave = (midi // 12) - 1
    note = names[midi % 12]
    return f"{note}{octave}"


def trim_silence(
    samples: Sequence[float], sample_rate: int, threshold_db: float = -38.0
) -> List[float]:
    """Trim leading and trailing silence based on short-frame RMS energy."""
    if not samples:
        return []
    frame_len = max(1, int(0.02 * sample_rate))
    hop = max(1, frame_len // 2)
    threshold = 10.0 ** (threshold_db / 20.0)
    peak = max(abs(x) for x in samples)
    if peak < 1e-8:
        return []
    abs_thr = max(1e-5, peak * threshold)

    start_idx = None
    end_idx = None
    for pos in range(0, len(samples) - frame_len + 1, hop):
        e = rms_energy(samples[pos : pos + frame_len])
        if e >= abs_thr:
            if start_idx is None:
                start_idx = max(0, pos - hop)
            end_idx = min(len(samples), pos + frame_len + hop)
    if start_idx is None or end_idx is None:
        return list(samples)
    return list(samples[start_idx:end_idx])
