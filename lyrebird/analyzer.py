"""Voice note analyzer: extracts pitch contour, formants, vocal quality,
glottal source characteristics, and speaker timbre embedding from WAV audio.

Pure Python standard library only.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .audio import (
    TARGET_SAMPLE_RATE,
    hz_to_note_name,
    hz_to_semitones,
    normalize_audio,
    pre_emphasis,
    read_wav,
    remove_dc,
    resample_linear_cubic,
    rms_energy,
    trim_silence,
    zero_crossing_rate,
)
from .dsp import (
    build_mel_filterbank,
    compute_lpc,
    compute_mfcc,
    estimate_formants_from_lpc,
    lpc_inverse_filter,
    power_spectrum,
    spectral_features,
    yin_pitch,
)


def _median(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = max(0.0, min(1.0, pct / 100.0)) * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals: Sequence[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))


def _median_smooth(seq: Sequence[float], radius: int = 2) -> List[float]:
    n = len(seq)
    if n == 0:
        return []
    out: List[float] = []
    for i in range(n):
        if seq[i] <= 0.0:
            out.append(0.0)
            continue
        window = [
            seq[j]
            for j in range(max(0, i - radius), min(n, i + radius + 1))
            if seq[j] > 0.0
        ]
        out.append(_median(window) if window else seq[i])
    return out


@dataclass
class VoiceProfile:
    """Extracted pitch, vocal tract, glottal, and speaker embedding profile."""

    source_file: str
    duration_sec: float
    sample_rate: int
    # Pitch statistics (Hz & semitones)
    f0_median: float
    f0_mean: float
    f0_min: float
    f0_max: float
    f0_p10: float
    f0_p90: float
    f0_std_st: float  # pitch expressiveness in semitones
    # Vocal quality & prosody
    voiced_ratio: float
    hnr_db: float
    breathiness: float  # 0 (modal/clear) to 1 (very breathy)
    brightness: float  # 0 (dark/warm) to 1 (bright/crisp)
    spectral_centroid_hz: float
    spectral_rolloff_hz: float
    spectral_flatness: float
    spectral_tilt_db_oct: float
    jitter_pct: float
    shimmer_pct: float
    speaking_rate_sps: float  # estimated syllables per second
    energy_dynamic_db: float
    # Vocal tract & formants
    formants_hz: List[float]  # [F1, F2, F3, F4]
    formant_bws_hz: List[float]  # [B1, B2, B3, B4]
    vocal_tract_scale: float  # < 1 = shorter/higher formants, > 1 = longer/deeper
    # Timbre & source representations
    mean_mfcc: List[float]
    glottal_pulse: List[float]  # normalized single-cycle glottal residual shape (length 64)
    speaker_embedding: List[float]  # compact normalized vector for neural model conditioning
    # Time-series snapshot for visualization & adaptation
    pitch_contour_hz: List[float] = field(default_factory=list)
    voiced_frames_summary: List[List[float]] = field(default_factory=list)
    # AI classification labels (populated after VoiceClassifierMLP runs)
    predicted_register: str = ""
    predicted_register_conf: float = 0.0
    predicted_character: str = ""
    predicted_character_conf: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "VoiceProfile":
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


def build_speaker_embedding(
    f0_median: float,
    f0_std_st: float,
    vocal_tract_scale: float,
    breathiness: float,
    brightness: float,
    spectral_tilt: float,
    hnr_db: float,
    formants_hz: Sequence[float],
) -> List[float]:
    """Create a compact 8-dimensional normalized speaker embedding in [-1, 1].

    Shared identically across analyzer, neural training, adaptation, and synthesis.
    """
    f1 = formants_hz[0] if len(formants_hz) > 0 else 500.0
    f2 = formants_hz[1] if len(formants_hz) > 1 else 1500.0
    f3 = formants_hz[2] if len(formants_hz) > 2 else 2500.0

    def clamp(x: float) -> float:
        return max(-1.0, min(1.0, x))

    # Centered & scaled roughly onto [-1, 1]
    e0 = clamp((math.log2(max(55.0, f0_median) / 165.0)) / 1.1)  # pitch height
    e1 = clamp((f0_std_st - 3.0) / 3.0)  # pitch expressiveness
    e2 = clamp((vocal_tract_scale - 1.0) / 0.28)  # vocal tract length (gender/age timbre)
    e3 = clamp((breathiness - 0.35) / 0.45)  # breathiness
    e4 = clamp((brightness - 0.45) / 0.45)  # brightness
    e5 = clamp((spectral_tilt + 9.0) / 6.0)  # spectral tilt slope
    e6 = clamp((hnr_db - 14.0) / 10.0)  # harmonicity
    # Formant spacing summary
    avg_f_norm = ((f1 / 550.0) + (f2 / 1650.0) + (f3 / 2600.0)) / 3.0
    e7 = clamp((avg_f_norm - 1.0) / 0.35)
    return [round(v, 5) for v in (e0, e1, e2, e3, e4, e5, e6, e7)]


def _extract_glottal_pulse(
    voiced_residuals: Sequence[Tuple[List[float], float]], pulse_len: int = 64
) -> List[float]:
    """Build an average normalized single-cycle glottal residual pulse."""
    if not voiced_residuals:
        return _default_glottal_pulse(pulse_len)

    acc = [0.0] * pulse_len
    count = 0
    for res, period_samples in voiced_residuals[:80]:
        p = int(round(period_samples))
        if p < 18 or p > len(res) - 4:
            continue
        # Locate strongest impulse inside the frame to align cycles consistently
        search_end = min(len(res) - p, p * 2)
        if search_end <= 1:
            continue
        peak_idx = max(range(search_end), key=lambda i: abs(res[i]))
        sign = 1.0 if res[peak_idx] >= 0.0 else -1.0
        # Start slightly before the glottal closure peak
        start = max(0, min(len(res) - p, peak_idx - int(0.18 * p)))
        seg = res[start : start + p]
        if len(seg) < p:
            continue
        # Normalize segment
        peak = max(abs(x) for x in seg)
        if peak < 1e-6:
            continue
        for i in range(pulse_len):
            pos = i * (p - 1) / float(pulse_len - 1)
            idx = int(pos)
            frac = pos - idx
            nxt = min(p - 1, idx + 1)
            val = (seg[idx] * (1.0 - frac) + seg[nxt] * frac) * (sign / peak)
            acc[i] += val
        count += 1

    if count < 3:
        return _default_glottal_pulse(pulse_len)

    avg = [x / count for x in acc]
    # Remove DC and normalize peak
    dc = sum(avg) / len(avg)
    avg = [x - dc for x in avg]
    peak = max(abs(x) for x in avg)
    if peak < 1e-6:
        return _default_glottal_pulse(pulse_len)
    return [round(x / peak, 5) for x in avg]


def _default_glottal_pulse(pulse_len: int = 64) -> List[float]:
    """Fallback LF-inspired glottal flow derivative pulse."""
    pulse: List[float] = []
    for i in range(pulse_len):
        t = i / float(pulse_len)
        if t < 0.42:
            # Smooth glottal opening phase
            val = 0.55 * math.sin(math.pi * t / 0.42) ** 1.3
        elif t < 0.54:
            # Rapid glottal closure phase (dominant negative excitation spike)
            u = (t - 0.42) / 0.12
            val = -math.sin(math.pi * u)
        else:
            # Return phase
            u = (t - 0.54) / 0.46
            val = -0.18 * math.exp(-5.0 * u) * math.cos(math.pi * 0.5 * u)
        pulse.append(val)
    dc = sum(pulse) / len(pulse)
    pulse = [x - dc for x in pulse]
    peak = max(abs(x) for x in pulse)
    return [round(x / max(peak, 1e-6), 5) for x in pulse]


def _estimate_speaking_rate(energies: Sequence[float], hop_sec: float) -> float:
    """Estimate syllable rate (syllables/sec) by counting smoothed RMS energy peaks."""
    if len(energies) < 8:
        return 3.5
    # Smooth with a 5-frame triangular kernel
    sm: List[float] = []
    for i in range(len(energies)):
        w = energies[max(0, i - 2) : min(len(energies), i + 3)]
        sm.append(sum(w) / len(w))
    peak_e = max(sm)
    if peak_e < 1e-5:
        return 0.0
    thr = 0.22 * peak_e
    min_gap = max(1, int(round(0.11 / hop_sec)))  # >= 110 ms between syllables
    peaks = 0
    last_idx = -min_gap
    for i in range(1, len(sm) - 1):
        if sm[i] >= thr and sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]:
            if i - last_idx >= min_gap:
                peaks += 1
                last_idx = i
    duration = len(energies) * hop_sec
    if duration < 0.25:
        return 3.5
    return max(1.0, min(8.5, peaks / duration))


def analyze_audio(
    samples: Sequence[float],
    sample_rate: int = TARGET_SAMPLE_RATE,
    source_name: str = "<audio>",
) -> VoiceProfile:
    """Analyze mono PCM samples and extract a comprehensive VoiceProfile."""
    if not samples:
        raise ValueError("Cannot analyze empty audio.")

    x = remove_dc(samples)
    if sample_rate != TARGET_SAMPLE_RATE:
        x = resample_linear_cubic(x, sample_rate, TARGET_SAMPLE_RATE)
        sample_rate = TARGET_SAMPLE_RATE

    x = trim_silence(x, sample_rate)
    if len(x) < int(0.15 * sample_rate):
        raise ValueError("Audio is too short or silent after trimming (need >= 0.15 s of speech).")

    x = normalize_audio(x, target_peak=0.92)
    duration_sec = len(x) / float(sample_rate)

    # Fast path: persistent Java 17 HotSpot JIT DSP engine (10x-30x faster)
    from .accel import analyze_fast
    fast = analyze_fast(x, sample_rate)
    if fast is not None:
        vtl_scale = fast["vocal_tract_scale"]
        speaker_emb = build_speaker_embedding(
            f0_median=fast["f0_median"],
            f0_std_st=fast["f0_std_st"],
            vocal_tract_scale=vtl_scale,
            breathiness=fast["breathiness"],
            brightness=fast["brightness"],
            spectral_tilt=fast["spectral_tilt_db_oct"],
            hnr_db=fast["hnr_db"],
            formants_hz=fast["formants_hz"],
        )
        return VoiceProfile(
            source_file=str(source_name),
            duration_sec=round(duration_sec, 3),
            sample_rate=sample_rate,
            f0_median=round(fast["f0_median"], 2),
            f0_mean=round(fast["f0_mean"], 2),
            f0_min=round(fast["f0_min"], 2),
            f0_max=round(fast["f0_max"], 2),
            f0_p10=round(fast["f0_p10"], 2),
            f0_p90=round(fast["f0_p90"], 2),
            f0_std_st=round(fast["f0_std_st"], 2),
            voiced_ratio=round(fast["voiced_ratio"], 3),
            hnr_db=round(fast["hnr_db"], 2),
            breathiness=round(fast["breathiness"], 3),
            brightness=round(fast["brightness"], 3),
            spectral_centroid_hz=round(fast["spectral_centroid_hz"], 1),
            spectral_rolloff_hz=round(fast["spectral_rolloff_hz"], 1),
            spectral_flatness=round(fast["spectral_flatness"], 4),
            spectral_tilt_db_oct=round(fast["spectral_tilt_db_oct"], 2),
            jitter_pct=round(fast["jitter_pct"], 3),
            shimmer_pct=round(fast["shimmer_pct"], 3),
            speaking_rate_sps=round(fast["speaking_rate_sps"], 2),
            energy_dynamic_db=round(fast["energy_dynamic_db"], 2),
            formants_hz=[round(v, 1) for v in fast["formants_hz"]],
            formant_bws_hz=[round(v, 1) for v in fast["formant_bws_hz"]],
            vocal_tract_scale=round(vtl_scale, 3),
            mean_mfcc=[round(v, 4) for v in fast["mean_mfcc"]],
            glottal_pulse=[round(v, 5) for v in fast["glottal_pulse"]],
            speaker_embedding=speaker_emb,
            pitch_contour_hz=[round(v, 1) for v in fast["pitch_contour_hz"]],
            voiced_frames_summary=fast["voiced_frames_summary"],
        )

    # Analysis framing: 40 ms window (good for pitch & LPC at 16 kHz), 15 ms hop
    frame_len = int(0.040 * sample_rate)  # 640
    hop_len = int(0.015 * sample_rate)  # 240
    hop_sec = hop_len / float(sample_rate)
    n_fft = 1024
    mel_bank = build_mel_filterbank(sample_rate, n_fft=n_fft, n_mels=20)
    x_pe = pre_emphasis(x, coef=0.95)

    frame_energies: List[float] = []
    frame_f0: List[float] = []
    frame_conf: List[float] = []
    frame_hnr: List[float] = []
    frame_zcr: List[float] = []
    centroids: List[float] = []
    rolloffs: List[float] = []
    flatnesses: List[float] = []
    tilts: List[float] = []
    mfccs_all: List[List[float]] = []

    f1_vals: List[float] = []
    f2_vals: List[float] = []
    f3_vals: List[float] = []
    f4_vals: List[float] = []
    b1_vals: List[float] = []
    b2_vals: List[float] = []
    b3_vals: List[float] = []
    b4_vals: List[float] = []

    voiced_residuals: List[Tuple[List[float], float]] = []
    voiced_frames_summary: List[List[float]] = []

    # First pass: compute global RMS to set adaptive speech activity threshold
    for pos in range(0, len(x) - frame_len + 1, hop_len):
        frame_energies.append(rms_energy(x[pos : pos + frame_len]))

    peak_rms = max(frame_energies) if frame_energies else 1e-6
    active_thr = max(0.015, 0.14 * peak_rms)
    voiced_thr = max(0.02, 0.18 * peak_rms)

    voiced_amps: List[float] = []
    voiced_f0_raw: List[float] = []

    f_idx = 0
    for pos in range(0, len(x) - frame_len + 1, hop_len):
        frame = x[pos : pos + frame_len]
        frame_pe = x_pe[pos : pos + frame_len]
        e = frame_energies[f_idx]
        f_idx += 1

        zcr = zero_crossing_rate(frame)
        frame_zcr.append(zcr)

        if e < active_thr:
            frame_f0.append(0.0)
            frame_conf.append(0.0)
            frame_hnr.append(0.0)
            continue

        f0, conf, hnr = yin_pitch(frame, sample_rate, f0_min=60.0, f0_max=500.0, threshold=0.20)
        is_voiced = f0 > 0.0 and e >= voiced_thr and zcr < 0.35 and conf >= 0.50

        if is_voiced:
            frame_f0.append(f0)
            frame_conf.append(conf)
            frame_hnr.append(hnr)
            voiced_f0_raw.append(f0)
            voiced_amps.append(e)

            # Spectral & vocal quality metrics on voiced speech
            cent, roll, flat, tilt = spectral_features(frame, sample_rate, n_fft=n_fft)
            centroids.append(cent)
            rolloffs.append(roll)
            flatnesses.append(flat)
            tilts.append(tilt)

            ps = power_spectrum(frame, n_fft=n_fft)
            mfccs_all.append(compute_mfcc(ps, mel_bank, n_mfcc=12))

            # LPC vocal tract & formant extraction (order 18 is ideal for 16 kHz)
            a, gain = compute_lpc(frame_pe, order=18)
            formants = estimate_formants_from_lpc(a, gain, sample_rate, n_fft=512)
            # Store frame summary for neural speaker adaptation:
            # [f0_hz, e, hnr, f1, f2, f3, b1, b2, b3, tilt]
            if len(formants) >= 3:
                f1, b1 = formants[0]
                f2, b2 = formants[1]
                f3, b3 = formants[2]
                if 200 <= f1 <= 1150 and 650 <= f2 <= 2900 and 1600 <= f3 <= 4000:
                    f1_vals.append(f1)
                    f2_vals.append(f2)
                    f3_vals.append(f3)
                    b1_vals.append(b1)
                    b2_vals.append(b2)
                    b3_vals.append(b3)
                    if len(formants) >= 4 and 2700 <= formants[3][0] <= 4600:
                        f4_vals.append(formants[3][0])
                        b4_vals.append(formants[3][1])
                    if len(voiced_frames_summary) < 120:
                        voiced_frames_summary.append(
                            [round(f0, 2), round(e, 4), round(hnr, 2),
                             round(f1, 1), round(f2, 1), round(f3, 1),
                             round(b1, 1), round(b2, 1), round(b3, 1),
                             round(tilt, 2)]
                        )

            # Collect pitch-synchronous LPC residual for glottal pulse modeling
            if conf > 0.72 and len(voiced_residuals) < 80:
                res = lpc_inverse_filter(frame_pe, a)
                voiced_residuals.append((res, sample_rate / f0))
        else:
            frame_f0.append(0.0)
            frame_conf.append(conf)
            frame_hnr.append(0.0)

    # Smooth F0 contour to suppress octave spikes
    smoothed_f0 = _median_smooth(frame_f0, radius=2)
    valid_f0 = [f for f in smoothed_f0 if f > 0.0]

    # Secondary octave-outlier filter around median
    if valid_f0:
        med0 = _median(valid_f0)
        inliers = [f for f in valid_f0 if 0.60 * med0 <= f <= 1.65 * med0]
        if len(inliers) >= max(3, len(valid_f0) // 2):
            valid_f0 = inliers
            smoothed_f0 = [
                f if (f == 0.0 or (0.60 * med0 <= f <= 1.65 * med0)) else 0.0
                for f in smoothed_f0
            ]

    active_frames = sum(1 for e in frame_energies if e >= active_thr)
    voiced_ratio = len(valid_f0) / float(max(1, active_frames))

    if valid_f0:
        f0_median = _median(valid_f0)
        f0_mean = _mean(valid_f0)
        f0_min = min(valid_f0)
        f0_max = max(valid_f0)
        f0_p10 = _percentile(valid_f0, 10.0)
        f0_p90 = _percentile(valid_f0, 90.0)
        st_vals = [hz_to_semitones(f, f0_median) for f in valid_f0]
        f0_std_st = _std(st_vals)
    else:
        f0_median = f0_mean = 150.0
        f0_min = f0_p10 = 130.0
        f0_max = f0_p90 = 175.0
        f0_std_st = 2.0

    # Jitter & Shimmer computed across steady voiced frame pairs (ignoring sharp syllable onsets/offsets)
    jitter_diffs: List[float] = []
    prev_f = 0.0
    for f in smoothed_f0:
        if f > 0.0 and prev_f > 0.0:
            ratio = f / prev_f
            if 0.85 <= ratio <= 1.18:
                p_cur = 1.0 / f
                p_prv = 1.0 / prev_f
                jitter_diffs.append(abs(p_cur - p_prv) / (0.5 * (p_cur + p_prv)))
        prev_f = f
    jitter_pct = min(6.0, 100.0 * _mean(jitter_diffs)) if jitter_diffs else 0.6

    shimmer_diffs: List[float] = []
    for i in range(1, len(voiced_amps)):
        a0, a1 = voiced_amps[i - 1], voiced_amps[i]
        rel = abs(a1 - a0) / max(1e-6, 0.5 * (a0 + a1))
        if rel < 0.25:  # skip consonant-to-vowel step jumps
            shimmer_diffs.append(rel)
    shimmer_pct = min(12.0, 100.0 * _mean(shimmer_diffs)) if shimmer_diffs else 2.8

    hnr_vals = [h for h in frame_hnr if h > 0.0]
    hnr_db = _median(hnr_vals) if hnr_vals else 12.0

    centroid_hz = _median(centroids) if centroids else 1600.0
    rolloff_hz = _median(rolloffs) if rolloffs else 3400.0
    flatness = _median(flatnesses) if flatnesses else 0.08
    tilt_db = _median(tilts) if tilts else -9.0

    # Derived perceptual indices in [0, 1]
    breathiness = max(0.0, min(1.0, (19.0 - hnr_db) / 18.0 + 0.35 * flatness))
    brightness = max(0.0, min(1.0, (centroid_hz - 550.0) / 1700.0))

    # Dynamic range of active speech frames
    active_e = [e for e in frame_energies if e >= active_thr]
    if active_e:
        e_p90 = _percentile(active_e, 90.0)
        e_p10 = _percentile(active_e, 10.0)
        energy_dynamic_db = 20.0 * math.log10(max(1e-4, e_p90) / max(1e-4, e_p10))
    else:
        energy_dynamic_db = 12.0

    speaking_rate = _estimate_speaking_rate(frame_energies, hop_sec)

    # Median formants & bandwidths
    f1 = _median(f1_vals) if f1_vals else 520.0
    f2 = _median(f2_vals) if f2_vals else 1550.0
    f3 = _median(f3_vals) if f3_vals else 2550.0
    f4 = _median(f4_vals) if f4_vals else min(4200.0, f3 * 1.38)

    b1 = _median(b1_vals) if b1_vals else 95.0
    b2 = _median(b2_vals) if b2_vals else 130.0
    b3 = _median(b3_vals) if b3_vals else 190.0
    b4 = _median(b4_vals) if b4_vals else 260.0

    # Estimate vocal tract scale relative to running-speech neutral adult formants
    # (median voiced speech including liquids/nasals/vowels averages ~F1=445, F2=1260, F3=2530).
    # Higher formants => shorter vocal tract => scale < 1.
    ratio_f1 = 445.0 / max(260.0, f1)
    ratio_f2 = 1260.0 / max(750.0, f2)
    ratio_f3 = 2530.0 / max(1750.0, f3)
    # Weight F3 most heavily because it is least sensitive to vowel identity
    vtl_scale = max(0.70, min(1.30, 0.15 * ratio_f1 + 0.30 * ratio_f2 + 0.55 * ratio_f3))

    # Mean MFCC vector
    if mfccs_all:
        n_mfcc = len(mfccs_all[0])
        mean_mfcc = [round(_mean([row[i] for row in mfccs_all]), 4) for i in range(n_mfcc)]
    else:
        mean_mfcc = [0.0] * 12

    glottal_pulse = _extract_glottal_pulse(voiced_residuals, pulse_len=64)

    speaker_emb = build_speaker_embedding(
        f0_median=f0_median,
        f0_std_st=f0_std_st,
        vocal_tract_scale=vtl_scale,
        breathiness=breathiness,
        brightness=brightness,
        spectral_tilt=tilt_db,
        hnr_db=hnr_db,
        formants_hz=[f1, f2, f3, f4],
    )

    # Downsample pitch contour to at most 80 points for compact display & JSON
    step = max(1, len(smoothed_f0) // 80)
    pitch_contour = [round(smoothed_f0[i], 1) for i in range(0, len(smoothed_f0), step)]

    return VoiceProfile(
        source_file=str(source_name),
        duration_sec=round(duration_sec, 3),
        sample_rate=sample_rate,
        f0_median=round(f0_median, 2),
        f0_mean=round(f0_mean, 2),
        f0_min=round(f0_min, 2),
        f0_max=round(f0_max, 2),
        f0_p10=round(f0_p10, 2),
        f0_p90=round(f0_p90, 2),
        f0_std_st=round(f0_std_st, 2),
        voiced_ratio=round(voiced_ratio, 3),
        hnr_db=round(hnr_db, 2),
        breathiness=round(breathiness, 3),
        brightness=round(brightness, 3),
        spectral_centroid_hz=round(centroid_hz, 1),
        spectral_rolloff_hz=round(rolloff_hz, 1),
        spectral_flatness=round(flatness, 4),
        spectral_tilt_db_oct=round(tilt_db, 2),
        jitter_pct=round(jitter_pct, 3),
        shimmer_pct=round(shimmer_pct, 3),
        speaking_rate_sps=round(speaking_rate, 2),
        energy_dynamic_db=round(energy_dynamic_db, 2),
        formants_hz=[round(f1, 1), round(f2, 1), round(f3, 1), round(f4, 1)],
        formant_bws_hz=[round(b1, 1), round(b2, 1), round(b3, 1), round(b4, 1)],
        vocal_tract_scale=round(vtl_scale, 3),
        mean_mfcc=mean_mfcc,
        glottal_pulse=glottal_pulse,
        speaker_embedding=speaker_emb,
        pitch_contour_hz=pitch_contour,
        voiced_frames_summary=voiced_frames_summary,
    )


def analyze_wav(path: str | Path) -> VoiceProfile:
    """Load a WAV file and return its extracted VoiceProfile."""
    p = Path(path)
    samples, sr = read_wav(p)
    return analyze_audio(samples, sample_rate=sr, source_name=p.name)


def render_pitch_ascii(contour_hz: Sequence[float], width: int = 56, height: int = 9) -> str:
    """Render an ASCII pitch contour plot for terminal inspection."""
    voiced = [f for f in contour_hz if f > 0.0]
    if not voiced:
        return "  (no voiced pitch frames detected)"
    lo = min(voiced) * 0.92
    hi = max(voiced) * 1.08
    if hi - lo < 10.0:
        lo -= 10.0
        hi += 10.0

    cols = min(width, len(contour_hz))
    grid = [[" " for _ in range(cols)] for _ in range(height)]
    for c in range(cols):
        src_idx = int(c * len(contour_hz) / max(1, cols))
        f = contour_hz[min(len(contour_hz) - 1, src_idx)]
        if f > 0.0:
            norm = (f - lo) / (hi - lo)
            row = int(round((1.0 - max(0.0, min(1.0, norm))) * (height - 1)))
            grid[row][c] = "●"
        else:
            grid[height - 1][c] = "·"

    lines: List[str] = []
    for r in range(height):
        val = hi - (hi - lo) * r / max(1, height - 1)
        label = f"{val:5.0f} Hz │" if r in (0, height // 2, height - 1) else "         │"
        lines.append(label + "".join(grid[r]))
    lines.append("         └" + "─" * cols)
    return "\n".join(lines)


def format_profile_report(profile: VoiceProfile) -> str:
    """Format a readable multi-line analysis report for a VoiceProfile."""
    note_med = hz_to_note_name(profile.f0_median)
    note_lo = hz_to_note_name(profile.f0_p10)
    note_hi = hz_to_note_name(profile.f0_p90)
    f1, f2, f3, f4 = profile.formants_hz
    lines = [
        f"╔══ LyreBird Voice Profile: {profile.source_file} ══╗",
        f"  Duration        : {profile.duration_sec:.2f} s ({profile.sample_rate} Hz)",
        f"  Pitch (median)  : {profile.f0_median:.1f} Hz ({note_med})",
        f"  Pitch range     : {profile.f0_p10:.1f} Hz ({note_lo}) – {profile.f0_p90:.1f} Hz ({note_hi})  [std: {profile.f0_std_st:.2f} st]",
        f"  Voiced ratio    : {profile.voiced_ratio * 100:.1f}%   Speaking rate: {profile.speaking_rate_sps:.2f} syl/s",
        f"  HNR / Breath    : {profile.hnr_db:.1f} dB  |  breathiness: {profile.breathiness:.2f}  |  brightness: {profile.brightness:.2f}",
        f"  Spectral tilt   : {profile.spectral_tilt_db_oct:.2f} dB/oct  |  centroid: {profile.spectral_centroid_hz:.0f} Hz",
        f"  Jitter / Shimmer: {profile.jitter_pct:.2f}%  /  {profile.shimmer_pct:.2f}%",
        f"  Formants        : F1={f1:.0f} Hz  F2={f2:.0f} Hz  F3={f3:.0f} Hz  F4={f4:.0f} Hz",
        f"  Vocal tract     : {profile.vocal_tract_scale:.3f}x neutral adult length",
    ]
    if profile.predicted_register:
        lines.append(
            f"  AI Register     : {profile.predicted_register} ({profile.predicted_register_conf * 100:.1f}% confidence)"
        )
    if profile.predicted_character:
        lines.append(
            f"  AI Character    : {profile.predicted_character} ({profile.predicted_character_conf * 100:.1f}% confidence)"
        )
    lines.append("")
    lines.append("  Pitch Contour:")
    lines.append(render_pitch_ascii(profile.pitch_contour_hz))
    return "\n".join(lines)
