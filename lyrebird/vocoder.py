"""From-scratch Source-Filter Formant Vocoder in pure Python.

Synthesizes 16 kHz mono PCM speech from neural acoustic predictions and a
reference VoiceProfile (pitch, F0 expressiveness, breathiness, jitter/shimmer,
glottal pulse wave shape, spectral tilt, and formant scaling).

Zero external libraries. Zero APIs.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from .analyzer import VoiceProfile, _default_glottal_pulse
from .audio import TARGET_SAMPLE_RATE, normalize_audio, semitones_to_hz, soft_limit
from .g2p import AFFRICATES, FRICATIVES, NASALS, STOPS, VOWELS


class _BiquadResonator:
    """Second-order digital formant bandpass resonator (Direct Form II transposed)."""

    __slots__ = ("b0", "a1", "a2", "z1", "z2")

    def __init__(self) -> None:
        self.b0 = 0.0
        self.a1 = 0.0
        self.a2 = 0.0
        self.z1 = 0.0
        self.z2 = 0.0

    def configure(self, freq_hz: float, bw_hz: float, sample_rate: int, gain: float = 1.0) -> None:
        fc = max(60.0, min(sample_rate * 0.46, freq_hz))
        bw = max(25.0, min(1400.0, bw_hz))
        r = math.exp(-math.pi * bw / sample_rate)
        theta = 2.0 * math.pi * fc / sample_rate
        self.a1 = -2.0 * r * math.cos(theta)
        self.a2 = r * r
        # Unity peak-ish gain scaling
        self.b0 = (1.0 - r) * math.sqrt(max(0.05, 1.0 - 2.0 * r * math.cos(2.0 * theta) + r * r)) * gain

    def process(self, x: float) -> float:
        y = self.b0 * x + self.z1
        self.z1 = -self.a1 * y + self.z2
        self.z2 = -self.a2 * y
        return y


# Bandpass noise shaping profiles for fricatives, affricates, and plosive bursts:
# (center_hz, bw_hz, gain)
_NOISE_SHAPING: Dict[str, Tuple[float, float, float]] = {
    "S":  (5400.0, 1500.0, 0.90),
    "Z":  (5000.0, 1500.0, 0.72),
    "SH": (2850.0,  950.0, 0.95),
    "ZH": (2750.0,  950.0, 0.72),
    "CH": (3100.0, 1050.0, 0.92),
    "JH": (2900.0, 1050.0, 0.72),
    "F":  (3400.0, 2000.0, 0.55),
    "V":  (2800.0, 1700.0, 0.42),
    "TH": (3900.0, 2100.0, 0.50),
    "DH": (3000.0, 1600.0, 0.40),
    "HH": (1500.0, 1100.0, 0.62),
    "P":  (1400.0,  950.0, 0.75),
    "B":  (1000.0,  800.0, 0.48),
    "T":  (3700.0, 1300.0, 0.85),
    "D":  (3100.0, 1200.0, 0.52),
    "K":  (2100.0,  900.0, 0.82),
    "G":  (1750.0,  850.0, 0.50),
}


def _cosine_lerp(a: float, b: float, t: float) -> float:
    u = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, t))))
    return a + (b - a) * u


def _build_glottal_table(profile: VoiceProfile) -> List[float]:
    """Blend extracted speaker glottal residual with clean LF prototype for smooth timbre."""
    lf = _default_glottal_pulse(64)
    spk = profile.glottal_pulse
    if len(spk) != 64:
        return lf
    # Moderate blend keeps speaker character while avoiding noisy artifacts
    blended = [0.42 * spk[i] + 0.58 * lf[i] for i in range(64)]
    dc = sum(blended) / 64.0
    blended = [x - dc for x in blended]
    peak = max(abs(x) for x in blended)
    return [x / max(1e-6, peak) for x in blended]


def synthesize_sequence(
    acoustic_seq: Sequence[Dict],
    profile: VoiceProfile,
    sample_rate: int = TARGET_SAMPLE_RATE,
    seed: int = 1234,
) -> List[float]:
    """Synthesize a full PCM utterance from predicted phoneme acoustics & VoiceProfile."""
    if not acoustic_seq:
        return []

    rng = random.Random(seed)
    glottal_tbl = _build_glottal_table(profile)
    tbl_len = len(glottal_tbl)

    f0_base = max(62.0, min(420.0, profile.f0_median))
    breath_amt = max(0.02, min(0.65, profile.breathiness))
    jitter_amt = max(0.002, min(0.025, profile.jitter_pct / 100.0 * 0.7))
    shimmer_amt = max(0.01, min(0.10, profile.shimmer_pct / 100.0 * 0.6))

    # Fast path: persistent Java 17 HotSpot JIT vocoder engine
    from .accel import (
        FLAG_AFFRICATE,
        FLAG_DIPHTHONG,
        FLAG_FRIC,
        FLAG_NASAL,
        FLAG_SIL,
        FLAG_STOP,
        FLAG_VOWEL,
        vocode_fast,
    )
    packed_segs: List[Tuple] = []
    for seg in acoustic_seq:
        sym = seg["symbol"]
        fl = 0
        if sym in {"SIL", "SP"}:
            fl |= FLAG_SIL
        if sym in STOPS:
            fl |= FLAG_STOP
        if sym in AFFRICATES:
            fl |= FLAG_AFFRICATE
        if sym in NASALS:
            fl |= FLAG_NASAL
        if sym in VOWELS:
            fl |= FLAG_VOWEL
        if sym in FRICATIVES:
            fl |= FLAG_FRIC
        has_diph = "f1_end" in seg
        if has_diph:
            fl |= FLAG_DIPHTHONG
        nc, nbw, ngain = _NOISE_SHAPING.get(sym, (2200.0, 1400.0, 0.45))
        packed_segs.append((
            fl,
            float(seg["dur_ms"]),
            float(seg["f1"]), float(seg["f2"]), float(seg["f3"]), float(seg["f4"]),
            float(seg.get("f1_end", seg["f1"])),
            float(seg.get("f2_end", seg["f2"])),
            float(seg.get("f3_end", seg["f3"])),
            float(seg["b1"]), float(seg["b2"]), float(seg["b3"]), float(seg["b4"]),
            float(seg["voicing"]), float(seg["pitch_delta_st"]),
            float(seg["energy"]), float(seg["noise"]),
            float(nc), float(nbw), float(ngain),
        ))
    fast_pcm = vocode_fast(
        sample_rate, f0_base, breath_amt, profile.jitter_pct, profile.shimmer_pct,
        profile.spectral_tilt_db_oct, profile.vocal_tract_scale, seed, glottal_tbl, packed_segs,
    )
    if fast_pcm is not None:
        return fast_pcm

    # Spectral tilt & lip-radiation balance from reference voice profile.
    # Real human speech radiates at +6 dB/oct from the lips; blending a first-difference
    # lip radiation lift gives clear, natural vocal presence instead of muffled audio.
    tilt_norm = max(0.0, min(1.0, (profile.spectral_tilt_db_oct + 13.0) / 9.0))
    lip_lift = 0.28 + 0.58 * tilt_norm  # higher = brighter/crisper
    prev_vt_raw = 0.0

    # 4 parallel vocal-tract resonators + nasal murmur + fricative noise shaper
    r_f1 = _BiquadResonator()
    r_f2 = _BiquadResonator()
    r_f3 = _BiquadResonator()
    r_f4 = _BiquadResonator()
    r_nasal = _BiquadResonator()
    r_noise = _BiquadResonator()
    r_nasal.configure(265.0, 95.0, sample_rate, gain=0.95)

    out: List[float] = []
    phase = 0.0
    tilt_state = 0.0
    shimmer_cur = 1.0
    jitter_cur = 1.0
    prev_f0_hz = f0_base
    sub_frame = 40  # update resonator coefficients every 2.5 ms for smooth glides
    n_seq = len(acoustic_seq)

    # Smooth formant targets across sequence
    def get_formants(item: Dict, t: float) -> Tuple[float, float, float, float]:
        f1, f2, f3, f4 = item["f1"], item["f2"], item["f3"], item["f4"]
        if "f1_end" in item:
            f1 = _cosine_lerp(f1, item["f1_end"], t)
            f2 = _cosine_lerp(f2, item["f2_end"], t)
            f3 = _cosine_lerp(f3, item["f3_end"], t)
        return f1, f2, f3, f4

    global_sample = 0
    for idx, seg in enumerate(acoustic_seq):
        sym = seg["symbol"]
        dur_ms = max(16.0, float(seg["dur_ms"]))
        n_samp = max(16, int(round(dur_ms * 0.001 * sample_rate)))

        if sym in {"SIL", "SP"}:
            # Decay resonator tails smoothly into silence
            for _ in range(n_samp):
                y = (
                    0.40 * r_f1.process(0.0)
                    + 0.34 * r_f2.process(0.0)
                    + 0.20 * r_f3.process(0.0)
                    + 0.08 * r_f4.process(0.0)
                )
                rad = y - lip_lift * prev_vt_raw
                prev_vt_raw = y
                tilt_state += 0.72 * (rad - tilt_state)
                out.append(tilt_state * 0.35)
                global_sample += 1
            continue

        prev_seg = acoustic_seq[idx - 1] if idx > 0 else seg
        next_seg = acoustic_seq[idx + 1] if idx + 1 < n_seq else seg
        prev_is_speech = prev_seg["symbol"] not in {"SIL", "SP"}
        next_is_speech = next_seg["symbol"] not in {"SIL", "SP"}

        p_f1, p_f2, p_f3, p_f4 = get_formants(prev_seg, 1.0)
        n_f1, n_f2, n_f3, n_f4 = get_formants(next_seg, 0.0)

        target_f0_hz = semitones_to_hz(seg["pitch_delta_st"], f0_base)
        target_f0_hz = max(58.0, min(460.0, target_f0_hz))
        voi_base = seg["voicing"]
        eng_base = seg["energy"]
        noi_base = seg["noise"]

        b1, b2, b3, b4 = seg["b1"], seg["b2"], seg["b3"], seg["b4"]
        is_stop = sym in STOPS
        is_affricate = sym in AFFRICATES
        is_nasal = sym in NASALS
        is_vowel = sym in VOWELS
        is_fric = sym in FRICATIVES

        if sym in _NOISE_SHAPING:
            nc, nbw, ngain = _NOISE_SHAPING[sym]
            # Scale fricative resonance mildly with vocal tract size (shorter tract = crisper sibilant)
            nc_scaled = max(900.0, min(7200.0, nc / (0.35 + 0.65 * profile.vocal_tract_scale)))
            r_noise.configure(nc_scaled, nbw, sample_rate, gain=ngain)
        else:
            r_noise.configure(2200.0, 1400.0, sample_rate, gain=0.45)

        for i in range(n_samp):
            t = i / float(max(1, n_samp - 1))

            # Coarticulate formants smoothly at segment boundaries
            c_f1, c_f2, c_f3, c_f4 = get_formants(seg, t)
            if prev_is_speech and t < 0.24:
                blend = (0.24 - t) / 0.24 * 0.45
                f1 = c_f1 * (1.0 - blend) + p_f1 * blend
                f2 = c_f2 * (1.0 - blend) + p_f2 * blend
                f3 = c_f3 * (1.0 - blend) + p_f3 * blend
                f4 = c_f4 * (1.0 - blend) + p_f4 * blend
            elif next_is_speech and t > 0.76:
                blend = (t - 0.76) / 0.24 * 0.45
                f1 = c_f1 * (1.0 - blend) + n_f1 * blend
                f2 = c_f2 * (1.0 - blend) + n_f2 * blend
                f3 = c_f3 * (1.0 - blend) + n_f3 * blend
                f4 = c_f4 * (1.0 - blend) + n_f4 * blend
            else:
                f1, f2, f3, f4 = c_f1, c_f2, c_f3, c_f4

            # Envelope shaping by phoneme manner
            if is_stop:
                if t < 0.45:
                    # Closure phase (quiet, voiced murmur if B/D/G)
                    env = 0.22 * voi_base
                    burst_gate = 0.0
                elif t < 0.62:
                    # Release burst
                    u = (t - 0.45) / 0.17
                    env = 0.95 * math.sin(math.pi * u) ** 0.7
                    burst_gate = 1.0
                else:
                    # Aspiration / VOT ramp into following vowel
                    u = (t - 0.62) / 0.38
                    env = 0.45 * (1.0 - 0.65 * u)
                    burst_gate = (1.0 - u) * 0.75
            elif is_affricate:
                if t < 0.25:
                    env = 0.16 * voi_base
                    burst_gate = 0.0
                elif t < 0.40:
                    env = 0.95
                    burst_gate = 1.0
                else:
                    env = 0.85 * (1.0 - 0.45 * ((t - 0.40) / 0.60))
                    burst_gate = 0.90
            else:
                attack = min(1.0, t / 0.12) if not prev_is_speech else min(1.0, t / 0.06)
                release = min(1.0, (1.0 - t) / 0.14) if not next_is_speech else min(1.0, (1.0 - t) / 0.06)
                env = max(0.05, math.sin(0.5 * math.pi * min(attack, release)))
                burst_gate = 1.0

            # Smooth F0 contour + subtle natural micro-drift/vibrato
            vib = 1.0 + 0.0055 * math.sin(2.0 * math.pi * 5.2 * (global_sample / sample_rate))
            cur_f0 = _cosine_lerp(prev_f0_hz, target_f0_hz, min(1.0, t * 2.2)) * vib * jitter_cur

            # Update biquad formant filters periodically
            if i % sub_frame == 0:
                r_f1.configure(f1, b1, sample_rate, gain=1.05)
                r_f2.configure(f2, b2, sample_rate, gain=0.82)
                r_f3.configure(f3, b3, sample_rate, gain=0.45)
                r_f4.configure(f4, b4, sample_rate, gain=0.22)

            # Glottal pulse oscillator (interpolated lookup from speaker-blended pulse table)
            phase += cur_f0 / sample_rate
            if phase >= 1.0:
                phase -= 1.0
                # Cycle-level jitter & shimmer perturbations matching analyzed voice note
                jitter_cur = 1.0 + rng.gauss(0.0, jitter_amt)
                shimmer_cur = max(0.75, min(1.25, 1.0 + rng.gauss(0.0, shimmer_amt)))

            tbl_pos = phase * tbl_len
            ti = int(tbl_pos) % tbl_len
            tn = (ti + 1) % tbl_len
            tf = tbl_pos - int(tbl_pos)
            glottal = (glottal_tbl[ti] * (1.0 - tf) + glottal_tbl[tn] * tf) * shimmer_cur

            # White noise for breathiness, frication, and stop bursts
            white = rng.uniform(-1.0, 1.0)
            aspiration = white * (0.04 + 0.22 * breath_amt) if is_vowel else 0.0
            voiced_exc = (glottal + aspiration) * voi_base * eng_base * env

            # Pass voiced excitation through parallel vocal tract formant bank
            # Stronger F2/F3/F4 balance keeps vowels intelligible and natural
            vt = (
                0.42 * r_f1.process(voiced_exc)
                + 0.42 * r_f2.process(voiced_exc)
                + 0.28 * r_f3.process(voiced_exc)
                + 0.15 * r_f4.process(voiced_exc)
            )
            if is_nasal:
                vt = 0.46 * vt + 0.64 * r_nasal.process(voiced_exc)

            # Lip-radiation high-frequency lift (matches real voice brightness/warmth)
            vt_rad = vt - lip_lift * prev_vt_raw
            prev_vt_raw = vt

            # Turbulent frication / burst noise path
            if is_fric or is_stop or is_affricate or noi_base > 0.25:
                n_gain = noi_base * eng_base * env * burst_gate * (0.62 if is_stop else 0.48)
                fric = r_noise.process(white * n_gain)
                sample = vt_rad + fric
            else:
                sample = vt_rad

            # Gentle anti-harshness smoothing filter
            tilt_state += 0.72 * (sample - tilt_state)
            out.append(soft_limit(tilt_state * 1.45, drive=1.1))
            global_sample += 1

        prev_f0_hz = target_f0_hz

    # Short anti-click fade in/out (12 ms)
    fade_n = min(len(out) // 4, int(0.012 * sample_rate))
    for i in range(fade_n):
        w = i / float(max(1, fade_n))
        out[i] *= w
        out[-(i + 1)] *= w

    return normalize_audio(out, target_peak=0.90)


def generate_synthetic_voice_note(
    text: str,
    f0_median: float = 115.0,
    f0_std_st: float = 2.8,
    vocal_tract_scale: float = 1.09,
    breathiness: float = 0.18,
    spectral_tilt_db_oct: float = -10.5,
    speaking_rate_sps: float = 3.7,
    sample_rate: int = TARGET_SAMPLE_RATE,
    seed: int = 99,
) -> List[float]:
    """Generate a clean synthetic reference voice note WAV for demos & self-tests."""
    from .analyzer import build_speaker_embedding
    from .g2p import text_to_phonemes
    from .neural import PHONEME_PRIORS

    tokens = text_to_phonemes(text)
    brightness = max(0.1, min(0.95, (spectral_tilt_db_oct + 13.0) / 9.0))
    hnr = max(6.0, min(26.0, 22.0 - 16.0 * breathiness))
    emb = build_speaker_embedding(
        f0_median, f0_std_st, vocal_tract_scale, breathiness, brightness,
        spectral_tilt_db_oct, hnr,
        [550.0 / vocal_tract_scale, 1620.0 / vocal_tract_scale, 2580.0 / vocal_tract_scale],
    )
    profile = VoiceProfile(
        source_file="<synthetic>",
        duration_sec=1.0,
        sample_rate=sample_rate,
        f0_median=f0_median,
        f0_mean=f0_median,
        f0_min=f0_median * 0.8,
        f0_max=f0_median * 1.25,
        f0_p10=f0_median * 0.85,
        f0_p90=f0_median * 1.2,
        f0_std_st=f0_std_st,
        voiced_ratio=0.72,
        hnr_db=hnr,
        breathiness=breathiness,
        brightness=brightness,
        spectral_centroid_hz=1100.0 + 1400.0 * brightness,
        spectral_rolloff_hz=2600.0 + 2200.0 * brightness,
        spectral_flatness=0.05,
        spectral_tilt_db_oct=spectral_tilt_db_oct,
        jitter_pct=0.55,
        shimmer_pct=2.8,
        speaking_rate_sps=speaking_rate_sps,
        energy_dynamic_db=16.0,
        formants_hz=[550.0 / vocal_tract_scale, 1620.0 / vocal_tract_scale, 2580.0 / vocal_tract_scale, 3550.0 / vocal_tract_scale],
        formant_bws_hz=[80.0, 120.0, 175.0, 250.0],
        vocal_tract_scale=vocal_tract_scale,
        mean_mfcc=[0.0] * 12,
        glottal_pulse=_default_glottal_pulse(64),
        speaker_embedding=emb,
    )

    from .neural import DIPHTHONG_ENDS, _prosody_target_st

    seq: List[Dict] = []
    rate_scale = 3.8 / max(1.8, speaking_rate_sps)
    for tok in tokens:
        sym = tok.symbol
        if sym in {"SIL", "SP"}:
            seq.append({
                "symbol": sym, "dur_ms": tok.pause_ms * rate_scale,
                "f1": 500.0, "f2": 1500.0, "f3": 2500.0, "f4": 3500.0 / vocal_tract_scale,
                "b1": 120.0, "b2": 160.0, "b3": 240.0, "b4": 280.0,
                "voicing": 0.0, "pitch_delta_st": 0.0, "energy": 0.0, "noise": 0.0,
                "tilt_db": spectral_tilt_db_oct,
            })
            continue
        p = PHONEME_PRIORS.get(sym, PHONEME_PRIORS["AH"])
        item: Dict = {
            "symbol": sym,
            "f1": p[0] / vocal_tract_scale,
            "f2": p[1] / vocal_tract_scale,
            "f3": p[2] / vocal_tract_scale,
            "f4": min(4650.0, 3550.0 / vocal_tract_scale),
            "b1": p[3], "b2": p[4], "b3": p[5], "b4": 260.0,
            "voicing": p[6],
            "dur_ms": p[7] * rate_scale * (1.14 if tok.stress == 1 else 1.0),
            "energy": p[8],
            "noise": min(1.0, p[9] + 0.12 * breathiness * p[6]),
            "pitch_delta_st": _prosody_target_st(tok.phrase_pos, tok.phrase_type, tok.stress, f0_std_st),
            "tilt_db": spectral_tilt_db_oct,
        }
        if sym in DIPHTHONG_ENDS:
            e1, e2, e3 = DIPHTHONG_ENDS[sym]
            item["f1_end"] = e1 / vocal_tract_scale
            item["f2_end"] = e2 / vocal_tract_scale
            item["f3_end"] = e3 / vocal_tract_scale
        seq.append(item)

    return synthesize_sequence(seq, profile, sample_rate=sample_rate, seed=seed)
