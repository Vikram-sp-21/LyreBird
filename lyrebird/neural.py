"""From-scratch neural network engine and LyreBird AI models.

Implemented strictly with Python's standard library (`math`, `random`, `json`).
Contains:
- Dense layer with analytical backpropagation
- Adam optimizer (bias-corrected moments m, v)
- AcousticNeuralModel: predicts formant trajectories, bandwidths, voicing,
  prosodic pitch deltas, energy, aspiration/noise, duration, and spectral tilt
  conditioned on phoneme context + speaker embedding extracted from a voice note.
- Online speaker adaptation (fine-tunes model weights on a real VoiceProfile).
- VoiceClassifierMLP: classifies vocal register & vocal character from acoustic features.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .analyzer import VoiceProfile, build_speaker_embedding
from .g2p import (
    AFFRICATES,
    FRICATIVES,
    LIQUIDS_GLIDES,
    NASALS,
    PHONEME_TO_ID,
    PHONEMES,
    STOPS,
    VOWELS,
    VOICED_CONSONANTS,
    PhonemeToken,
)

# Neutral adult formant & acoustic priors per phoneme:
# (f1, f2, f3, b1, b2, b3, voicing, dur_ms, energy, noise)
PHONEME_PRIORS: Dict[str, Tuple[float, float, float, float, float, float, float, float, float, float]] = {
    "SIL": (500, 1500, 2500, 120, 160, 240, 0.0, 120, 0.00, 0.00),
    "SP":  (500, 1500, 2500, 120, 160, 240, 0.0,  32, 0.00, 0.00),
    # Vowels
    "AA":  (730, 1090, 2440,  75, 105, 160, 1.0, 118, 0.95, 0.04),
    "AE":  (660, 1720, 2410,  75, 110, 160, 1.0, 116, 0.94, 0.04),
    "AH":  (620, 1260, 2450,  80, 110, 165, 1.0,  88, 0.86, 0.04),
    "AO":  (570,  840, 2410,  75, 100, 160, 1.0, 118, 0.93, 0.04),
    "AW":  (680, 1180, 2420,  75, 110, 165, 1.0, 145, 0.94, 0.04),
    "AY":  (710, 1240, 2460,  75, 110, 165, 1.0, 148, 0.95, 0.04),
    "EH":  (530, 1840, 2480,  70, 110, 160, 1.0,  96, 0.90, 0.04),
    "ER":  (490, 1350, 1710,  80, 115, 155, 1.0, 115, 0.88, 0.05),
    "EY":  (480, 2020, 2650,  70, 115, 170, 1.0, 132, 0.92, 0.04),
    "IH":  (400, 1990, 2550,  65, 110, 170, 1.0,  82, 0.84, 0.04),
    "IY":  (285, 2290, 2980,  60, 115, 190, 1.0, 108, 0.88, 0.04),
    "OW":  (485,  960, 2420,  70, 100, 160, 1.0, 132, 0.91, 0.04),
    "OY":  (540,  900, 2440,  75, 105, 165, 1.0, 146, 0.93, 0.04),
    "UH":  (440, 1040, 2260,  70, 105, 160, 1.0,  84, 0.84, 0.04),
    "UW":  (310,  910, 2280,  65, 100, 165, 1.0, 110, 0.87, 0.04),
    # Nasals
    "M":   (290, 1150, 2250, 110, 180, 260, 1.0,  72, 0.56, 0.03),
    "N":   (310, 1620, 2520, 110, 180, 260, 1.0,  68, 0.55, 0.03),
    "NG":  (300, 1880, 2400, 115, 185, 265, 1.0,  76, 0.54, 0.03),
    # Liquids & glides
    "L":   (390, 1080, 2580,  85, 140, 210, 1.0,  68, 0.72, 0.04),
    "R":   (430, 1320, 1690,  85, 130, 180, 1.0,  72, 0.74, 0.05),
    "W":   (310,  780, 2260,  80, 120, 200, 1.0,  64, 0.76, 0.04),
    "Y":   (290, 2240, 2940,  75, 125, 200, 1.0,  62, 0.76, 0.04),
    # Stops
    "B":   (240, 1100, 2200, 120, 180, 260, 0.75, 58, 0.42, 0.14),
    "D":   (280, 1700, 2550, 120, 180, 260, 0.72, 56, 0.44, 0.18),
    "G":   (280, 1920, 2350, 120, 185, 260, 0.72, 62, 0.42, 0.18),
    "P":   (320, 1150, 2250, 130, 200, 270, 0.00, 68, 0.36, 0.55),
    "T":   (380, 1780, 2620, 130, 200, 270, 0.00, 66, 0.40, 0.65),
    "K":   (350, 1980, 2400, 130, 200, 270, 0.00, 72, 0.38, 0.58),
    # Fricatives & affricates
    "HH":  (500, 1500, 2500, 140, 220, 300, 0.10, 64, 0.38, 0.90),
    "F":   (420, 1300, 2450, 160, 240, 320, 0.00, 80, 0.36, 0.92),
    "TH":  (400, 1550, 2550, 160, 240, 320, 0.00, 78, 0.34, 0.90),
    "S":   (480, 1900, 2900, 170, 240, 300, 0.00, 92, 0.52, 0.96),
    "SH":  (450, 2100, 2680, 150, 220, 280, 0.00, 96, 0.54, 0.95),
    "V":   (360, 1280, 2420, 140, 210, 280, 0.62, 66, 0.44, 0.58),
    "DH":  (360, 1560, 2520, 140, 210, 280, 0.62, 60, 0.42, 0.52),
    "Z":   (380, 1850, 2820, 145, 215, 280, 0.58, 76, 0.48, 0.72),
    "ZH":  (400, 2060, 2640, 145, 215, 280, 0.60, 78, 0.48, 0.70),
    "CH":  (430, 2050, 2680, 150, 220, 280, 0.00, 92, 0.50, 0.88),
    "JH":  (360, 1980, 2620, 140, 210, 280, 0.55, 84, 0.48, 0.65),
}

# Diphthong end-point targets (F1, F2, F3) for smooth vowel glides
DIPHTHONG_ENDS: Dict[str, Tuple[float, float, float]] = {
    "AY": (360, 2150, 2800),
    "AW": (390,  860, 2320),
    "OY": (370, 2080, 2760),
    "EY": (330, 2260, 2880),
    "OW": (360,  830, 2340),
}

REGISTER_CLASSES: List[str] = [
    "Bass", "Baritone", "Tenor", "Alto", "Mezzo-Soprano", "Soprano"
]

CHARACTER_CLASSES: List[str] = [
    "Warm & Deep", "Rich & Resonant", "Balanced & Clear", "Bright & Crisp", "Soft & Breathy"
]

# ---------- Pure-Python Neural Primitives ----------


def _tanh(x: float) -> float:
    if x > 20.0:
        return 1.0
    if x < -20.0:
        return -1.0
    return math.tanh(x)


def _sigmoid(x: float) -> float:
    if x > 25.0:
        return 1.0
    if x < -25.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(max(-40.0, v - m)) for v in logits]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]


class DenseLayer:
    """Fully-connected neural layer with Adam optimizer state."""

    def __init__(self, in_dim: int, out_dim: int, activation: str = "tanh", rng: random.Random | None = None):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.activation = activation
        r = rng or random.Random(42)
        scale = math.sqrt(2.0 / (in_dim + out_dim))
        self.w: List[List[float]] = [
            [r.gauss(0.0, scale) for _ in range(in_dim)] for _ in range(out_dim)
        ]
        self.b: List[float] = [0.0] * out_dim
        # Adam moments
        self.mw: List[List[float]] = [[0.0] * in_dim for _ in range(out_dim)]
        self.vw: List[List[float]] = [[0.0] * in_dim for _ in range(out_dim)]
        self.mb: List[float] = [0.0] * out_dim
        self.vb: List[float] = [0.0] * out_dim
        # Cached forward values
        self._x: List[float] = []
        self._y: List[float] = []
        # Accumulated gradients
        self.gw: List[List[float]] = [[0.0] * in_dim for _ in range(out_dim)]
        self.gb: List[float] = [0.0] * out_dim

    def zero_grad(self) -> None:
        in_d = self.in_dim
        for o in range(self.out_dim):
            self.gw[o] = [0.0] * in_d
            self.gb[o] = 0.0

    def forward(self, x: Sequence[float]) -> List[float]:
        self._x = list(x)
        out = [0.0] * self.out_dim
        act = self.activation
        for o in range(self.out_dim):
            wo = self.w[o]
            s = self.b[o]
            for i in range(self.in_dim):
                s += wo[i] * x[i]
            if act == "tanh":
                out[o] = _tanh(s)
            elif act == "relu":
                out[o] = s if s > 0.0 else 0.0
            elif act == "sigmoid":
                out[o] = _sigmoid(s)
            else:
                out[o] = s
        self._y = out
        return out

    def backward(self, grad_out: Sequence[float]) -> List[float]:
        act = self.activation
        grad_in = [0.0] * self.in_dim
        x = self._x
        y = self._y
        for o in range(self.out_dim):
            go = grad_out[o]
            if act == "tanh":
                dz = go * (1.0 - y[o] * y[o])
            elif act == "relu":
                dz = go if y[o] > 0.0 else 0.0
            elif act == "sigmoid":
                dz = go * y[o] * (1.0 - y[o])
            else:
                dz = go
            self.gb[o] += dz
            gwo = self.gw[o]
            wo = self.w[o]
            for i in range(self.in_dim):
                gwo[i] += dz * x[i]
                grad_in[i] += dz * wo[i]
        return grad_in

    def step_adam(
        self, lr: float, step_num: int, inv_batch: float = 1.0,
        beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.0
    ) -> None:
        bc1 = 1.0 - beta1 ** step_num
        bc2 = 1.0 - beta2 ** step_num
        lr_t = lr * math.sqrt(bc2) / bc1
        in_d = self.in_dim
        for o in range(self.out_dim):
            wo = self.w[o]
            gwo = self.gw[o]
            mwo = self.mw[o]
            vwo = self.vw[o]
            for i in range(in_d):
                g = gwo[i] * inv_batch + weight_decay * wo[i]
                m = beta1 * mwo[i] + (1.0 - beta1) * g
                v = beta2 * vwo[i] + (1.0 - beta2) * (g * g)
                mwo[i] = m
                vwo[i] = v
                wo[i] -= lr_t * m / (math.sqrt(v) + eps)

            gb_val = self.gb[o] * inv_batch
            mb_val = beta1 * self.mb[o] + (1.0 - beta1) * gb_val
            vb_val = beta2 * self.vb[o] + (1.0 - beta2) * (gb_val * gb_val)
            self.mb[o] = mb_val
            self.vb[o] = vb_val
            self.b[o] -= lr_t * mb_val / (math.sqrt(vb_val) + eps)

    def to_dict(self) -> Dict:
        return {
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "activation": self.activation,
            "w": [[round(v, 6) for v in row] for row in self.w],
            "b": [round(v, 6) for v in self.b],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "DenseLayer":
        layer = cls(data["in_dim"], data["out_dim"], data["activation"])
        layer.w = [list(row) for row in data["w"]]
        layer.b = list(data["b"])
        return layer


class MLP:
    """Multi-Layer Perceptron built strictly from scratch."""

    def __init__(self, dims: Sequence[int], activations: Sequence[str], seed: int = 42):
        assert len(dims) - 1 == len(activations)
        rng = random.Random(seed)
        self.layers: List[DenseLayer] = [
            DenseLayer(dims[i], dims[i + 1], activations[i], rng=rng)
            for i in range(len(activations))
        ]
        self.step_num = 0

    def forward(self, x: Sequence[float]) -> List[float]:
        h = list(x)
        for layer in self.layers:
            h = layer.forward(h)
        return h

    def backward(self, grad_out: Sequence[float]) -> List[float]:
        g = list(grad_out)
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g

    def zero_grad(self) -> None:
        for layer in self.layers:
            layer.zero_grad()

    def step_adam(self, lr: float, batch_size: int = 1, weight_decay: float = 0.0) -> None:
        self.step_num += 1
        inv_b = 1.0 / max(1, batch_size)
        for layer in self.layers:
            layer.step_adam(lr, self.step_num, inv_batch=inv_b, weight_decay=weight_decay)

    def copy(self) -> "MLP":
        return MLP.from_dict(self.to_dict())

    def to_dict(self) -> Dict:
        return {"layers": [l.to_dict() for l in self.layers], "step_num": self.step_num}

    @classmethod
    def from_dict(cls, data: Dict) -> "MLP":
        obj = cls.__new__(cls)
        obj.layers = [DenseLayer.from_dict(ld) for ld in data["layers"]]
        obj.step_num = data.get("step_num", 0)
        return obj


# ---------- Feature Encoding Helpers ----------


def _phoneme_articulatory_features(sym: str) -> List[float]:
    """Compact 10-dim articulatory-acoustic feature vector for a phoneme."""
    p = PHONEME_PRIORS.get(sym, PHONEME_PRIORS["AH"])
    f1, f2, f3, _, _, _, voi, dur, eng, noi = p
    is_v = 1.0 if sym in VOWELS else 0.0
    is_n = 1.0 if sym in NASALS else 0.0
    is_f = 1.0 if sym in FRICATIVES or sym in AFFRICATES else 0.0
    is_s = 1.0 if sym in STOPS else 0.0
    is_l = 1.0 if sym in LIQUIDS_GLIDES else 0.0
    is_sil = 1.0 if sym in {"SIL", "SP"} else 0.0
    return [
        (math.log2(f1 / 500.0)),
        (math.log2(f2 / 1500.0)),
        (math.log2(f3 / 2450.0)),
        voi,
        is_v,
        is_n,
        is_f,
        is_s,
        is_l,
        is_sil if is_sil > 0.0 else (eng - noi),
    ]


def encode_acoustic_input(
    prev_sym: str,
    cur_sym: str,
    next_sym: str,
    stress: int,
    word_pos: float,
    phrase_pos: float,
    phrase_type: str,
    speaker_emb: Sequence[float],
) -> List[float]:
    """Build the 37-dim input vector for AcousticNeuralModel.

    10 (cur) + 6 (prev summary) + 6 (next summary) + 7 (prosody/context) + 8 (speaker_emb) = 37.
    """
    cur_f = _phoneme_articulatory_features(cur_sym)
    prev_f = _phoneme_articulatory_features(prev_sym)[:6]
    next_f = _phoneme_articulatory_features(next_sym)[:6]

    is_q = 1.0 if phrase_type == "?" else 0.0
    is_ex = 1.0 if phrase_type == "!" else 0.0
    is_comma = 1.0 if phrase_type in ",;:" else 0.0
    st1 = 1.0 if stress == 1 else 0.0
    st2 = 0.5 if stress == 2 else 0.0

    ctx = [
        st1 + st2,
        word_pos * 2.0 - 1.0,
        phrase_pos * 2.0 - 1.0,
        is_q,
        is_ex,
        is_comma,
        1.0 if cur_sym in VOWELS else 0.0,
    ]
    spk = list(speaker_emb[:8])
    if len(spk) < 8:
        spk.extend([0.0] * (8 - len(spk)))
    return cur_f + prev_f + next_f + ctx + spk


def _encode_target(
    f1: float, f2: float, f3: float,
    b1: float, b2: float, b3: float,
    voicing: float, pitch_delta_st: float,
    energy: float, noise: float,
    dur_ms: float, tilt_db_oct: float,
) -> List[float]:
    """Encode raw acoustic targets into roughly [-1, 1] for tanh-bounded learning."""
    def c(x: float) -> float:
        return max(-1.0, min(1.0, x))

    return [
        c(math.log2(max(180.0, f1) / 500.0) / 1.2),
        c(math.log2(max(600.0, f2) / 1500.0) / 1.1),
        c(math.log2(max(1400.0, f3) / 2450.0) / 0.8),
        c((b1 - 110.0) / 90.0),
        c((b2 - 160.0) / 110.0),
        c((b3 - 220.0) / 120.0),
        c(voicing * 2.0 - 1.0),
        c(pitch_delta_st / 8.0),
        c(energy * 2.0 - 1.0),
        c(noise * 2.0 - 1.0),
        c((dur_ms - 85.0) / 70.0),
        c((tilt_db_oct + 9.0) / 6.0),
    ]


def _decode_target(out: Sequence[float]) -> Dict[str, float]:
    """Decode normalized neural output back into physical acoustic parameters."""
    f1 = max(200.0, min(1050.0, 500.0 * (2.0 ** (out[0] * 1.2))))
    f2 = max(650.0, min(2850.0, 1500.0 * (2.0 ** (out[1] * 1.1))))
    f3 = max(1500.0, min(3900.0, 2450.0 * (2.0 ** (out[2] * 0.8))))
    b1 = max(45.0, min(260.0, 110.0 + out[3] * 90.0))
    b2 = max(65.0, min(320.0, 160.0 + out[4] * 110.0))
    b3 = max(90.0, min(420.0, 220.0 + out[5] * 120.0))
    voicing = max(0.0, min(1.0, (out[6] + 1.0) * 0.5))
    pitch_delta_st = max(-9.0, min(9.0, out[7] * 8.0))
    energy = max(0.0, min(1.0, (out[8] + 1.0) * 0.5))
    noise = max(0.0, min(1.0, (out[9] + 1.0) * 0.5))
    dur_ms = max(28.0, min(220.0, 85.0 + out[10] * 70.0))
    tilt_db = max(-18.0, min(-2.0, -9.0 + out[11] * 6.0))
    return {
        "f1": f1, "f2": f2, "f3": f3,
        "b1": b1, "b2": b2, "b3": b3,
        "voicing": voicing,
        "pitch_delta_st": pitch_delta_st,
        "energy": energy,
        "noise": noise,
        "dur_ms": dur_ms,
        "tilt_db": tilt_db,
    }


def _prosody_target_st(
    phrase_pos: float, phrase_type: str, stress: int, expressiveness_st: float
) -> float:
    """Zero-centered natural intonation contour (semitones relative to speaker median F0)."""
    scale = max(0.5, min(2.0, expressiveness_st / 2.8))
    if phrase_type == "?":
        # Classic yes/no question rise at phrase tail
        base = -1.2 + 0.5 * (1.0 - phrase_pos)
        if phrase_pos > 0.55:
            base += 5.0 * ((phrase_pos - 0.55) / 0.45) ** 1.3
    elif phrase_type == "!":
        base = 2.0 * math.sin(math.pi * max(0.0, min(1.0, phrase_pos * 0.9))) - 1.3 * phrase_pos - 0.35
    elif phrase_type in ",;:":
        base = 1.2 * (1.0 - phrase_pos) - 0.65
        if phrase_pos > 0.72:
            base += 2.0 * ((phrase_pos - 0.72) / 0.28)
    else:
        # Declarative statement centered at 0 st: onset lift, declination, final cadence fall
        base = 1.9 * (1.0 - phrase_pos) - 1.9 * phrase_pos
        if phrase_pos < 0.14:
            base += 0.6 * (phrase_pos / 0.14)
        if phrase_pos > 0.80:
            base -= 1.3 * ((phrase_pos - 0.80) / 0.20)
    # Zero-mean stress contrast so stressed vowels don't push median F0 upward
    stress_bump = 0.85 if stress == 1 else (0.15 if stress == 2 else -0.85)
    return (base + stress_bump) * scale


# ---------- Combined LyreBird AI Model Suite ----------


class LyreBirdModel:
    """Container for the trained from-scratch acoustic & voice classifier neural models."""

    def __init__(self, seed: int = 1337):
        # 37 -> 36 -> 24 -> 12 (compact, fast in pure Python, expressive)
        self.acoustic_net = MLP([37, 36, 24, 12], ["tanh", "tanh", "tanh"], seed=seed)
        # 8 -> 20 -> 6 (vocal register classifier)
        self.register_net = MLP([8, 20, len(REGISTER_CLASSES)], ["tanh", "linear"], seed=seed + 1)
        # 8 -> 16 -> 5 (vocal character classifier)
        self.character_net = MLP([8, 16, len(CHARACTER_CLASSES)], ["tanh", "linear"], seed=seed + 2)
        self.trained: bool = False
        self.train_history: Dict[str, List[float]] = {
            "acoustic_mse": [],
            "register_acc": [],
            "character_acc": [],
        }

    def train_from_scratch(
        self,
        epochs: int = 28,
        batch_size: int = 32,
        lr: float = 0.012,
        verbose: bool = True,
        seed: int = 2026,
    ) -> Dict[str, float]:
        """Train both the neural acoustic synthesizer and voice classifier from zero."""
        rng = random.Random(seed)

        # 1) Build diverse synthetic speaker-conditioned acoustic dataset
        non_sil = [p for p in PHONEMES if p not in {"SIL", "SP"}]
        dataset: List[Tuple[List[float], List[float]]] = []
        phrase_types = [".", ".", ".", "?", "!", ","]

        for _ in range(1800):
            # Sample a realistic random speaker
            f0 = math.exp(rng.uniform(math.log(75.0), math.log(320.0)))
            f0_std = rng.uniform(1.2, 5.5)
            # Correlate vocal tract scale loosely with F0 (with natural overlap)
            expected_vtl = max(0.76, min(1.24, 1.0 + 0.16 * math.log2(150.0 / f0)))
            vtl = max(0.72, min(1.28, expected_vtl + rng.gauss(0.0, 0.06)))
            breathiness = max(0.05, min(0.92, rng.uniform(0.08, 0.82)))
            brightness = max(0.08, min(0.95, rng.uniform(0.12, 0.90)))
            tilt = -12.0 + 7.5 * brightness - 2.5 * breathiness + rng.gauss(0.0, 0.6)
            hnr = max(4.0, min(28.0, 22.0 - 16.0 * breathiness + rng.gauss(0.0, 1.5)))

            base_f1 = 550.0 / vtl
            base_f2 = 1620.0 / vtl
            base_f3 = 2580.0 / vtl
            spk_emb = build_speaker_embedding(
                f0, f0_std, vtl, breathiness, brightness, tilt, hnr,
                [base_f1, base_f2, base_f3],
            )

            cur = rng.choice(PHONEMES)
            prv = rng.choice(PHONEMES)
            nxt = rng.choice(non_sil)
            stress = rng.choice([0, 0, 1, 2]) if cur in VOWELS else 0
            word_pos = rng.random()
            phrase_pos = rng.random()
            ptype = rng.choice(phrase_types)

            # Coarticulation: nudge current formants slightly toward neighbor phonemes
            f1, f2, f3, b1, b2, b3, voi, dur, eng, noi = PHONEME_PRIORS[cur]
            pf1, pf2, pf3 = PHONEME_PRIORS[prv][:3]
            nf1, nf2, nf3 = PHONEME_PRIORS[nxt][:3]
            coart = 0.08 if cur in VOWELS else 0.14
            f1 = (f1 * (1 - 2 * coart) + pf1 * coart + nf1 * coart) / vtl
            f2 = (f2 * (1 - 2 * coart) + pf2 * coart + nf2 * coart) / vtl
            f3 = (f3 * (1 - 2 * coart) + pf3 * coart + nf3 * coart) / vtl

            # Speaker breathiness increases noise/aspiration and slightly widens bandwidths
            noi_adj = min(1.0, noi + 0.14 * breathiness * voi)
            b1_adj = b1 * (1.0 + 0.25 * breathiness)
            b2_adj = b2 * (1.0 + 0.25 * breathiness)
            b3_adj = b3 * (1.0 + 0.20 * breathiness)
            # Final lengthening & stress duration
            dur_adj = dur * (1.16 if stress == 1 else (0.94 if stress == 0 else 1.04))
            if phrase_pos > 0.82 and cur in VOWELS:
                dur_adj *= 1.18
            # Energy boost for stressed vowels
            eng_adj = min(1.0, eng * (1.08 if stress == 1 and cur in VOWELS else 1.0))
            pitch_st = _prosody_target_st(phrase_pos, ptype, stress, f0_std) if voi > 0.2 else 0.0

            x = encode_acoustic_input(prv, cur, nxt, stress, word_pos, phrase_pos, ptype, spk_emb)
            y = _encode_target(f1, f2, f3, b1_adj, b2_adj, b3_adj, voi, pitch_st, eng_adj, noi_adj, dur_adj, tilt)
            dataset.append((x, y))

        if verbose:
            print(f"[LyreBird] Training AcousticNeuralModel from scratch on {len(dataset)} samples ({epochs} epochs)...")

        for ep in range(1, epochs + 1):
            rng.shuffle(dataset)
            total_loss = 0.0
            for start in range(0, len(dataset), batch_size):
                batch = dataset[start : start + batch_size]
                self.acoustic_net.zero_grad()
                for x, y in batch:
                    pred = self.acoustic_net.forward(x)
                    grad = [0.0] * len(y)
                    for j in range(len(y)):
                        diff = pred[j] - y[j]
                        total_loss += diff * diff
                        grad[j] = 2.0 * diff / len(y)
                    self.acoustic_net.backward(grad)
                self.acoustic_net.step_adam(lr=lr * (0.96 ** (ep - 1)), batch_size=len(batch), weight_decay=1e-4)
            mse = total_loss / (len(dataset) * 12)
            self.train_history["acoustic_mse"].append(round(mse, 5))
            if verbose and (ep == 1 or ep % 7 == 0 or ep == epochs):
                print(f"  Epoch {ep:2d}/{epochs}  |  Acoustic MSE loss: {mse:.5f}")

        # 2) Train VoiceClassifierMLP (Register + Character) from scratch
        cls_data = self._build_classifier_dataset(rng, n_samples=750)
        if verbose:
            print(f"[LyreBird] Training VoiceClassifierMLP (register + character) on {len(cls_data)} speaker profiles...")

        reg_acc = 0.0
        char_acc = 0.0
        for ep in range(1, 31):
            rng.shuffle(cls_data)
            reg_ok = 0
            char_ok = 0
            for start in range(0, len(cls_data), 25):
                batch = cls_data[start : start + 25]
                self.register_net.zero_grad()
                self.character_net.zero_grad()
                for emb, reg_lbl, char_lbl in batch:
                    # Register cross-entropy
                    r_logits = self.register_net.forward(emb)
                    r_probs = _softmax(r_logits)
                    if r_probs.index(max(r_probs)) == reg_lbl:
                        reg_ok += 1
                    r_grad = [r_probs[k] - (1.0 if k == reg_lbl else 0.0) for k in range(len(REGISTER_CLASSES))]
                    self.register_net.backward(r_grad)

                    # Character cross-entropy
                    c_logits = self.character_net.forward(emb)
                    c_probs = _softmax(c_logits)
                    if c_probs.index(max(c_probs)) == char_lbl:
                        char_ok += 1
                    c_grad = [c_probs[k] - (1.0 if k == char_lbl else 0.0) for k in range(len(CHARACTER_CLASSES))]
                    self.character_net.backward(c_grad)

                c_lr = 0.025 * (0.96 ** (ep - 1))
                self.register_net.step_adam(lr=c_lr, batch_size=len(batch), weight_decay=2e-4)
                self.character_net.step_adam(lr=c_lr, batch_size=len(batch), weight_decay=2e-4)

            reg_acc = reg_ok / len(cls_data)
            char_acc = char_ok / len(cls_data)
            self.train_history["register_acc"].append(round(reg_acc, 4))
            self.train_history["character_acc"].append(round(char_acc, 4))
            if verbose and ep in (1, 15, 30):
                print(f"  Epoch {ep:2d}/30  |  Register Acc: {reg_acc * 100:.1f}%  |  Character Acc: {char_acc * 100:.1f}%")

        self.trained = True
        return {
            "acoustic_mse": self.train_history["acoustic_mse"][-1],
            "register_acc": reg_acc,
            "character_acc": char_acc,
        }

    def _build_classifier_dataset(
        self, rng: random.Random, n_samples: int = 750
    ) -> List[Tuple[List[float], int, int]]:
        """Generate grounded speaker feature vectors with register & character labels."""
        rows: List[Tuple[List[float], int, int]] = []
        # (name_idx, f0_lo, f0_hi, vtl_center)
        reg_specs = [
            (0,  70.0, 108.0, 1.15),  # Bass
            (1, 105.0, 138.0, 1.07),  # Baritone
            (2, 135.0, 178.0, 1.00),  # Tenor
            (3, 174.0, 222.0, 0.92),  # Alto
            (4, 218.0, 268.0, 0.86),  # Mezzo-Soprano
            (5, 262.0, 355.0, 0.80),  # Soprano
        ]
        for _ in range(n_samples):
            reg_idx, lo, hi, vtl_c = rng.choice(reg_specs)
            f0 = rng.uniform(lo, hi)
            vtl = max(0.72, min(1.28, vtl_c + rng.gauss(0.0, 0.04)))
            f0_std = rng.uniform(1.2, 5.2)

            char_idx = rng.randrange(len(CHARACTER_CLASSES))
            if char_idx == 0:  # Warm & Deep
                breath = rng.uniform(0.10, 0.35)
                bright = rng.uniform(0.10, 0.38)
                tilt = rng.uniform(-13.5, -10.0)
                hnr = rng.uniform(14.0, 24.0)
            elif char_idx == 1:  # Rich & Resonant
                breath = rng.uniform(0.05, 0.24)
                bright = rng.uniform(0.38, 0.65)
                tilt = rng.uniform(-9.8, -7.2)
                hnr = rng.uniform(18.5, 28.0)
            elif char_idx == 2:  # Balanced & Clear
                breath = rng.uniform(0.18, 0.40)
                bright = rng.uniform(0.38, 0.62)
                tilt = rng.uniform(-10.2, -7.8)
                hnr = rng.uniform(13.0, 19.0)
            elif char_idx == 3:  # Bright & Crisp
                breath = rng.uniform(0.10, 0.35)
                bright = rng.uniform(0.65, 0.95)
                tilt = rng.uniform(-7.2, -4.0)
                hnr = rng.uniform(13.0, 22.0)
            else:  # Soft & Breathy
                breath = rng.uniform(0.55, 0.92)
                bright = rng.uniform(0.25, 0.62)
                tilt = rng.uniform(-13.0, -8.5)
                hnr = rng.uniform(4.0, 11.0)

            emb = build_speaker_embedding(
                f0, f0_std, vtl, breath, bright, tilt, hnr,
                [550.0 / vtl, 1620.0 / vtl, 2580.0 / vtl],
            )
            rows.append((emb, reg_idx, char_idx))
        return rows

    def classify_profile(self, profile: VoiceProfile) -> VoiceProfile:
        """Run VoiceClassifierMLP to label a VoiceProfile's register and vocal character."""
        emb = profile.speaker_embedding
        r_probs = _softmax(self.register_net.forward(emb))
        r_idx = r_probs.index(max(r_probs))
        c_probs = _softmax(self.character_net.forward(emb))
        c_idx = c_probs.index(max(c_probs))

        profile.predicted_register = REGISTER_CLASSES[r_idx]
        profile.predicted_register_conf = round(r_probs[r_idx], 4)
        profile.predicted_character = CHARACTER_CLASSES[c_idx]
        profile.predicted_character_conf = round(c_probs[c_idx], 4)
        return profile

    def adapt_acoustic_net_to_speaker(
        self, profile: VoiceProfile, steps: int = 24, lr: float = 0.004
    ) -> MLP:
        """Clone the trained AcousticNeuralModel and fine-tune it on a real voice note's
        extracted formant/bandwidth/pitch/breathiness statistics via Adam backpropagation.

        Returns the speaker-adapted MLP (leaving base model weights intact).
        """
        adapted = self.acoustic_net.copy()
        spk = profile.speaker_embedding
        vtl = profile.vocal_tract_scale
        breath = profile.breathiness
        tilt = profile.spectral_tilt_db_oct
        f0_std = profile.f0_std_st

        # If the voice note yielded real formant observations, anchor adaptation to them
        frames = profile.voiced_frames_summary
        rng = random.Random(77)

        # Build speaker-specific anchor targets from observed vowel-like formant spread
        vowel_syms = sorted(VOWELS)
        for _ in range(steps):
            adapted.zero_grad()
            batch_n = 12
            for _j in range(batch_n):
                if frames and rng.random() < 0.65:
                    # Match closest vowel prior to a real observed voice note frame
                    fr = rng.choice(frames)
                    obs_f1, obs_f2, obs_f3 = fr[3], fr[4], fr[5]
                    obs_b1, obs_b2, obs_b3 = fr[6], fr[7], fr[8]
                    obs_tilt = fr[9]
                    obs_hnr = fr[2]
                    obs_noi = max(0.02, min(0.45, (18.0 - obs_hnr) / 28.0))

                    # Find nearest vowel accounting for speaker VTL
                    cur = min(
                        vowel_syms,
                        key=lambda v: (
                            abs(math.log2(obs_f1 / (PHONEME_PRIORS[v][0] / vtl)))
                            + 1.3 * abs(math.log2(obs_f2 / (PHONEME_PRIORS[v][1] / vtl)))
                        ),
                    )
                    prv = rng.choice(PHONEMES)
                    nxt = rng.choice(PHONEMES)
                    # Blend observed formants with canonical vowel target for stability
                    p = PHONEME_PRIORS[cur]
                    t_f1 = 0.45 * obs_f1 + 0.55 * (p[0] / vtl)
                    t_f2 = 0.45 * obs_f2 + 0.55 * (p[1] / vtl)
                    t_f3 = 0.45 * obs_f3 + 0.55 * (p[2] / vtl)
                    t_b1 = 0.35 * obs_b1 + 0.65 * p[3]
                    t_b2 = 0.35 * obs_b2 + 0.65 * p[4]
                    t_b3 = 0.35 * obs_b3 + 0.65 * p[5]
                    p_pos = rng.random()
                    ptype = rng.choice([".", "?", ","])
                    stress = rng.choice([0, 1])
                    pitch_st = _prosody_target_st(p_pos, ptype, stress, f0_std)
                    x = encode_acoustic_input(prv, cur, nxt, stress, 0.5, p_pos, ptype, spk)
                    y = _encode_target(
                        t_f1, t_f2, t_f3, t_b1, t_b2, t_b3, 1.0,
                        pitch_st, p[8], obs_noi, p[7], obs_tilt,
                    )
                else:
                    cur = rng.choice(PHONEMES)
                    prv = rng.choice(PHONEMES)
                    nxt = rng.choice(PHONEMES)
                    p = PHONEME_PRIORS[cur]
                    p_pos = rng.random()
                    ptype = rng.choice([".", "?", "!", ","])
                    stress = 1 if (cur in VOWELS and rng.random() < 0.5) else 0
                    pitch_st = _prosody_target_st(p_pos, ptype, stress, f0_std) if p[6] > 0.2 else 0.0
                    noi = min(1.0, p[9] + 0.14 * breath * p[6])
                    x = encode_acoustic_input(prv, cur, nxt, stress, 0.5, p_pos, ptype, spk)
                    y = _encode_target(
                        p[0] / vtl, p[1] / vtl, p[2] / vtl,
                        p[3], p[4], p[5], p[6], pitch_st, p[8], noi, p[7], tilt,
                    )

                pred = adapted.forward(x)
                grad = [2.0 * (pred[k] - y[k]) / len(y) for k in range(len(y))]
                adapted.backward(grad)
            adapted.step_adam(lr=lr, batch_size=batch_n, weight_decay=1e-4)

        return adapted

    def predict_sequence(
        self,
        tokens: Sequence[PhonemeToken],
        profile: VoiceProfile,
        adapted_net: MLP | None = None,
    ) -> List[Dict]:
        """Predict acoustic parameter dictionary for each phoneme token."""
        net = adapted_net if adapted_net is not None else self.acoustic_net
        spk = profile.speaker_embedding
        vtl = profile.vocal_tract_scale
        # Adjust global speaking rate from voice note (clamped for clarity)
        rate_scale = max(0.75, min(1.32, 3.8 / max(1.8, profile.speaking_rate_sps)))

        results: List[Dict] = []
        n = len(tokens)
        for i, tok in enumerate(tokens):
            sym = tok.symbol
            if sym in {"SIL", "SP"}:
                results.append({
                    "symbol": sym,
                    "dur_ms": tok.pause_ms * rate_scale,
                    "f1": 500.0, "f2": 1500.0, "f3": 2500.0, "f4": 3500.0 / vtl,
                    "b1": 120.0, "b2": 160.0, "b3": 240.0, "b4": 280.0,
                    "voicing": 0.0, "pitch_delta_st": 0.0,
                    "energy": 0.0, "noise": 0.0, "tilt_db": profile.spectral_tilt_db_oct,
                })
                continue

            prv = tokens[i - 1].symbol if i > 0 else "SIL"
            nxt = tokens[i + 1].symbol if i + 1 < n else "SIL"
            x = encode_acoustic_input(
                prv, sym, nxt, tok.stress, tok.word_pos, tok.phrase_pos, tok.phrase_type, spk
            )
            pred = _decode_target(net.forward(x))

            # Stabilize formants gently with scaled articulatory prior for crisp intelligibility
            p = PHONEME_PRIORS.get(sym, PHONEME_PRIORS["AH"])
            pred["f1"] = 0.65 * pred["f1"] + 0.35 * (p[0] / vtl)
            pred["f2"] = 0.65 * pred["f2"] + 0.35 * (p[1] / vtl)
            pred["f3"] = 0.65 * pred["f3"] + 0.35 * (p[2] / vtl)
            pred["f4"] = max(2900.0, min(4650.0, 3550.0 / vtl))
            pred["b4"] = 260.0
            pred["voicing"] = 0.60 * pred["voicing"] + 0.40 * p[6]
            pred["energy"] = 0.60 * pred["energy"] + 0.40 * p[8]
            pred["noise"] = 0.55 * pred["noise"] + 0.45 * min(1.0, p[9] + 0.10 * profile.breathiness * p[6])
            pred["dur_ms"] = (0.45 * pred["dur_ms"] + 0.55 * p[7]) * rate_scale
            if tok.stress == 1 and sym in VOWELS:
                pred["dur_ms"] *= 1.15
            if sym in DIPHTHONG_ENDS:
                e1, e2, e3 = DIPHTHONG_ENDS[sym]
                pred["f1_end"] = max(220.0, min(980.0, e1 / vtl))
                pred["f2_end"] = max(680.0, min(2850.0, e2 / vtl))
                pred["f3_end"] = max(1650.0, min(3900.0, e3 / vtl))
            # Reinforce prosodic contour smoothly
            target_st = _prosody_target_st(
                tok.phrase_pos, tok.phrase_type, tok.stress, profile.f0_std_st
            )
            pred["pitch_delta_st"] = 0.55 * pred["pitch_delta_st"] + 0.45 * target_st
            pred["symbol"] = sym
            results.append(pred)

        return results

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "trained": self.trained,
            "train_history": self.train_history,
            "acoustic_net": self.acoustic_net.to_dict(),
            "register_net": self.register_net.to_dict(),
            "character_net": self.character_net.to_dict(),
        }
        with p.open("w", encoding="utf-8") as f:
            json.dump(payload, f)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "LyreBirdModel":
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        obj = cls.__new__(cls)
        obj.trained = payload.get("trained", True)
        obj.train_history = payload.get("train_history", {})
        obj.acoustic_net = MLP.from_dict(payload["acoustic_net"])
        obj.register_net = MLP.from_dict(payload["register_net"])
        obj.character_net = MLP.from_dict(payload["character_net"])
        return obj
