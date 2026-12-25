"""Pure-Python DSP library built from scratch (no numpy/scipy).

Includes:
- Iterative radix-2 Cooley-Tukey FFT & IFFT
- Power & magnitude spectrum
- Fast FFT autocorrelation
- YIN pitch detection (F0, confidence/aperiodicity, HNR)
- Linear Predictive Coding (LPC) via Levinson-Durbin recursion
- LPC spectral envelope & formant estimation (F1-F4)
- Mel-filterbank log energies & MFCCs
- Spectral centroid, tilt, rolloff, and flatness
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from .audio import hamming_window, hz_to_mel, mel_to_hz


def next_pow2(n: int) -> int:
    """Return smallest power of two >= n."""
    p = 1
    while p < n:
        p <<= 1
    return p


def fft(real: Sequence[float], imag: Sequence[float] | None = None, inverse: bool = False) -> Tuple[List[float], List[float]]:
    """In-place-style iterative radix-2 Cooley-Tukey FFT.

    Length is automatically zero-padded to the next power of two.
    """
    n_in = len(real)
    n = next_pow2(max(1, n_in))
    re = [0.0] * n
    im = [0.0] * n
    for i in range(n_in):
        re[i] = float(real[i])
    if imag is not None:
        for i in range(min(n_in, len(imag))):
            im[i] = float(imag[i])

    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]

    sign = 1.0 if inverse else -1.0
    length = 2
    while length <= n:
        half = length >> 1
        angle = sign * 2.0 * math.pi / length
        wlen_r = math.cos(angle)
        wlen_i = math.sin(angle)
        for i in range(0, n, length):
            wr = 1.0
            wi = 0.0
            for k in range(half):
                u_r = re[i + k]
                u_i = im[i + k]
                v_r = re[i + k + half] * wr - im[i + k + half] * wi
                v_i = re[i + k + half] * wi + im[i + k + half] * wr
                re[i + k] = u_r + v_r
                im[i + k] = u_i + v_i
                re[i + k + half] = u_r - v_r
                im[i + k + half] = u_i - v_i
                nwr = wr * wlen_r - wi * wlen_i
                wi = wr * wlen_i + wi * wlen_r
                wr = nwr
        length <<= 1

    if inverse:
        inv_n = 1.0 / n
        for i in range(n):
            re[i] *= inv_n
            im[i] *= inv_n

    return re, im


def power_spectrum(frame: Sequence[float], n_fft: int = 512) -> List[float]:
    """Compute one-sided power spectrum of length n_fft // 2 + 1."""
    n = next_pow2(max(n_fft, len(frame)))
    padded = list(frame) + [0.0] * (n - len(frame))
    re, im = fft(padded)
    half = n // 2 + 1
    return [re[k] * re[k] + im[k] * im[k] for k in range(half)]


def autocorrelation_fft(frame: Sequence[float], max_lag: int) -> List[float]:
    """Compute unbiased-ish linear autocorrelation for lags 0..max_lag via FFT."""
    n = len(frame)
    size = next_pow2(n + max_lag + 1)
    padded = list(frame) + [0.0] * (size - n)
    re, im = fft(padded)
    for k in range(size):
        p = re[k] * re[k] + im[k] * im[k]
        re[k] = p
        im[k] = 0.0
    acf, _ = fft(re, im, inverse=True)
    return acf[: max_lag + 1]


def yin_pitch(
    frame: Sequence[float],
    sample_rate: int,
    f0_min: float = 60.0,
    f0_max: float = 500.0,
    threshold: float = 0.18,
) -> Tuple[float, float, float]:
    """Estimate pitch using the YIN algorithm (de Cheveigne & Kawahara, 2002).

    Returns (f0_hz, voicing_confidence, hnr_db).
    If unvoiced / unreliable, returns (0.0, confidence, hnr_db).
    """
    n = len(frame)
    min_lag = max(2, int(sample_rate / f0_max))
    max_lag = min(n // 2, int(sample_rate / f0_min))
    if max_lag <= min_lag + 2:
        return 0.0, 0.0, 0.0

    # Window size W for difference function d(tau) = sum_{j=0}^{W-1} (x[j] - x[j+tau])^2
    # Compute efficiently via energy prefix sums + FFT cross-correlation.
    w = n - max_lag
    if w < max_lag:
        w = n // 2
        max_lag = min(max_lag, n - w)
        if max_lag <= min_lag + 2:
            return 0.0, 0.0, 0.0

    # Prefix sum of squares for O(1) window energy lookup
    psq = [0.0] * (n + 1)
    acc = 0.0
    for i, x in enumerate(frame):
        acc += x * x
        psq[i + 1] = acc

    e0 = psq[w]
    if e0 < 1e-8:
        return 0.0, 0.0, 0.0

    # Cross-correlation r(tau) = sum_{j=0}^{w-1} x[j] * x[j+tau] using FFT
    # Reverse x[0:w] and convolve with x[0:n]
    size = next_pow2(n + w)
    a = [0.0] * size
    b = [0.0] * size
    for i in range(w):
        a[w - 1 - i] = frame[i]
    for i in range(n):
        b[i] = frame[i]
    ar, ai = fft(a)
    br, bi = fft(b)
    cr = [ar[k] * br[k] - ai[k] * bi[k] for k in range(size)]
    ci = [ar[k] * bi[k] + ai[k] * br[k] for k in range(size)]
    corr, _ = fft(cr, ci, inverse=True)

    diff = [0.0] * (max_lag + 1)
    for tau in range(1, max_lag + 1):
        e_tau = psq[tau + w] - psq[tau]
        r_tau = corr[w - 1 + tau]
        d = e0 + e_tau - 2.0 * r_tau
        diff[tau] = d if d > 0.0 else 0.0

    # Cumulative mean normalized difference function (CMNDF)
    cmndf = [1.0] * (max_lag + 1)
    running = 0.0
    for tau in range(1, max_lag + 1):
        running += diff[tau]
        if running > 1e-12:
            cmndf[tau] = diff[tau] * tau / running
        else:
            cmndf[tau] = 1.0

    # Absolute threshold dip search
    best_tau = -1
    for tau in range(min_lag, max_lag):
        if cmndf[tau] < threshold:
            while tau + 1 < max_lag and cmndf[tau + 1] < cmndf[tau]:
                tau += 1
            best_tau = tau
            break

    # Global minimum fallback (used to estimate confidence & HNR)
    global_tau = min_lag
    global_min = cmndf[min_lag]
    for tau in range(min_lag + 1, max_lag):
        if cmndf[tau] < global_min:
            global_min = cmndf[tau]
            global_tau = tau

    if best_tau == -1:
        # Soft accept if very clear periodic minimum exists
        if global_min < 0.30:
            best_tau = global_tau
        else:
            conf = max(0.0, 1.0 - global_min)
            return 0.0, conf, 0.0

    # Parabolic interpolation around best_tau
    if 1 < best_tau < max_lag:
        y0 = cmndf[best_tau - 1]
        y1 = cmndf[best_tau]
        y2 = cmndf[best_tau + 1]
        denom = 2.0 * (2.0 * y1 - y2 - y0)
        if abs(denom) > 1e-12:
            delta = (y2 - y0) / denom
            tau_refined = best_tau + max(-0.5, min(0.5, delta))
        else:
            tau_refined = float(best_tau)
    else:
        tau_refined = float(best_tau)

    f0 = sample_rate / tau_refined
    if f0 < f0_min or f0 > f0_max:
        return 0.0, 0.0, 0.0

    # Confidence and Harmonic-to-Noise Ratio (HNR) estimate from normalized ACF
    e_tau_best = psq[best_tau + w] - psq[best_tau]
    norm_denom = math.sqrt(max(1e-12, e0 * e_tau_best))
    r_norm = max(0.0, min(0.995, corr[w - 1 + best_tau] / norm_denom))
    if r_norm > 0.01:
        hnr_db = 10.0 * math.log10(r_norm / (1.0 - r_norm))
        hnr_db = max(0.0, min(35.0, hnr_db))
    else:
        hnr_db = 0.0

    confidence = max(0.0, min(1.0, 1.0 - cmndf[best_tau]))
    return f0, confidence, hnr_db


def levinson_durbin(r: Sequence[float], order: int) -> Tuple[List[float], float]:
    """Solve Yule-Walker equations via Levinson-Durbin recursion.

    Returns (lpc_coeffs [1.0, a_1, ..., a_order], prediction_error_variance).
    All-pole filter is H(z) = 1 / (1 + sum_{k=1}^{order} a_k z^{-k}).
    """
    a = [0.0] * (order + 1)
    a[0] = 1.0
    if not r or r[0] <= 1e-12:
        return a, 0.0

    e = float(r[0])
    for i in range(1, order + 1):
        acc = float(r[i])
        for j in range(1, i):
            acc += a[j] * r[i - j]
        k = -acc / e if abs(e) > 1e-12 else 0.0
        # Stability clamp
        k = max(-0.995, min(0.995, k))
        a_new = a[:]
        a_new[i] = k
        for j in range(1, i):
            a_new[j] = a[j] + k * a[i - j]
        a = a_new
        e *= 1.0 - k * k
        if e <= 1e-12:
            e = 1e-12
            break

    return a, e


def compute_lpc(frame: Sequence[float], order: int = 16) -> Tuple[List[float], float]:
    """Window a frame and compute its LPC coefficients [1, a_1, ..., a_order] and gain."""
    win = hamming_window(len(frame))
    windowed = [frame[i] * win[i] for i in range(len(frame))]
    r = autocorrelation_fft(windowed, order)
    # Tiny white-noise floor for numerical stability
    if r[0] <= 1e-12:
        return [1.0] + [0.0] * order, 0.0
    r[0] *= 1.0001
    a, err = levinson_durbin(r, order)
    gain = math.sqrt(max(0.0, err))
    return a, gain


def lpc_log_envelope(
    a: Sequence[float], gain: float, sample_rate: int, n_fft: int = 512
) -> Tuple[List[float], List[float]]:
    """Evaluate LPC log-magnitude spectral envelope |G / A(e^{jw})|.

    Returns (freqs_hz, log_mag_db).
    """
    n = next_pow2(n_fft)
    padded = list(a) + [0.0] * (n - len(a))
    re, im = fft(padded)
    half = n // 2 + 1
    freqs = [k * sample_rate / n for k in range(half)]
    g = max(gain, 1e-6)
    env_db: List[float] = []
    for k in range(half):
        mag_a = math.sqrt(re[k] * re[k] + im[k] * im[k])
        mag_h = g / max(mag_a, 1e-5)
        env_db.append(20.0 * math.log10(max(mag_h, 1e-6)))
    return freqs, env_db


def estimate_formants_from_lpc(
    a: Sequence[float], gain: float, sample_rate: int, n_fft: int = 512
) -> List[Tuple[float, float]]:
    """Extract up to 4 formant (frequency_hz, bandwidth_hz) pairs from the LPC envelope.

    Uses peak-picking with parabolic interpolation and -3 dB bandwidth estimation.
    """
    freqs, env_db = lpc_log_envelope(a, gain, sample_rate, n_fft=n_fft)
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    n_bins = len(env_db)

    peaks: List[Tuple[float, float, float]] = []  # (freq, bw, height_db)
    # Search speech formant band [220 Hz, 4600 Hz]
    min_bin = max(2, int(220.0 / df))
    max_bin = min(n_bins - 2, int(4600.0 / df))

    for k in range(min_bin, max_bin):
        y0, y1, y2 = env_db[k - 1], env_db[k], env_db[k + 1]
        if y1 > y0 and y1 >= y2:
            # Parabolic peak refinement
            denom = 2.0 * (y0 - 2.0 * y1 + y2)
            delta = (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
            delta = max(-0.5, min(0.5, delta))
            f_peak = (k + delta) * df

            # Estimate -3 dB bandwidth around peak
            target = y1 - 3.0
            left = k
            while left > 0 and env_db[left] > target:
                left -= 1
            right = k
            while right < n_bins - 1 and env_db[right] > target:
                right += 1
            bw = max(40.0, min(600.0, (right - left) * df))
            # Filter out overly broad non-formant humps
            if bw < 520.0:
                peaks.append((f_peak, bw, y1))

    # Merge peaks that are too close (< 180 Hz) keeping the taller one
    merged: List[Tuple[float, float, float]] = []
    for p in peaks:
        if merged and (p[0] - merged[-1][0]) < 180.0:
            if p[2] > merged[-1][2]:
                merged[-1] = p
        else:
            merged.append(p)

    # Sort by frequency and return up to 4
    result = [(f, bw) for f, bw, _ in merged[:4]]
    return result


def lpc_inverse_filter(samples: Sequence[float], a: Sequence[float]) -> List[float]:
    """Apply FIR inverse filter A(z) to obtain the LPC excitation residual."""
    order = len(a) - 1
    n = len(samples)
    res = [0.0] * n
    for i in range(n):
        acc = samples[i]
        limit = min(i, order)
        for k in range(1, limit + 1):
            acc += a[k] * samples[i - k]
        res[i] = acc
    return res


def spectral_features(
    frame: Sequence[float], sample_rate: int, n_fft: int = 512
) -> Tuple[float, float, float, float]:
    """Return (centroid_hz, rolloff85_hz, flatness, tilt_db_per_oct)."""
    win = hamming_window(len(frame))
    windowed = [frame[i] * win[i] for i in range(len(frame))]
    ps = power_spectrum(windowed, n_fft=n_fft)
    n_bins = len(ps)
    df = sample_rate / float(2 * (n_bins - 1))

    total = sum(ps) + 1e-18
    # Centroid
    centroid = sum((k * df) * ps[k] for k in range(n_bins)) / total

    # 85% rolloff
    cumsum = 0.0
    threshold = 0.85 * total
    rolloff = sample_rate * 0.5
    for k in range(n_bins):
        cumsum += ps[k]
        if cumsum >= threshold:
            rolloff = k * df
            break

    # Spectral flatness (geometric / arithmetic mean)
    log_sum = 0.0
    start_k = 1
    cnt = max(1, n_bins - start_k)
    for k in range(start_k, n_bins):
        log_sum += math.log(ps[k] + 1e-18)
    geom = math.exp(log_sum / cnt)
    arith = sum(ps[start_k:]) / cnt + 1e-18
    flatness = max(0.0, min(1.0, geom / arith))

    # Spectral tilt via simple linear regression of log-power vs log-frequency (200 Hz..6000 Hz)
    xs: List[float] = []
    ys: List[float] = []
    for k in range(1, n_bins):
        f = k * df
        if 200.0 <= f <= min(6000.0, sample_rate * 0.48):
            xs.append(math.log2(f / 200.0))
            ys.append(10.0 * math.log10(ps[k] + 1e-18))
    if len(xs) > 4:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs) + 1e-12
        tilt = num / den
    else:
        tilt = -6.0

    return centroid, rolloff, flatness, tilt


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int = 512,
    n_mels: int = 20,
    f_min: float = 80.0,
    f_max: float | None = None,
) -> List[List[float]]:
    """Build triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    if f_max is None:
        f_max = min(7600.0, sample_rate * 0.48)
    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    step = (mel_max - mel_min) / (n_mels + 1)
    mel_pts = [mel_min + i * step for i in range(n_mels + 2)]
    hz_pts = [mel_to_hz(m) for m in mel_pts]
    n_bins = n_fft // 2 + 1
    bins = [int(round(hz * n_fft / sample_rate)) for hz in hz_pts]

    bank: List[List[float]] = []
    for m in range(1, n_mels + 1):
        filt = [0.0] * n_bins
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(max(0, left), min(n_bins, center)):
            filt[k] = (k - left) / float(center - left)
        for k in range(max(0, center), min(n_bins, right)):
            filt[k] = (right - k) / float(right - center)
        bank.append(filt)
    return bank


def compute_mfcc(
    power_spec: Sequence[float], mel_bank: Sequence[Sequence[float]], n_mfcc: int = 12
) -> List[float]:
    """Compute MFCCs from a power spectrum and precomputed Mel filterbank."""
    n_mels = len(mel_bank)
    log_e: List[float] = []
    for filt in mel_bank:
        s = 0.0
        for k in range(min(len(power_spec), len(filt))):
            w = filt[k]
            if w > 0.0:
                s += w * power_spec[k]
        log_e.append(math.log(s + 1e-10))

    # Type-II DCT
    coeffs: List[float] = []
    scale = math.pi / n_mels
    for c in range(n_mfcc):
        acc = 0.0
        for m in range(n_mels):
            acc += log_e[m] * math.cos(scale * (m + 0.5) * c)
        coeffs.append(acc * math.sqrt(2.0 / n_mels))
    return coeffs
