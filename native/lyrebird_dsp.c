/*
 * lyrebird_dsp.c — Zero-dependency C99 DSP kernel for LyreBird.
 *
 * Implements iterative radix-2 Cooley-Tukey FFT, Levinson-Durbin LPC,
 * and YIN pitch detection for optional native DLL acceleration via ctypes.
 *
 * Build on Windows (MinGW/GCC):
 *   gcc -O3 -shared -o lyrebird_dsp.dll lyrebird_dsp.c -lm
 * Build on Windows (MSVC):
 *   cl /O2 /LD lyrebird_dsp.c /Fe:lyrebird_dsp.dll
 */

#include <math.h>
#include <stdlib.h>

#ifdef _WIN32
#define LB_EXPORT __declspec(dllexport)
#else
#define LB_EXPORT
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

LB_EXPORT void lb_fft(double *re, double *im, int n, int inverse) {
    int j = 0;
    for (int i = 1; i < n; i++) {
        int bit = n >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    double sign = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        double angle = sign * 2.0 * M_PI / (double)len;
        double wlen_r = cos(angle);
        double wlen_i = sin(angle);
        for (int i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int k = 0; k < half; k++) {
                int i1 = i + k;
                int i2 = i1 + half;
                double ur = re[i1], ui = im[i1];
                double vr = re[i2] * wr - im[i2] * wi;
                double vi = re[i2] * wi + im[i2] * wr;
                re[i1] = ur + vr; im[i1] = ui + vi;
                re[i2] = ur - vr; im[i2] = ui - vi;
                double nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
    if (inverse) {
        double inv_n = 1.0 / (double)n;
        for (int i = 0; i < n; i++) { re[i] *= inv_n; im[i] *= inv_n; }
    }
}

LB_EXPORT double lb_levinson_durbin(const double *r, int order, double *a_out) {
    a_out[0] = 1.0;
    for (int i = 1; i <= order; i++) a_out[i] = 0.0;
    if (r[0] <= 1e-12) return 0.0;

    double e = r[0];
    double *a_new = (double *)malloc((size_t)(order + 1) * sizeof(double));
    if (!a_new) return 0.0;

    for (int i = 1; i <= order; i++) {
        double acc = r[i];
        for (int j = 1; j < i; j++) acc += a_out[j] * r[i - j];
        double k = fabs(e) > 1e-12 ? -acc / e : 0.0;
        if (k > 0.995) k = 0.995;
        if (k < -0.995) k = -0.995;
        for (int j = 0; j <= order; j++) a_new[j] = a_out[j];
        a_new[i] = k;
        for (int j = 1; j < i; j++) a_new[j] = a_out[j] + k * a_out[i - j];
        for (int j = 0; j <= order; j++) a_out[j] = a_new[j];
        e *= (1.0 - k * k);
        if (e <= 1e-12) { e = 1e-12; break; }
    }
    free(a_new);
    return sqrt(e > 0.0 ? e : 0.0);
}

LB_EXPORT void lb_yin_pitch(const double *frame, int n, int sr,
                            double f0_min, double f0_max, double threshold,
                            double *out_f0, double *out_conf, double *out_hnr) {
    *out_f0 = 0.0; *out_conf = 0.0; *out_hnr = 0.0;
    int min_lag = (int)(sr / f0_max);
    if (min_lag < 2) min_lag = 2;
    int max_lag = (int)(sr / f0_min);
    if (max_lag > n / 2) max_lag = n / 2;
    if (max_lag <= min_lag + 2) return;
    int w = n - max_lag;
    if (w < max_lag) { w = n / 2; if (max_lag > n - w) max_lag = n - w; }

    double *diff = (double *)calloc((size_t)(max_lag + 1), sizeof(double));
    double *cmndf = (double *)calloc((size_t)(max_lag + 1), sizeof(double));
    if (!diff || !cmndf) { free(diff); free(cmndf); return; }

    for (int tau = 1; tau <= max_lag; tau++) {
        double s = 0.0;
        for (int j = 0; j < w; j++) {
            double d = frame[j] - frame[j + tau];
            s += d * d;
        }
        diff[tau] = s;
    }
    cmndf[0] = 1.0;
    double run = 0.0;
    for (int tau = 1; tau <= max_lag; tau++) {
        run += diff[tau];
        cmndf[tau] = run > 1e-12 ? diff[tau] * (double)tau / run : 1.0;
    }
    int best_tau = -1;
    for (int tau = min_lag; tau < max_lag; tau++) {
        if (cmndf[tau] < threshold) {
            while (tau + 1 < max_lag && cmndf[tau + 1] < cmndf[tau]) tau++;
            best_tau = tau;
            break;
        }
    }
    if (best_tau == -1) { free(diff); free(cmndf); return; }

    double tau_ref = (double)best_tau;
    if (best_tau > 1 && best_tau < max_lag) {
        double y0 = cmndf[best_tau - 1], y1 = cmndf[best_tau], y2 = cmndf[best_tau + 1];
        double denom = 2.0 * (2.0 * y1 - y2 - y0);
        if (fabs(denom) > 1e-12) {
            double d = (y2 - y0) / denom;
            if (d > 0.5) d = 0.5;
            if (d < -0.5) d = -0.5;
            tau_ref += d;
        }
    }
    *out_f0 = (double)sr / tau_ref;
    *out_conf = 1.0 - cmndf[best_tau];
    free(diff);
    free(cmndf);
}
