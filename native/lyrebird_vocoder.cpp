/*
 * lyrebird_vocoder.cpp — Zero-dependency C++17 biquad formant bank & filter kernel.
 *
 * Build on Windows (MinGW/G++):
 *   g++ -O3 -std=c++17 -shared -o lyrebird_vocoder.dll lyrebird_vocoder.cpp -lm
 * Build on Windows (MSVC):
 *   cl /O2 /std:c++17 /LD lyrebird_vocoder.cpp /Fe:lyrebird_vocoder.dll
 */

#include <cmath>
#include <algorithm>

#ifdef _WIN32
#define LB_EXPORT extern "C" __declspec(dllexport)
#else
#define LB_EXPORT extern "C"
#endif

namespace {
constexpr double kPi = 3.14159265358979323846;

struct Biquad {
    double b0 = 0.0, a1 = 0.0, a2 = 0.0, z1 = 0.0, z2 = 0.0;

    void configure(double freq_hz, double bw_hz, int sr, double gain = 1.0) {
        const double fc = std::clamp(freq_hz, 60.0, sr * 0.46);
        const double bw = std::clamp(bw_hz, 25.0, 1400.0);
        const double r = std::exp(-kPi * bw / sr);
        const double theta = 2.0 * kPi * fc / sr;
        a1 = -2.0 * r * std::cos(theta);
        a2 = r * r;
        b0 = (1.0 - r) * std::sqrt(std::max(0.05, 1.0 - 2.0 * r * std::cos(2.0 * theta) + r * r)) * gain;
    }

    inline double process(double x) {
        const double y = b0 * x + z1;
        z1 = -a1 * y + z2;
        z2 = -a2 * y;
        return y;
    }
};
} // namespace

LB_EXPORT void lb_render_formant_bank(
    const double *excitation,
    int n_samples,
    int sample_rate,
    double f1, double b1,
    double f2, double b2,
    double f3, double b3,
    double f4, double b4,
    double lip_lift,
    double *out_samples
) {
    Biquad r1, r2, r3, r4;
    r1.configure(f1, b1, sample_rate, 1.05);
    r2.configure(f2, b2, sample_rate, 0.82);
    r3.configure(f3, b3, sample_rate, 0.45);
    r4.configure(f4, b4, sample_rate, 0.22);

    double prev_vt = 0.0;
    double smooth = 0.0;
    for (int i = 0; i < n_samples; ++i) {
        const double e = excitation[i];
        const double vt = 0.42 * r1.process(e)
                        + 0.42 * r2.process(e)
                        + 0.28 * r3.process(e)
                        + 0.15 * r4.process(e);
        const double rad = vt - lip_lift * prev_vt;
        prev_vt = vt;
        smooth += 0.72 * (rad - smooth);
        out_samples[i] = std::tanh(smooth * 1.45 * 1.1);
    }
}
