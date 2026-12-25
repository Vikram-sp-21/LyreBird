import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * LyreBirdEngine — Zero-dependency Java 17 HotSpot JIT DSP & Vocoder worker.
 *
 * Accelerates LyreBird's two heaviest numerical stages using primitive arrays
 * and a persistent big-endian binary stdin/stdout pipe:
 *   1. Full voice analysis (FFT, YIN pitch, LPC Levinson-Durbin, formants F1-F4,
 *      spectral centroid/rolloff/flatness/tilt, MFCCs, glottal pulse extraction)
 *   2. Full 16 kHz formant + source-filter vocoding with glottal table lookup,
 *      jitter/shimmer, coarticulation, fricatives/plosives, and lip radiation.
 */
public final class LyreBirdEngine {

    private static final byte CMD_PING = 1;
    private static final byte CMD_ANALYZE = 2;
    private static final byte CMD_VOCODE = 3;
    private static final byte CMD_EXIT = 9;

    // Segment flag bits for VOCODE
    private static final int FLAG_SIL = 1;
    private static final int FLAG_STOP = 2;
    private static final int FLAG_AFFRICATE = 4;
    private static final int FLAG_NASAL = 8;
    private static final int FLAG_VOWEL = 16;
    private static final int FLAG_FRIC = 32;
    private static final int FLAG_DIPHTHONG = 64;

    private LyreBirdEngine() {}

    public static void main(String[] args) throws IOException {
        DataInputStream in = new DataInputStream(new BufferedInputStream(System.in, 1 << 16));
        DataOutputStream out = new DataOutputStream(new BufferedOutputStream(System.out, 1 << 16));

        while (true) {
            int cmd;
            try {
                cmd = in.readUnsignedByte();
            } catch (EOFException eof) {
                break;
            }
            if (cmd == CMD_EXIT) {
                break;
            } else if (cmd == CMD_PING) {
                out.writeByte(0);
                out.writeInt(17);
                out.flush();
            } else if (cmd == CMD_ANALYZE) {
                handleAnalyze(in, out);
            } else if (cmd == CMD_VOCODE) {
                handleVocode(in, out);
            } else {
                out.writeByte(1);
                out.flush();
            }
        }
    }

    // ---------- Fast Iterative Radix-2 Cooley-Tukey FFT ----------

    private static int nextPow2(int n) {
        int p = 1;
        while (p < n) p <<= 1;
        return p;
    }

    private static void fftInPlace(double[] re, double[] im, boolean inverse) {
        int n = re.length;
        int j = 0;
        for (int i = 1; i < n; i++) {
            int bit = n >> 1;
            while ((j & bit) != 0) {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if (i < j) {
                double tr = re[i]; re[i] = re[j]; re[j] = tr;
                double ti = im[i]; im[i] = im[j]; im[j] = ti;
            }
        }
        double sign = inverse ? 1.0 : -1.0;
        for (int len = 2; len <= n; len <<= 1) {
            int half = len >> 1;
            double angle = sign * 2.0 * Math.PI / len;
            double wlenR = Math.cos(angle);
            double wlenI = Math.sin(angle);
            for (int i = 0; i < n; i += len) {
                double wr = 1.0, wi = 0.0;
                for (int k = 0; k < half; k++) {
                    int idx1 = i + k;
                    int idx2 = idx1 + half;
                    double ur = re[idx1], ui = im[idx1];
                    double vr = re[idx2] * wr - im[idx2] * wi;
                    double vi = re[idx2] * wi + im[idx2] * wr;
                    re[idx1] = ur + vr;
                    im[idx1] = ui + vi;
                    re[idx2] = ur - vr;
                    im[idx2] = ui - vi;
                    double nwr = wr * wlenR - wi * wlenI;
                    wi = wr * wlenI + wi * wlenR;
                    wr = nwr;
                }
            }
        }
        if (inverse) {
            double invN = 1.0 / n;
            for (int i = 0; i < n; i++) {
                re[i] *= invN;
                im[i] *= invN;
            }
        }
    }

    private static double[] hammingWindow(int len) {
        double[] w = new double[len];
        if (len <= 1) {
            Arrays.fill(w, 1.0);
            return w;
        }
        double scale = 2.0 * Math.PI / (len - 1);
        for (int i = 0; i < len; i++) {
            w[i] = 0.54 - 0.46 * Math.cos(scale * i);
        }
        return w;
    }

    private static double median(double[] vals, int count) {
        if (count <= 0) return 0.0;
        double[] copy = Arrays.copyOf(vals, count);
        Arrays.sort(copy);
        int mid = count / 2;
        return (count & 1) == 1 ? copy[mid] : 0.5 * (copy[mid - 1] + copy[mid]);
    }

    private static double medianList(List<Double> list) {
        int n = list.size();
        if (n == 0) return 0.0;
        double[] arr = new double[n];
        for (int i = 0; i < n; i++) arr[i] = list.get(i);
        return median(arr, n);
    }

    private static double percentile(double[] vals, int count, double pct) {
        if (count <= 0) return 0.0;
        double[] copy = Arrays.copyOf(vals, count);
        Arrays.sort(copy);
        double pos = Math.max(0.0, Math.min(1.0, pct / 100.0)) * (count - 1);
        int lo = (int) pos;
        int hi = Math.min(count - 1, lo + 1);
        double frac = pos - lo;
        return copy[lo] * (1.0 - frac) + copy[hi] * frac;
    }

    private static double hzToMel(double hz) {
        return 2595.0 * Math.log10(1.0 + Math.max(0.0, hz) / 700.0);
    }

    private static double melToHz(double mel) {
        return 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0);
    }

    private static double[][] buildMelBank(int sr, int nFft, int nMels) {
        double fMin = 80.0;
        double fMax = Math.min(7600.0, sr * 0.48);
        double melMin = hzToMel(fMin);
        double melMax = hzToMel(fMax);
        double step = (melMax - melMin) / (nMels + 1);
        int nBins = nFft / 2 + 1;
        int[] bins = new int[nMels + 2];
        for (int i = 0; i < nMels + 2; i++) {
            bins[i] = (int) Math.round(melToHz(melMin + i * step) * nFft / sr);
        }
        double[][] bank = new double[nMels][nBins];
        for (int m = 1; m <= nMels; m++) {
            int left = bins[m - 1], center = bins[m], right = bins[m + 1];
            if (center <= left) center = left + 1;
            if (right <= center) right = center + 1;
            for (int k = Math.max(0, left); k < Math.min(nBins, center); k++) {
                bank[m - 1][k] = (k - left) / (double) (center - left);
            }
            for (int k = Math.max(0, center); k < Math.min(nBins, right); k++) {
                bank[m - 1][k] = (right - k) / (double) (right - center);
            }
        }
        return bank;
    }

    // ---------- YIN Pitch Detection ----------

    private static double[] yinPitch(double[] x, int offset, int n, int sr,
                                     double f0Min, double f0Max, double threshold,
                                     double[] psq, double[] ar, double[] ai,
                                     double[] br, double[] bi, double[] diff, double[] cmndf) {
        int minLag = Math.max(2, (int) (sr / f0Max));
        int maxLag = Math.min(n / 2, (int) (sr / f0Min));
        if (maxLag <= minLag + 2) return new double[]{0.0, 0.0, 0.0};

        int w = n - maxLag;
        if (w < maxLag) {
            w = n / 2;
            maxLag = Math.min(maxLag, n - w);
            if (maxLag <= minLag + 2) return new double[]{0.0, 0.0, 0.0};
        }

        double acc = 0.0;
        psq[0] = 0.0;
        for (int i = 0; i < n; i++) {
            double v = x[offset + i];
            acc += v * v;
            psq[i + 1] = acc;
        }
        double e0 = psq[w];
        if (e0 < 1e-8) return new double[]{0.0, 0.0, 0.0};

        int size = ar.length;
        Arrays.fill(ar, 0.0);
        Arrays.fill(ai, 0.0);
        Arrays.fill(br, 0.0);
        Arrays.fill(bi, 0.0);
        for (int i = 0; i < w; i++) ar[w - 1 - i] = x[offset + i];
        for (int i = 0; i < n; i++) br[i] = x[offset + i];

        fftInPlace(ar, ai, false);
        fftInPlace(br, bi, false);
        for (int k = 0; k < size; k++) {
            double cr = ar[k] * br[k] - ai[k] * bi[k];
            double ci = ar[k] * bi[k] + ai[k] * br[k];
            ar[k] = cr;
            ai[k] = ci;
        }
        fftInPlace(ar, ai, true);

        for (int tau = 1; tau <= maxLag; tau++) {
            double eTau = psq[tau + w] - psq[tau];
            double rTau = ar[w - 1 + tau];
            double d = e0 + eTau - 2.0 * rTau;
            diff[tau] = d > 0.0 ? d : 0.0;
        }

        cmndf[0] = 1.0;
        double running = 0.0;
        for (int tau = 1; tau <= maxLag; tau++) {
            running += diff[tau];
            cmndf[tau] = running > 1e-12 ? diff[tau] * tau / running : 1.0;
        }

        int bestTau = -1;
        for (int tau = minLag; tau < maxLag; tau++) {
            if (cmndf[tau] < threshold) {
                while (tau + 1 < maxLag && cmndf[tau + 1] < cmndf[tau]) tau++;
                bestTau = tau;
                break;
            }
        }
        int globalTau = minLag;
        double globalMin = cmndf[minLag];
        for (int tau = minLag + 1; tau < maxLag; tau++) {
            if (cmndf[tau] < globalMin) {
                globalMin = cmndf[tau];
                globalTau = tau;
            }
        }
        if (bestTau == -1) {
            if (globalMin < 0.30) {
                bestTau = globalTau;
            } else {
                return new double[]{0.0, Math.max(0.0, 1.0 - globalMin), 0.0};
            }
        }

        double tauRefined = bestTau;
        if (bestTau > 1 && bestTau < maxLag) {
            double y0 = cmndf[bestTau - 1], y1 = cmndf[bestTau], y2 = cmndf[bestTau + 1];
            double denom = 2.0 * (2.0 * y1 - y2 - y0);
            if (Math.abs(denom) > 1e-12) {
                double delta = (y2 - y0) / denom;
                tauRefined = bestTau + Math.max(-0.5, Math.min(0.5, delta));
            }
        }

        double f0 = sr / tauRefined;
        if (f0 < f0Min || f0 > f0Max) return new double[]{0.0, 0.0, 0.0};

        double eTauBest = psq[bestTau + w] - psq[bestTau];
        double normDenom = Math.sqrt(Math.max(1e-12, e0 * eTauBest));
        double rNorm = Math.max(0.0, Math.min(0.995, ar[w - 1 + bestTau] / normDenom));
        double hnrDb = rNorm > 0.01 ? Math.max(0.0, Math.min(35.0, 10.0 * Math.log10(rNorm / (1.0 - rNorm)))) : 0.0;
        double conf = Math.max(0.0, Math.min(1.0, 1.0 - cmndf[bestTau]));
        return new double[]{f0, conf, hnrDb};
    }

    // ---------- LPC & Formants ----------

    private static double computeLpc(double[] x, int offset, int n, double[] win, int order,
                                     double[] aOut, double[] r, double[] fr, double[] fi) {
        Arrays.fill(fr, 0.0);
        Arrays.fill(fi, 0.0);
        for (int i = 0; i < n; i++) fr[i] = x[offset + i] * win[i];
        fftInPlace(fr, fi, false);
        for (int k = 0; k < fr.length; k++) {
            fr[k] = fr[k] * fr[k] + fi[k] * fi[k];
            fi[k] = 0.0;
        }
        fftInPlace(fr, fi, true);
        for (int k = 0; k <= order; k++) r[k] = fr[k];

        Arrays.fill(aOut, 0.0);
        aOut[0] = 1.0;
        if (r[0] <= 1e-12) return 0.0;
        r[0] *= 1.0001;

        double e = r[0];
        double[] aNew = new double[order + 1];
        for (int i = 1; i <= order; i++) {
            double acc = r[i];
            for (int j = 1; j < i; j++) acc += aOut[j] * r[i - j];
            double k = Math.abs(e) > 1e-12 ? -acc / e : 0.0;
            k = Math.max(-0.995, Math.min(0.995, k));
            System.arraycopy(aOut, 0, aNew, 0, order + 1);
            aNew[i] = k;
            for (int j = 1; j < i; j++) aNew[j] = aOut[j] + k * aOut[i - j];
            System.arraycopy(aNew, 0, aOut, 0, order + 1);
            e *= (1.0 - k * k);
            if (e <= 1e-12) { e = 1e-12; break; }
        }
        return Math.sqrt(Math.max(0.0, e));
    }

    private static int estimateFormants(double[] a, double gain, int sr, int nFft,
                                        double[] envRe, double[] envIm, double[] envDb,
                                        double[] outF, double[] outBw) {
        Arrays.fill(envRe, 0.0);
        Arrays.fill(envIm, 0.0);
        System.arraycopy(a, 0, envRe, 0, a.length);
        fftInPlace(envRe, envIm, false);
        int half = nFft / 2 + 1;
        double g = Math.max(gain, 1e-6);
        for (int k = 0; k < half; k++) {
            double magA = Math.sqrt(envRe[k] * envRe[k] + envIm[k] * envIm[k]);
            double magH = g / Math.max(magA, 1e-5);
            envDb[k] = 20.0 * Math.log10(Math.max(magH, 1e-6));
        }
        double df = sr / (double) nFft;
        int minBin = Math.max(2, (int) (220.0 / df));
        int maxBin = Math.min(half - 2, (int) (4600.0 / df));

        double[] pf = new double[16];
        double[] pb = new double[16];
        double[] ph = new double[16];
        int count = 0;

        for (int k = minBin; k < maxBin; k++) {
            double y0 = envDb[k - 1], y1 = envDb[k], y2 = envDb[k + 1];
            if (y1 > y0 && y1 >= y2) {
                double denom = 2.0 * (y0 - 2.0 * y1 + y2);
                double delta = Math.abs(denom) > 1e-9 ? Math.max(-0.5, Math.min(0.5, (y0 - y2) / denom)) : 0.0;
                double fPeak = (k + delta) * df;
                double target = y1 - 3.0;
                int left = k;
                while (left > 0 && envDb[left] > target) left--;
                int right = k;
                while (right < half - 1 && envDb[right] > target) right++;
                double bw = Math.max(40.0, Math.min(600.0, (right - left) * df));
                if (bw < 520.0) {
                    if (count > 0 && (fPeak - pf[count - 1]) < 180.0) {
                        if (y1 > ph[count - 1]) {
                            pf[count - 1] = fPeak;
                            pb[count - 1] = bw;
                            ph[count - 1] = y1;
                        }
                    } else if (count < pf.length) {
                        pf[count] = fPeak;
                        pb[count] = bw;
                        ph[count] = y1;
                        count++;
                    }
                }
            }
        }
        int outN = Math.min(4, count);
        for (int i = 0; i < outN; i++) {
            outF[i] = pf[i];
            outBw[i] = pb[i];
        }
        return outN;
    }

    private static double[] defaultGlottalPulse(int pulseLen) {
        double[] pulse = new double[pulseLen];
        double dc = 0.0;
        for (int i = 0; i < pulseLen; i++) {
            double t = i / (double) pulseLen;
            double val;
            if (t < 0.42) {
                val = 0.55 * Math.pow(Math.sin(Math.PI * t / 0.42), 1.3);
            } else if (t < 0.54) {
                val = -Math.sin(Math.PI * (t - 0.42) / 0.12);
            } else {
                double u = (t - 0.54) / 0.46;
                val = -0.18 * Math.exp(-5.0 * u) * Math.cos(Math.PI * 0.5 * u);
            }
            pulse[i] = val;
            dc += val;
        }
        dc /= pulseLen;
        double peak = 1e-6;
        for (int i = 0; i < pulseLen; i++) {
            pulse[i] -= dc;
            double av = Math.abs(pulse[i]);
            if (av > peak) peak = av;
        }
        for (int i = 0; i < pulseLen; i++) pulse[i] /= peak;
        return pulse;
    }

    // ---------- CMD_ANALYZE Handler ----------

    private static void handleAnalyze(DataInputStream in, DataOutputStream out) throws IOException {
        int sr = in.readInt();
        int n = in.readInt();
        double[] x = new double[n];
        for (int i = 0; i < n; i++) x[i] = in.readFloat();

        int frameLen = (int) (0.040 * sr);
        int hopLen = (int) (0.015 * sr);
        double hopSec = hopLen / (double) sr;
        int nFft = 1024;
        int nBins = nFft / 2 + 1;
        int lpcOrder = 18;
        double[] hamWin = hammingWindow(frameLen);
        double[][] melBank = buildMelBank(sr, nFft, 20);

        double[] xPe = new double[n];
        if (n > 0) {
            xPe[0] = x[0];
            for (int i = 1; i < n; i++) xPe[i] = x[i] - 0.95 * x[i - 1];
        }

        int nFrames = Math.max(0, (n - frameLen) / hopLen + 1);
        double[] energies = new double[nFrames];
        double peakRms = 1e-6;
        for (int f = 0; f < nFrames; f++) {
            int pos = f * hopLen;
            double s = 0.0;
            for (int i = 0; i < frameLen; i++) {
                double v = x[pos + i];
                s += v * v;
            }
            double e = Math.sqrt(s / frameLen);
            energies[f] = e;
            if (e > peakRms) peakRms = e;
        }
        double activeThr = Math.max(0.015, 0.14 * peakRms);
        double voicedThr = Math.max(0.020, 0.18 * peakRms);

        // Scratch buffers reused across frames (zero GC churn!)
        int yinSize = nextPow2(frameLen + frameLen);
        double[] psq = new double[frameLen + 1];
        double[] ar = new double[yinSize], ai = new double[yinSize];
        double[] br = new double[yinSize], bi = new double[yinSize];
        int maxLagCap = frameLen / 2 + 2;
        double[] diff = new double[maxLagCap], cmndf = new double[maxLagCap];

        double[] specRe = new double[nFft], specIm = new double[nFft];
        double[] ps = new double[nBins];
        double[] lpcR = new double[lpcOrder + 1], lpcA = new double[lpcOrder + 1];
        double[] envRe = new double[512], envIm = new double[512], envDb = new double[257];
        double[] fmF = new double[4], fmBw = new double[4];
        double[] resBuf = new double[frameLen];

        double[] frameF0 = new double[nFrames];
        double[] frameHnr = new double[nFrames];
        List<Double> voicedAmps = new ArrayList<>();
        List<Double> centroids = new ArrayList<>();
        List<Double> rolloffs = new ArrayList<>();
        List<Double> flatnesses = new ArrayList<>();
        List<Double> tilts = new ArrayList<>();
        List<Double> f1Vals = new ArrayList<>(), f2Vals = new ArrayList<>(), f3Vals = new ArrayList<>(), f4Vals = new ArrayList<>();
        List<Double> b1Vals = new ArrayList<>(), b2Vals = new ArrayList<>(), b3Vals = new ArrayList<>(), b4Vals = new ArrayList<>();
        List<double[]> voicedSummary = new ArrayList<>();
        double[] mfccSum = new double[12];
        int mfccCount = 0;

        double[] glottalAcc = new double[64];
        int glottalCount = 0;
        int activeFrames = 0;

        double df = sr / (double) nFft;
        double maxTiltF = Math.min(6000.0, sr * 0.48);

        for (int f = 0; f < nFrames; f++) {
            int pos = f * hopLen;
            double e = energies[f];
            if (e >= activeThr) activeFrames++;
            if (e < activeThr) continue;

            // ZCR
            int zc = 0;
            boolean prevPos = x[pos] >= 0.0;
            for (int i = 1; i < frameLen; i++) {
                boolean curPos = x[pos + i] >= 0.0;
                if (curPos != prevPos) { zc++; prevPos = curPos; }
            }
            double zcr = zc / (double) (frameLen - 1);

            double[] yin = yinPitch(x, pos, frameLen, sr, 60.0, 500.0, 0.20,
                                    psq, ar, ai, br, bi, diff, cmndf);
            double f0 = yin[0], conf = yin[1], hnr = yin[2];
            boolean isVoiced = f0 > 0.0 && e >= voicedThr && zcr < 0.35 && conf >= 0.50;

            if (!isVoiced) continue;
            frameF0[f] = f0;
            frameHnr[f] = hnr;
            voicedAmps.add(e);

            // Power spectrum (windowed) for spectral features
            Arrays.fill(specRe, 0.0);
            Arrays.fill(specIm, 0.0);
            for (int i = 0; i < frameLen; i++) specRe[i] = x[pos + i] * hamWin[i];
            fftInPlace(specRe, specIm, false);
            double totalPs = 1e-18, weighted = 0.0, logSum = 0.0, arithSum = 0.0;
            for (int k = 0; k < nBins; k++) {
                double p = specRe[k] * specRe[k] + specIm[k] * specIm[k];
                ps[k] = p;
                totalPs += p;
                weighted += (k * df) * p;
                if (k >= 1) {
                    logSum += Math.log(p + 1e-18);
                    arithSum += p;
                }
            }
            centroids.add(weighted / totalPs);

            double cum = 0.0, thr85 = 0.85 * totalPs, rolloff = sr * 0.5;
            for (int k = 0; k < nBins; k++) {
                cum += ps[k];
                if (cum >= thr85) { rolloff = k * df; break; }
            }
            rolloffs.add(rolloff);

            int cnt = nBins - 1;
            double flat = Math.max(0.0, Math.min(1.0, Math.exp(logSum / cnt) / (arithSum / cnt + 1e-18)));
            flatnesses.add(flat);

            // Spectral tilt (200..6000 Hz)
            double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
            int tn = 0;
            for (int k = 1; k < nBins; k++) {
                double freq = k * df;
                if (freq >= 200.0 && freq <= maxTiltF) {
                    double xv = Math.log(freq / 200.0) / Math.log(2.0);
                    double yv = 10.0 * Math.log10(ps[k] + 1e-18);
                    sx += xv; sy += yv; sxx += xv * xv; sxy += xv * yv; tn++;
                }
            }
            double tilt = -6.0;
            if (tn > 4) {
                double mx = sx / tn, my = sy / tn;
                tilt = (sxy - tn * mx * my) / (sxx - tn * mx * mx + 1e-12);
            }
            tilts.add(tilt);

            // MFCC on unwindowed power spectrum (matches Python analyzer)
            Arrays.fill(specRe, 0.0);
            Arrays.fill(specIm, 0.0);
            for (int i = 0; i < frameLen; i++) specRe[i] = x[pos + i];
            fftInPlace(specRe, specIm, false);
            for (int k = 0; k < nBins; k++) ps[k] = specRe[k] * specRe[k] + specIm[k] * specIm[k];
            double[] logE = new double[20];
            for (int m = 0; m < 20; m++) {
                double s = 0.0;
                double[] filt = melBank[m];
                for (int k = 0; k < nBins; k++) {
                    if (filt[k] > 0.0) s += filt[k] * ps[k];
                }
                logE[m] = Math.log(s + 1e-10);
            }
            double dctScale = Math.PI / 20.0;
            double dctNorm = Math.sqrt(2.0 / 20.0);
            for (int c = 0; c < 12; c++) {
                double acc = 0.0;
                for (int m = 0; m < 20; m++) acc += logE[m] * Math.cos(dctScale * (m + 0.5) * c);
                mfccSum[c] += acc * dctNorm;
            }
            mfccCount++;

            // LPC & Formants on pre-emphasized frame
            double gain = computeLpc(xPe, pos, frameLen, hamWin, lpcOrder, lpcA, lpcR, specRe, specIm);
            int nFm = estimateFormants(lpcA, gain, sr, 512, envRe, envIm, envDb, fmF, fmBw);
            if (nFm >= 3) {
                double f1 = fmF[0], f2 = fmF[1], f3 = fmF[2];
                if (f1 >= 200 && f1 <= 1150 && f2 >= 650 && f2 <= 2900 && f3 >= 1600 && f3 <= 4000) {
                    f1Vals.add(f1); f2Vals.add(f2); f3Vals.add(f3);
                    b1Vals.add(fmBw[0]); b2Vals.add(fmBw[1]); b3Vals.add(fmBw[2]);
                    if (nFm >= 4 && fmF[3] >= 2700 && fmF[3] <= 4600) {
                        f4Vals.add(fmF[3]); b4Vals.add(fmBw[3]);
                    }
                    if (voicedSummary.size() < 120) {
                        voicedSummary.add(new double[]{f0, e, hnr, f1, f2, f3, fmBw[0], fmBw[1], fmBw[2], tilt});
                    }
                }
            }

            // Glottal residual accumulation
            if (conf > 0.72 && glottalCount < 80) {
                for (int i = 0; i < frameLen; i++) {
                    double acc = xPe[pos + i];
                    int limit = Math.min(i, lpcOrder);
                    for (int k = 1; k <= limit; k++) acc += lpcA[k] * xPe[pos + i - k];
                    resBuf[i] = acc;
                }
                int p = (int) Math.round(sr / f0);
                if (p >= 18 && p <= frameLen - 4) {
                    int searchEnd = Math.min(frameLen - p, p * 2);
                    if (searchEnd > 1) {
                        int peakIdx = 0;
                        double peakAbs = 0.0;
                        for (int i = 0; i < searchEnd; i++) {
                            double av = Math.abs(resBuf[i]);
                            if (av > peakAbs) { peakAbs = av; peakIdx = i; }
                        }
                        double sign = resBuf[peakIdx] >= 0.0 ? 1.0 : -1.0;
                        int start = Math.max(0, Math.min(frameLen - p, peakIdx - (int) (0.18 * p)));
                        double segPeak = 0.0;
                        for (int i = 0; i < p; i++) {
                            double av = Math.abs(resBuf[start + i]);
                            if (av > segPeak) segPeak = av;
                        }
                        if (segPeak > 1e-6) {
                            for (int i = 0; i < 64; i++) {
                                double gp = i * (p - 1) / 63.0;
                                int idx = (int) gp;
                                double frac = gp - idx;
                                int nxt = Math.min(p - 1, idx + 1);
                                double v = (resBuf[start + idx] * (1.0 - frac) + resBuf[start + nxt] * frac) * (sign / segPeak);
                                glottalAcc[i] += v;
                            }
                            glottalCount++;
                        }
                    }
                }
            }
        }

        // Median smooth F0 contour (radius 2)
        double[] smoothF0 = new double[nFrames];
        double[] winBuf = new double[5];
        for (int i = 0; i < nFrames; i++) {
            if (frameF0[i] <= 0.0) continue;
            int wc = 0;
            for (int j = Math.max(0, i - 2); j < Math.min(nFrames, i + 3); j++) {
                if (frameF0[j] > 0.0) winBuf[wc++] = frameF0[j];
            }
            smoothF0[i] = wc > 0 ? median(winBuf, wc) : frameF0[i];
        }

        double[] validBuf = new double[nFrames];
        int validN = 0;
        for (int i = 0; i < nFrames; i++) if (smoothF0[i] > 0.0) validBuf[validN++] = smoothF0[i];

        if (validN > 0) {
            double med0 = median(validBuf, validN);
            int inN = 0;
            double[] inBuf = new double[validN];
            for (int i = 0; i < validN; i++) {
                if (validBuf[i] >= 0.60 * med0 && validBuf[i] <= 1.65 * med0) inBuf[inN++] = validBuf[i];
            }
            if (inN >= Math.max(3, validN / 2)) {
                validBuf = inBuf;
                validN = inN;
                for (int i = 0; i < nFrames; i++) {
                    if (smoothF0[i] > 0.0 && (smoothF0[i] < 0.60 * med0 || smoothF0[i] > 1.65 * med0)) {
                        smoothF0[i] = 0.0;
                    }
                }
            }
        }

        double voicedRatio = validN / (double) Math.max(1, activeFrames);
        double f0Med, f0Mean, f0Min, f0Max, f0P10, f0P90, f0StdSt;
        if (validN > 0) {
            f0Med = median(validBuf, validN);
            double sum = 0.0, mn = validBuf[0], mx = validBuf[0];
            for (int i = 0; i < validN; i++) {
                double v = validBuf[i];
                sum += v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            f0Mean = sum / validN;
            f0Min = mn;
            f0Max = mx;
            f0P10 = percentile(validBuf, validN, 10.0);
            f0P90 = percentile(validBuf, validN, 90.0);
            if (validN >= 2) {
                double[] st = new double[validN];
                double stSum = 0.0;
                for (int i = 0; i < validN; i++) {
                    st[i] = 12.0 * Math.log(Math.max(1e-6, validBuf[i]) / Math.max(1e-6, f0Med)) / Math.log(2.0);
                    stSum += st[i];
                }
                double stMean = stSum / validN, var = 0.0;
                for (int i = 0; i < validN; i++) {
                    double d = st[i] - stMean;
                    var += d * d;
                }
                f0StdSt = Math.sqrt(var / validN);
            } else {
                f0StdSt = 0.0;
            }
        } else {
            f0Med = f0Mean = 150.0;
            f0Min = f0P10 = 130.0;
            f0Max = f0P90 = 175.0;
            f0StdSt = 2.0;
        }

        // Jitter & Shimmer (steady voiced pairs)
        double jSum = 0.0; int jCnt = 0;
        double prevF = 0.0;
        for (int i = 0; i < nFrames; i++) {
            double f = smoothF0[i];
            if (f > 0.0 && prevF > 0.0) {
                double ratio = f / prevF;
                if (ratio >= 0.85 && ratio <= 1.18) {
                    double pCur = 1.0 / f, pPrv = 1.0 / prevF;
                    jSum += Math.abs(pCur - pPrv) / (0.5 * (pCur + pPrv));
                    jCnt++;
                }
            }
            prevF = f;
        }
        double jitterPct = jCnt > 0 ? Math.min(6.0, 100.0 * jSum / jCnt) : 0.6;

        double sSum = 0.0; int sCnt = 0;
        for (int i = 1; i < voicedAmps.size(); i++) {
            double a0 = voicedAmps.get(i - 1), a1 = voicedAmps.get(i);
            double rel = Math.abs(a1 - a0) / Math.max(1e-6, 0.5 * (a0 + a1));
            if (rel < 0.25) { sSum += rel; sCnt++; }
        }
        double shimmerPct = sCnt > 0 ? Math.min(12.0, 100.0 * sSum / sCnt) : 2.8;

        List<Double> hnrList = new ArrayList<>();
        for (int i = 0; i < nFrames; i++) if (frameHnr[i] > 0.0) hnrList.add(frameHnr[i]);
        double hnrDb = hnrList.isEmpty() ? 12.0 : medianList(hnrList);
        double centroidHz = centroids.isEmpty() ? 1600.0 : medianList(centroids);
        double rolloffHz = rolloffs.isEmpty() ? 3400.0 : medianList(rolloffs);
        double flatness = flatnesses.isEmpty() ? 0.08 : medianList(flatnesses);
        double tiltDb = tilts.isEmpty() ? -9.0 : medianList(tilts);

        double breathiness = Math.max(0.0, Math.min(1.0, (19.0 - hnrDb) / 18.0 + 0.35 * flatness));
        double brightness = Math.max(0.0, Math.min(1.0, (centroidHz - 550.0) / 1700.0));

        // Active energy dynamic range
        double[] actBuf = new double[nFrames];
        int actN = 0;
        for (int i = 0; i < nFrames; i++) if (energies[i] >= activeThr) actBuf[actN++] = energies[i];
        double energyDynDb = actN > 0
                ? 20.0 * Math.log10(Math.max(1e-4, percentile(actBuf, actN, 90.0)) / Math.max(1e-4, percentile(actBuf, actN, 10.0)))
                : 12.0;

        // Speaking rate (syllables/sec)
        double speakingRate = 3.5;
        if (nFrames >= 8) {
            double[] sm = new double[nFrames];
            double pk = 0.0;
            for (int i = 0; i < nFrames; i++) {
                double s = 0.0; int c = 0;
                for (int j = Math.max(0, i - 2); j < Math.min(nFrames, i + 3); j++) { s += energies[j]; c++; }
                sm[i] = s / c;
                if (sm[i] > pk) pk = sm[i];
            }
            if (pk < 1e-5) {
                speakingRate = 0.0;
            } else {
                double thr = 0.22 * pk;
                int minGap = Math.max(1, (int) Math.round(0.11 / hopSec));
                int peaks = 0, lastIdx = -minGap;
                for (int i = 1; i < nFrames - 1; i++) {
                    if (sm[i] >= thr && sm[i] >= sm[i - 1] && sm[i] > sm[i + 1] && (i - lastIdx) >= minGap) {
                        peaks++; lastIdx = i;
                    }
                }
                double dur = nFrames * hopSec;
                speakingRate = dur < 0.25 ? 3.5 : Math.max(1.0, Math.min(8.5, peaks / dur));
            }
        }

        double f1 = f1Vals.isEmpty() ? 520.0 : medianList(f1Vals);
        double f2 = f2Vals.isEmpty() ? 1550.0 : medianList(f2Vals);
        double f3 = f3Vals.isEmpty() ? 2550.0 : medianList(f3Vals);
        double f4 = f4Vals.isEmpty() ? Math.min(4200.0, f3 * 1.38) : medianList(f4Vals);
        double b1 = b1Vals.isEmpty() ? 95.0 : medianList(b1Vals);
        double b2 = b2Vals.isEmpty() ? 130.0 : medianList(b2Vals);
        double b3 = b3Vals.isEmpty() ? 190.0 : medianList(b3Vals);
        double b4 = b4Vals.isEmpty() ? 260.0 : medianList(b4Vals);

        double vtlScale = Math.max(0.70, Math.min(1.30,
                0.15 * (445.0 / Math.max(260.0, f1)) +
                0.30 * (1260.0 / Math.max(750.0, f2)) +
                0.55 * (2530.0 / Math.max(1750.0, f3))));

        double[] glottalPulse;
        if (glottalCount < 3) {
            glottalPulse = defaultGlottalPulse(64);
        } else {
            glottalPulse = new double[64];
            double dc = 0.0;
            for (int i = 0; i < 64; i++) { glottalPulse[i] = glottalAcc[i] / glottalCount; dc += glottalPulse[i]; }
            dc /= 64.0;
            double pk = 1e-6;
            for (int i = 0; i < 64; i++) {
                glottalPulse[i] -= dc;
                double av = Math.abs(glottalPulse[i]);
                if (av > pk) pk = av;
            }
            if (pk < 1e-6) glottalPulse = defaultGlottalPulse(64);
            else for (int i = 0; i < 64; i++) glottalPulse[i] /= pk;
        }

        int step = Math.max(1, nFrames / 80);
        int contourLen = (nFrames + step - 1) / step;

        // Write binary response
        out.writeByte(0);
        out.writeDouble(f0Med);
        out.writeDouble(f0Mean);
        out.writeDouble(f0Min);
        out.writeDouble(f0Max);
        out.writeDouble(f0P10);
        out.writeDouble(f0P90);
        out.writeDouble(f0StdSt);
        out.writeDouble(voicedRatio);
        out.writeDouble(hnrDb);
        out.writeDouble(breathiness);
        out.writeDouble(brightness);
        out.writeDouble(centroidHz);
        out.writeDouble(rolloffHz);
        out.writeDouble(flatness);
        out.writeDouble(tiltDb);
        out.writeDouble(jitterPct);
        out.writeDouble(shimmerPct);
        out.writeDouble(speakingRate);
        out.writeDouble(energyDynDb);
        out.writeDouble(f1); out.writeDouble(f2); out.writeDouble(f3); out.writeDouble(f4);
        out.writeDouble(b1); out.writeDouble(b2); out.writeDouble(b3); out.writeDouble(b4);
        out.writeDouble(vtlScale);

        for (int c = 0; c < 12; c++) {
            out.writeDouble(mfccCount > 0 ? mfccSum[c] / mfccCount : 0.0);
        }
        for (int i = 0; i < 64; i++) {
            out.writeDouble(glottalPulse[i]);
        }
        out.writeInt(contourLen);
        for (int i = 0; i < nFrames; i += step) {
            out.writeFloat((float) smoothF0[i]);
        }
        out.writeInt(voicedSummary.size());
        for (double[] row : voicedSummary) {
            for (int j = 0; j < 10; j++) out.writeFloat((float) row[j]);
        }
        out.flush();
    }

    // ---------- Biquad Resonator & CMD_VOCODE Handler ----------

    private static final class Biquad {
        double b0, a1, a2, z1, z2;

        void configure(double freqHz, double bwHz, int sr, double gain) {
            double fc = Math.max(60.0, Math.min(sr * 0.46, freqHz));
            double bw = Math.max(25.0, Math.min(1400.0, bwHz));
            double r = Math.exp(-Math.PI * bw / sr);
            double theta = 2.0 * Math.PI * fc / sr;
            a1 = -2.0 * r * Math.cos(theta);
            a2 = r * r;
            b0 = (1.0 - r) * Math.sqrt(Math.max(0.05, 1.0 - 2.0 * r * Math.cos(2.0 * theta) + r * r)) * gain;
        }

        double process(double x) {
            double y = b0 * x + z1;
            z1 = -a1 * y + z2;
            z2 = -a2 * y;
            return y;
        }
    }

    private static double cosineLerp(double a, double b, double t) {
        double ct = Math.max(0.0, Math.min(1.0, t));
        double u = 0.5 * (1.0 - Math.cos(Math.PI * ct));
        return a + (b - a) * u;
    }

    private static void handleVocode(DataInputStream in, DataOutputStream out) throws IOException {
        int sr = in.readInt();
        double f0Base = Math.max(62.0, Math.min(420.0, in.readDouble()));
        double breathAmt = Math.max(0.02, Math.min(0.65, in.readDouble()));
        double jitterAmt = Math.max(0.002, Math.min(0.025, in.readDouble() / 100.0 * 0.7));
        double shimmerAmt = Math.max(0.01, Math.min(0.10, in.readDouble() / 100.0 * 0.6));
        double tiltDb = in.readDouble();
        double vtlScale = in.readDouble();
        long seed = in.readLong();

        double[] glottalTbl = new double[64];
        for (int i = 0; i < 64; i++) glottalTbl[i] = in.readDouble();

        int nSegs = in.readInt();
        int[] flags = new int[nSegs];
        double[] durMs = new double[nSegs];
        double[] f1a = new double[nSegs], f2a = new double[nSegs], f3a = new double[nSegs], f4a = new double[nSegs];
        double[] f1e = new double[nSegs], f2e = new double[nSegs], f3e = new double[nSegs];
        double[] b1a = new double[nSegs], b2a = new double[nSegs], b3a = new double[nSegs], b4a = new double[nSegs];
        double[] voiA = new double[nSegs], pDelta = new double[nSegs], engA = new double[nSegs], noiA = new double[nSegs];
        double[] nCenter = new double[nSegs], nBw = new double[nSegs], nGain = new double[nSegs];

        int totalSamples = 0;
        for (int i = 0; i < nSegs; i++) {
            flags[i] = in.readInt();
            durMs[i] = Math.max(16.0, in.readDouble());
            f1a[i] = in.readDouble(); f2a[i] = in.readDouble(); f3a[i] = in.readDouble(); f4a[i] = in.readDouble();
            f1e[i] = in.readDouble(); f2e[i] = in.readDouble(); f3e[i] = in.readDouble();
            b1a[i] = in.readDouble(); b2a[i] = in.readDouble(); b3a[i] = in.readDouble(); b4a[i] = in.readDouble();
            voiA[i] = in.readDouble(); pDelta[i] = in.readDouble(); engA[i] = in.readDouble(); noiA[i] = in.readDouble();
            nCenter[i] = in.readDouble(); nBw[i] = in.readDouble(); nGain[i] = in.readDouble();
            totalSamples += Math.max(16, (int) Math.round(durMs[i] * 0.001 * sr));
        }

        double[] pcm = new double[totalSamples];
        Random rng = new Random(seed);
        double tiltNorm = Math.max(0.0, Math.min(1.0, (tiltDb + 13.0) / 9.0));
        double lipLift = 0.28 + 0.58 * tiltNorm;
        double prevVtRaw = 0.0, tiltState = 0.0;
        double phase = 0.0, shimmerCur = 1.0, jitterCur = 1.0, prevF0Hz = f0Base;
        int subFrame = 40;
        int pos = 0;

        Biquad rF1 = new Biquad(), rF2 = new Biquad(), rF3 = new Biquad(), rF4 = new Biquad();
        Biquad rNasal = new Biquad(), rNoise = new Biquad();
        rNasal.configure(265.0, 95.0, sr, 0.95);

        for (int idx = 0; idx < nSegs; idx++) {
            int fl = flags[idx];
            int nSamp = Math.max(16, (int) Math.round(durMs[idx] * 0.001 * sr));
            if ((fl & FLAG_SIL) != 0) {
                for (int i = 0; i < nSamp; i++) {
                    double y = 0.40 * rF1.process(0.0) + 0.34 * rF2.process(0.0)
                             + 0.20 * rF3.process(0.0) + 0.08 * rF4.process(0.0);
                    double rad = y - lipLift * prevVtRaw;
                    prevVtRaw = y;
                    tiltState += 0.72 * (rad - tiltState);
                    pcm[pos++] = tiltState * 0.35;
                }
                continue;
            }

            int pIdx = idx > 0 ? idx - 1 : idx;
            int nIdx = idx + 1 < nSegs ? idx + 1 : idx;
            boolean prevIsSpeech = (flags[pIdx] & FLAG_SIL) == 0;
            boolean nextIsSpeech = (flags[nIdx] & FLAG_SIL) == 0;

            boolean pDiph = (flags[pIdx] & FLAG_DIPHTHONG) != 0;
            double pf1 = pDiph ? f1e[pIdx] : f1a[pIdx];
            double pf2 = pDiph ? f2e[pIdx] : f2a[pIdx];
            double pf3 = pDiph ? f3e[pIdx] : f3a[pIdx];
            double pf4 = f4a[pIdx];
            double nf1 = f1a[nIdx], nf2 = f2a[nIdx], nf3 = f3a[nIdx], nf4 = f4a[nIdx];

            double targetF0 = Math.max(58.0, Math.min(460.0, f0Base * Math.pow(2.0, pDelta[idx] / 12.0)));
            double voiBase = voiA[idx], engBase = engA[idx], noiBase = noiA[idx];
            double b1 = b1a[idx], b2 = b2a[idx], b3 = b3a[idx], b4 = b4a[idx];
            boolean isStop = (fl & FLAG_STOP) != 0;
            boolean isAffr = (fl & FLAG_AFFRICATE) != 0;
            boolean isNasal = (fl & FLAG_NASAL) != 0;
            boolean isVowel = (fl & FLAG_VOWEL) != 0;
            boolean isFric = (fl & FLAG_FRIC) != 0;
            boolean isDiph = (fl & FLAG_DIPHTHONG) != 0;

            double ncScaled = Math.max(900.0, Math.min(7200.0, nCenter[idx] / (0.35 + 0.65 * vtlScale)));
            rNoise.configure(ncScaled, nBw[idx], sr, nGain[idx]);

            for (int i = 0; i < nSamp; i++) {
                double t = i / (double) Math.max(1, nSamp - 1);
                double cf1 = isDiph ? cosineLerp(f1a[idx], f1e[idx], t) : f1a[idx];
                double cf2 = isDiph ? cosineLerp(f2a[idx], f2e[idx], t) : f2a[idx];
                double cf3 = isDiph ? cosineLerp(f3a[idx], f3e[idx], t) : f3a[idx];
                double cf4 = f4a[idx];
                double f1 = cf1, f2 = cf2, f3 = cf3, f4 = cf4;
                if (prevIsSpeech && t < 0.24) {
                    double b = (0.24 - t) / 0.24 * 0.45;
                    f1 = cf1 * (1.0 - b) + pf1 * b;
                    f2 = cf2 * (1.0 - b) + pf2 * b;
                    f3 = cf3 * (1.0 - b) + pf3 * b;
                    f4 = cf4 * (1.0 - b) + pf4 * b;
                } else if (nextIsSpeech && t > 0.76) {
                    double b = (t - 0.76) / 0.24 * 0.45;
                    f1 = cf1 * (1.0 - b) + nf1 * b;
                    f2 = cf2 * (1.0 - b) + nf2 * b;
                    f3 = cf3 * (1.0 - b) + nf3 * b;
                    f4 = cf4 * (1.0 - b) + nf4 * b;
                }

                double env, burstGate;
                if (isStop) {
                    if (t < 0.45) { env = 0.22 * voiBase; burstGate = 0.0; }
                    else if (t < 0.62) { env = 0.95 * Math.pow(Math.sin(Math.PI * (t - 0.45) / 0.17), 0.7); burstGate = 1.0; }
                    else { double u = (t - 0.62) / 0.38; env = 0.45 * (1.0 - 0.65 * u); burstGate = (1.0 - u) * 0.75; }
                } else if (isAffr) {
                    if (t < 0.25) { env = 0.16 * voiBase; burstGate = 0.0; }
                    else if (t < 0.40) { env = 0.95; burstGate = 1.0; }
                    else { env = 0.85 * (1.0 - 0.45 * ((t - 0.40) / 0.60)); burstGate = 0.90; }
                } else {
                    double attack = !prevIsSpeech ? Math.min(1.0, t / 0.12) : Math.min(1.0, t / 0.06);
                    double release = !nextIsSpeech ? Math.min(1.0, (1.0 - t) / 0.14) : Math.min(1.0, (1.0 - t) / 0.06);
                    env = Math.max(0.05, Math.sin(0.5 * Math.PI * Math.min(attack, release)));
                    burstGate = 1.0;
                }

                double vib = 1.0 + 0.0055 * Math.sin(2.0 * Math.PI * 5.2 * (pos / (double) sr));
                double curF0 = cosineLerp(prevF0Hz, targetF0, Math.min(1.0, t * 2.2)) * vib * jitterCur;

                if (i % subFrame == 0) {
                    rF1.configure(f1, b1, sr, 1.05);
                    rF2.configure(f2, b2, sr, 0.82);
                    rF3.configure(f3, b3, sr, 0.45);
                    rF4.configure(f4, b4, sr, 0.22);
                }

                phase += curF0 / sr;
                if (phase >= 1.0) {
                    phase -= 1.0;
                    jitterCur = 1.0 + rng.nextGaussian() * jitterAmt;
                    shimmerCur = Math.max(0.75, Math.min(1.25, 1.0 + rng.nextGaussian() * shimmerAmt));
                }

                double tblPos = phase * 64.0;
                int ti = ((int) tblPos) & 63;
                int tn = (ti + 1) & 63;
                double tf = tblPos - (int) tblPos;
                double glottal = (glottalTbl[ti] * (1.0 - tf) + glottalTbl[tn] * tf) * shimmerCur;

                double white = rng.nextDouble() * 2.0 - 1.0;
                double aspiration = isVowel ? white * (0.04 + 0.22 * breathAmt) : 0.0;
                double voicedExc = (glottal + aspiration) * voiBase * engBase * env;

                double vt = 0.42 * rF1.process(voicedExc)
                          + 0.42 * rF2.process(voicedExc)
                          + 0.28 * rF3.process(voicedExc)
                          + 0.15 * rF4.process(voicedExc);
                if (isNasal) vt = 0.46 * vt + 0.64 * rNasal.process(voicedExc);

                double vtRad = vt - lipLift * prevVtRaw;
                prevVtRaw = vt;

                double sample = vtRad;
                if (isFric || isStop || isAffr || noiBase > 0.25) {
                    double ng = noiBase * engBase * env * burstGate * (isStop ? 0.62 : 0.48);
                    sample = vtRad + rNoise.process(white * ng);
                }
                tiltState += 0.72 * (sample - tiltState);
                pcm[pos++] = Math.tanh(tiltState * 1.45 * 1.1);
            }
            prevF0Hz = targetF0;
        }

        // Anti-click fade + peak normalize to 0.90
        int fadeN = Math.min(totalSamples / 4, (int) (0.012 * sr));
        for (int i = 0; i < fadeN; i++) {
            double w = i / (double) Math.max(1, fadeN);
            pcm[i] *= w;
            pcm[totalSamples - 1 - i] *= w;
        }
        double peak = 0.0;
        for (int i = 0; i < totalSamples; i++) {
            double av = Math.abs(pcm[i]);
            if (av > peak) peak = av;
        }
        double gain = peak > 1e-8 ? 0.90 / peak : 1.0;

        out.writeByte(0);
        out.writeInt(totalSamples);
        for (int i = 0; i < totalSamples; i++) {
            out.writeFloat((float) (pcm[i] * gain));
        }
        out.flush();
    }
}
