"""Multi-language acceleration bridge for LyreBird.

Priority order:
  1. Optional compiled C/C++ shared libraries (native/lyrebird_dsp.dll, lyrebird_vocoder.dll)
  2. Persistent Java 17 HotSpot JIT worker (native/LyreBirdEngine.class) via binary pipes
  3. Pure Python 3.14 fallback (always available)

Zero external Python packages required.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import shutil
import struct
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

NATIVE_DIR = Path(__file__).resolve().parent.parent / "native"
JAVA_CLASS = NATIVE_DIR / "LyreBirdEngine.class"
C_DSP_DLL = NATIVE_DIR / "lyrebird_dsp.dll"
CPP_VOC_DLL = NATIVE_DIR / "lyrebird_vocoder.dll"

_CMD_PING = 1
_CMD_ANALYZE = 2
_CMD_VOCODE = 3
_CMD_EXIT = 9

# Segment flag bits matching LyreBirdEngine.java
FLAG_SIL = 1
FLAG_STOP = 2
FLAG_AFFRICATE = 4
FLAG_NASAL = 8
FLAG_VOWEL = 16
FLAG_FRIC = 32
FLAG_DIPHTHONG = 64


def _disabled() -> bool:
    return os.environ.get("LYREBIRD_NO_ACCEL", "").strip() in {"1", "true", "yes"}


def _read_exact(stream, n_bytes: int) -> bytes:
    """Read exactly n_bytes from a binary pipe, raising EOFError on short read."""
    chunks: List[bytes] = []
    remaining = n_bytes
    while remaining > 0:
        data = stream.read(remaining)
        if not data:
            raise EOFError("Accelerator worker closed pipe unexpectedly.")
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


class _JavaWorker:
    """Thread-safe persistent Java 17 JIT DSP & Vocoder subprocess."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._failed = False
        atexit.register(self.close)

    def _ensure_started(self) -> Optional[subprocess.Popen[bytes]]:
        if self._failed or _disabled():
            return None
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        java_exe = shutil.which("java")
        if not java_exe or not JAVA_CLASS.exists():
            self._failed = True
            return None

        try:
            proc = subprocess.Popen(
                [java_exe, "-cp", str(NATIVE_DIR), "LyreBirdEngine"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            # Ping handshake
            assert proc.stdin and proc.stdout
            proc.stdin.write(bytes([_CMD_PING]))
            proc.stdin.flush()
            status, ver = struct.unpack(">BI", _read_exact(proc.stdout, 5))
            if status != 0 or ver < 17:
                proc.terminate()
                self._failed = True
                return None
            self._proc = proc
            return proc
        except Exception:
            self._failed = True
            return None

    def available(self) -> bool:
        with self._lock:
            return self._ensure_started() is not None

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            if proc is not None and proc.poll() is None:
                try:
                    if proc.stdin:
                        proc.stdin.write(bytes([_CMD_EXIT]))
                        proc.stdin.flush()
                        proc.stdin.close()
                    proc.wait(timeout=1.5)
                except Exception:
                    proc.kill()

    def analyze(self, samples: Sequence[float], sample_rate: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            proc = self._ensure_started()
            if proc is None or not proc.stdin or not proc.stdout:
                return None
            try:
                n = len(samples)
                header = struct.pack(">Bii", _CMD_ANALYZE, int(sample_rate), n)
                body = struct.pack(f">{n}f", *samples)
                proc.stdin.write(header)
                proc.stdin.write(body)
                proc.stdin.flush()

                status = _read_exact(proc.stdout, 1)[0]
                if status != 0:
                    return None

                # 28 scalar doubles + 12 mfcc + 64 glottal = 104 doubles
                vals = struct.unpack(">104d", _read_exact(proc.stdout, 104 * 8))
                (contour_len,) = struct.unpack(">i", _read_exact(proc.stdout, 4))
                contour = list(struct.unpack(f">{contour_len}f", _read_exact(proc.stdout, contour_len * 4)))
                (n_summary,) = struct.unpack(">i", _read_exact(proc.stdout, 4))
                summary: List[List[float]] = []
                if n_summary > 0:
                    raw_sum = struct.unpack(f">{n_summary * 10}f", _read_exact(proc.stdout, n_summary * 40))
                    for i in range(n_summary):
                        base = i * 10
                        summary.append([round(raw_sum[base + j], 4) for j in range(10)])

                return {
                    "f0_median": vals[0],
                    "f0_mean": vals[1],
                    "f0_min": vals[2],
                    "f0_max": vals[3],
                    "f0_p10": vals[4],
                    "f0_p90": vals[5],
                    "f0_std_st": vals[6],
                    "voiced_ratio": vals[7],
                    "hnr_db": vals[8],
                    "breathiness": vals[9],
                    "brightness": vals[10],
                    "spectral_centroid_hz": vals[11],
                    "spectral_rolloff_hz": vals[12],
                    "spectral_flatness": vals[13],
                    "spectral_tilt_db_oct": vals[14],
                    "jitter_pct": vals[15],
                    "shimmer_pct": vals[16],
                    "speaking_rate_sps": vals[17],
                    "energy_dynamic_db": vals[18],
                    "formants_hz": list(vals[19:23]),
                    "formant_bws_hz": list(vals[23:27]),
                    "vocal_tract_scale": vals[27],
                    "mean_mfcc": list(vals[28:40]),
                    "glottal_pulse": list(vals[40:104]),
                    "pitch_contour_hz": contour,
                    "voiced_frames_summary": summary,
                }
            except Exception:
                self._proc = None
                return None

    def vocode(
        self,
        sample_rate: int,
        f0_base: float,
        breath_amt: float,
        jitter_pct: float,
        shimmer_pct: float,
        tilt_db: float,
        vtl_scale: float,
        seed: int,
        glottal_tbl: Sequence[float],
        segments: Sequence[Tuple],
    ) -> Optional[List[float]]:
        with self._lock:
            proc = self._ensure_started()
            if proc is None or not proc.stdin or not proc.stdout:
                return None
            try:
                head = struct.pack(
                    ">Biddddddq",
                    _CMD_VOCODE,
                    int(sample_rate),
                    float(f0_base),
                    float(breath_amt),
                    float(jitter_pct),
                    float(shimmer_pct),
                    float(tilt_db),
                    float(vtl_scale),
                    int(seed),
                )
                g_bytes = struct.pack(">64d", *glottal_tbl)
                n_seg_bytes = struct.pack(">i", len(segments))
                seg_fmt = ">i19d"
                seg_bytes = b"".join(struct.pack(seg_fmt, *s) for s in segments)

                proc.stdin.write(head)
                proc.stdin.write(g_bytes)
                proc.stdin.write(n_seg_bytes)
                proc.stdin.write(seg_bytes)
                proc.stdin.flush()

                status = _read_exact(proc.stdout, 1)[0]
                if status != 0:
                    return None
                (n_out,) = struct.unpack(">i", _read_exact(proc.stdout, 4))
                if n_out <= 0:
                    return []
                return list(struct.unpack(f">{n_out}f", _read_exact(proc.stdout, n_out * 4)))
            except Exception:
                self._proc = None
                return None


_JAVA = _JavaWorker()

# Optional C/C++ DLL detection via ctypes
_C_DSP_LIB = None
_CPP_VOC_LIB = None
if not _disabled():
    if C_DSP_DLL.exists():
        try:
            _C_DSP_LIB = ctypes.CDLL(str(C_DSP_DLL))
        except OSError:
            _C_DSP_LIB = None
    if CPP_VOC_DLL.exists():
        try:
            _CPP_VOC_LIB = ctypes.CDLL(str(CPP_VOC_DLL))
        except OSError:
            _CPP_VOC_LIB = None


def get_backend_info() -> Dict[str, Any]:
    """Return active multi-language acceleration backend metadata."""
    java_ok = _JAVA.available()
    engines: List[str] = []
    if _C_DSP_LIB is not None:
        engines.append("C99 DSP")
    if _CPP_VOC_LIB is not None:
        engines.append("C++17 Vocoder")
    if java_ok:
        engines.append("Java 17 JIT")
    engines.append("Python 3.14")

    if java_ok:
        active = "Java 17 JIT + Python"
    elif _C_DSP_LIB is not None or _CPP_VOC_LIB is not None:
        active = "C/C++ Native + Python"
    else:
        active = "Pure Python"

    return {
        "active": active,
        "java_enabled": java_ok,
        "c_dsp_enabled": _C_DSP_LIB is not None,
        "cpp_vocoder_enabled": _CPP_VOC_LIB is not None,
        "engines": engines,
    }


def analyze_fast(samples: Sequence[float], sample_rate: int) -> Optional[Dict[str, Any]]:
    """Run accelerated full voice analysis if Java 17 JIT engine is ready."""
    return _JAVA.analyze(samples, sample_rate)


def vocode_fast(
    sample_rate: int,
    f0_base: float,
    breath_amt: float,
    jitter_pct: float,
    shimmer_pct: float,
    tilt_db: float,
    vtl_scale: float,
    seed: int,
    glottal_tbl: Sequence[float],
    segments: Sequence[Tuple],
) -> Optional[List[float]]:
    """Run accelerated source-filter vocoding if Java 17 JIT engine is ready."""
    return _JAVA.vocode(
        sample_rate, f0_base, breath_amt, jitter_pct, shimmer_pct,
        tilt_db, vtl_scale, seed, glottal_tbl, segments,
    )
