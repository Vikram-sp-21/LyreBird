"""Pure-Python Web App Server for LyreBird.

Zero external libraries. Zero APIs. Uses only Python's standard library
(`http.server`, `json`, `base64`, `io`, `threading`, `wave`, `pathlib`).

Run:
    python lyrebird_web.py
Then open:
    http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import struct
import threading
import time
import wave
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

from lyrebird import __version__
from lyrebird.accel import get_backend_info
from lyrebird.analyzer import VoiceProfile, analyze_audio, analyze_wav
from lyrebird.audio import TARGET_SAMPLE_RATE, read_wav
from lyrebird.g2p import format_phonemes, text_to_phonemes
from lyrebird.neural import LyreBirdModel
from lyrebird.vocoder import generate_synthetic_voice_note, synthesize_sequence

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
MODEL_PATH = ROOT_DIR / "models" / "lyrebird_model.json"
DEMO_DIR = ROOT_DIR / "demo_output"


def _wav_bytes_to_samples(raw_bytes: bytes) -> Tuple[list[float], int]:
    """Decode uncompressed PCM WAV bytes in memory without touching disk."""
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except wave.Error as exc:
        raise ValueError(f"Invalid PCM WAV audio: {exc}") from exc

    if n_frames == 0 or not raw:
        return [], sample_rate

    if sample_width == 1:
        vals = struct.unpack(f"<{len(raw)}B", raw)
        samples = [(v - 128) / 128.0 for v in vals]
    elif sample_width == 2:
        count = len(raw) // 2
        vals = struct.unpack(f"<{count}h", raw)
        samples = [v / 32768.0 for v in vals]
    elif sample_width == 3:
        samples = []
        mv = memoryview(raw)
        for i in range(0, len(raw) - 2, 3):
            val = mv[i] | (mv[i + 1] << 8) | (mv[i + 2] << 16)
            if val & 0x800000:
                val -= 0x1000000
            samples.append(val / 8388608.0)
    elif sample_width == 4:
        count = len(raw) // 4
        vals = struct.unpack(f"<{count}i", raw)
        samples = [v / 2147483648.0 for v in vals]
    else:
        raise ValueError(f"Unsupported sample width: {sample_width * 8}-bit")

    if n_channels > 1:
        mono: list[float] = []
        inv_ch = 1.0 / n_channels
        for i in range(0, len(samples) - n_channels + 1, n_channels):
            acc = 0.0
            for c in range(n_channels):
                acc += samples[i + c]
            mono.append(acc * inv_ch)
        samples = mono

    return samples, sample_rate


def _samples_to_wav_bytes(
    samples: list[float], sample_rate: int = TARGET_SAMPLE_RATE, normalize_peak: float = 0.92
) -> bytes:
    """Encode mono float samples into 16-bit PCM WAV bytes in memory."""
    data = list(samples)
    if data and normalize_peak > 0:
        peak = max(abs(x) for x in data)
        if peak > 1e-8:
            g = normalize_peak / peak
            data = [x * g for x in data]
    pcm = [int(round(max(-1.0, min(1.0, x)) * 32767.0)) for x in data]
    raw = struct.pack(f"<{len(pcm)}h", *pcm) if pcm else b""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return buf.getvalue()


def _decode_b64_wav(b64_str: str) -> bytes:
    """Decode base64 or data-URI base64 audio string."""
    s = b64_str.strip()
    if "," in s and s.startswith("data:"):
        s = s.split(",", 1)[1]
    return base64.b64decode(s)


def _downsample_waveform(samples: list[float], points: int = 180) -> list[float]:
    """Return peak-envelope waveform points in [0, 1] for crisp canvas display."""
    if not samples:
        return []
    n = len(samples)
    step = max(1, n // points)
    out: list[float] = []
    for i in range(0, n, step):
        seg = samples[i : i + step]
        out.append(round(max(abs(x) for x in seg), 4))
        if len(out) >= points:
            break
    return out


class AppState:
    """Thread-safe container holding the loaded LyreBird AI model."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.lock = threading.Lock()
        self.model: LyreBirdModel = self._load_or_init()

    def _load_or_init(self) -> LyreBirdModel:
        if self.model_path.exists():
            return LyreBirdModel.load(self.model_path)
        print(f"[LyreBird Web] No saved model at {self.model_path}. Training from scratch...")
        m = LyreBirdModel()
        m.train_from_scratch(verbose=True)
        m.save(self.model_path)
        return m

    def status_dict(self) -> Dict[str, Any]:
        with self.lock:
            hist = self.model.train_history or {}
            mse_list = hist.get("acoustic_mse", [])
            reg_list = hist.get("register_acc", [])
            char_list = hist.get("character_acc", [])
            return {
                "version": __version__,
                "trained": self.model.trained,
                "model_path": str(self.model_path.name),
                "acoustic_mse": mse_list[-1] if mse_list else None,
                "register_acc": reg_list[-1] if reg_list else None,
                "character_acc": char_list[-1] if char_list else None,
                "history": hist,
                "sample_rate": TARGET_SAMPLE_RATE,
                "backend": get_backend_info(),
            }

    def retrain(self, epochs: int = 28, lr: float = 0.012, seed: int = 2026) -> Dict[str, Any]:
        t0 = time.perf_counter()
        epochs = max(4, min(60, int(epochs)))
        lr = max(0.001, min(0.05, float(lr)))
        new_model = LyreBirdModel(seed=int(seed))
        metrics = new_model.train_from_scratch(epochs=epochs, lr=lr, verbose=False, seed=int(seed))
        new_model.save(self.model_path)
        with self.lock:
            self.model = new_model
            hist = new_model.train_history
        return {
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "metrics": metrics,
            "history": hist,
        }


def make_handler(state: AppState):
    class LyreBirdHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Concise server logging
            print(f"[HTTP] {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}")

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_error_json(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
            self._send_json({"error": message}, status=status)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            if length > 35 * 1024 * 1024:
                raise ValueError("Payload too large (max 35 MB).")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _serve_static(self, rel_path: str) -> None:
            if rel_path in ("", "/"):
                rel_path = "index.html"
            rel_path = rel_path.lstrip("/")
            # Prevent directory traversal
            target = (WEB_DIR / rel_path).resolve()
            if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
                self._send_error_json("Not found", HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/status":
                self._send_json(state.status_dict())
                return
            if path == "/api/demos":
                demos = [
                    {
                        "id": "deep",
                        "label": "Deep Bass Voice",
                        "desc": "~108 Hz · Warm, long vocal tract",
                        "f0": 108.0,
                        "std": 2.4,
                        "vtl": 1.12,
                        "breath": 0.16,
                        "tilt": -11.2,
                        "rate": 3.5,
                        "file": "ref_deep_voice.wav",
                    },
                    {
                        "id": "bright",
                        "label": "Bright Mezzo Voice",
                        "desc": "~238 Hz · Crisp, expressive",
                        "f0": 238.0,
                        "std": 3.6,
                        "vtl": 0.86,
                        "breath": 0.30,
                        "tilt": -6.8,
                        "rate": 4.2,
                        "file": "ref_bright_voice.wav",
                    },
                ]
                self._send_json({"demos": demos})
                return
            if path.startswith("/api/demo/"):
                demo_id = path.split("/api/demo/", 1)[1].strip()
                self._serve_demo(demo_id)
                return
            self._serve_static(path)

        def _serve_demo(self, demo_id: str) -> None:
            specs = {
                "deep": ("ref_deep_voice.wav", 108.0, 2.4, 1.12, 0.16, -11.2, 3.5),
                "bright": ("ref_bright_voice.wav", 238.0, 3.6, 0.86, 0.30, -6.8, 4.2),
            }
            if demo_id not in specs:
                self._send_error_json("Unknown demo voice.", HTTPStatus.NOT_FOUND)
                return
            fname, f0, std, vtl, breath, tilt, rate = specs[demo_id]
            fp = DEMO_DIR / fname
            if fp.exists():
                samples, sr = read_wav(fp)
                wav_bytes = _samples_to_wav_bytes(samples, sr, normalize_peak=0.90)
            else:
                ref_text = "Hello, this is my original voice note for testing pitch and vocals."
                samples = generate_synthetic_voice_note(
                    ref_text, f0_median=f0, f0_std_st=std, vocal_tract_scale=vtl,
                    breathiness=breath, spectral_tilt_db_oct=tilt, speaking_rate_sps=rate,
                )
                sr = TARGET_SAMPLE_RATE
                wav_bytes = _samples_to_wav_bytes(samples, sr)
            with state.lock:
                profile = analyze_audio(samples, sample_rate=sr, source_name=fname)
                profile = state.model.classify_profile(profile)
            self._send_json({
                "name": fname,
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "waveform": _downsample_waveform(samples, 160),
                "profile": profile.to_dict(),
            })

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                if path == "/api/analyze":
                    data = self._read_json()
                    b64 = data.get("wav_base64", "")
                    name = str(data.get("filename", "voice_note.wav"))[:80]
                    if not b64:
                        self._send_error_json("Missing wav_base64 audio data.")
                        return
                    wav_bytes = _decode_b64_wav(b64)
                    samples, sr = _wav_bytes_to_samples(wav_bytes)
                    t0 = time.perf_counter()
                    profile = analyze_audio(samples, sample_rate=sr, source_name=name)
                    with state.lock:
                        profile = state.model.classify_profile(profile)
                    self._send_json({
                        "profile": profile.to_dict(),
                        "waveform": _downsample_waveform(samples, 160),
                        "elapsed_sec": round(time.perf_counter() - t0, 3),
                    })
                    return

                if path == "/api/synthesize":
                    data = self._read_json()
                    text = str(data.get("text", "")).strip()
                    if not text:
                        self._send_error_json("Please enter text to synthesize.")
                        return
                    if len(text) > 500:
                        self._send_error_json("Text too long for pure-Python synthesis (max 500 chars).")
                        return

                    adapt_steps = max(0, min(50, int(data.get("adapt_steps", 24))))
                    no_adapt = bool(data.get("no_adapt", False))

                    t0 = time.perf_counter()
                    profile: VoiceProfile
                    if data.get("profile"):
                        profile = VoiceProfile(**data["profile"])
                    elif data.get("wav_base64"):
                        wav_bytes = _decode_b64_wav(data["wav_base64"])
                        samples, sr = _wav_bytes_to_samples(wav_bytes)
                        profile = analyze_audio(
                            samples, sample_rate=sr, source_name=str(data.get("filename", "voice_note.wav"))[:80]
                        )
                    else:
                        self._send_error_json("Analyze or upload a voice note first (or load a sample voice).")
                        return

                    with state.lock:
                        profile = state.model.classify_profile(profile)
                        adapted = None
                        if not no_adapt and adapt_steps > 0:
                            adapted = state.model.adapt_acoustic_net_to_speaker(profile, steps=adapt_steps)
                        tokens = text_to_phonemes(text)
                        if not tokens:
                            self._send_error_json("Input text produced no speakable phonemes.")
                            return
                        ac_seq = state.model.predict_sequence(tokens, profile, adapted_net=adapted)

                    audio = synthesize_sequence(ac_seq, profile, sample_rate=TARGET_SAMPLE_RATE)
                    wav_bytes = _samples_to_wav_bytes(audio, TARGET_SAMPLE_RATE)
                    dur = len(audio) / float(TARGET_SAMPLE_RATE)

                    # Self-check output pitch to show user real verification
                    out_pitch = profile.f0_median
                    try:
                        out_prof = analyze_audio(audio, TARGET_SAMPLE_RATE, "generated.wav")
                        out_pitch = out_prof.f0_median
                        out_contour = out_prof.pitch_contour_hz
                    except ValueError:
                        out_contour = []

                    self._send_json({
                        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                        "waveform": _downsample_waveform(audio, 180),
                        "duration_sec": round(dur, 2),
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                        "phonemes": format_phonemes(tokens),
                        "output_pitch_hz": round(out_pitch, 1),
                        "output_contour_hz": out_contour,
                        "profile": profile.to_dict(),
                        "adapted_steps": 0 if no_adapt else adapt_steps,
                    })
                    return

                if path == "/api/train":
                    data = self._read_json()
                    epochs = int(data.get("epochs", 28))
                    lr = float(data.get("lr", 0.012))
                    seed = int(data.get("seed", 2026))
                    res = state.retrain(epochs=epochs, lr=lr, seed=seed)
                    self._send_json(res)
                    return

                self._send_error_json("Unknown API endpoint.", HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_error_json(f"Server error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    return LyreBirdHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="LyreBird Pure-Python Web Studio Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    state = AppState(MODEL_PATH)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f"http://{args.host}:{args.port}"
    print(f"╔══ LyreBird Studio Web Server ══╗")
    print(f"  URL    : {url}")
    print(f"  Model  : {MODEL_PATH} (pure Python stdlib)")
    print(f"  Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LyreBird Web] Shutting down...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
