"""LyreBird CLI: Pure-Python from-scratch Voice Pitch/Vocal Analyzer & Neural TTS.

Commands:
  train       Train the neural acoustic & voice classifier models from scratch.
  analyze     Identify pitch, formants, register, and vocal qualities of a WAV voice note.
  synthesize  Analyze a voice note (or profile), adapt the AI model, and speak new text.
  demo        Generate contrasting reference voice notes, analyze both, and clone both.
  selftest    Run numerical, DSP, neural backprop gradient check, and roundtrip tests.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

from lyrebird.accel import get_backend_info
from lyrebird.analyzer import VoiceProfile, analyze_wav, format_profile_report
from lyrebird.audio import TARGET_SAMPLE_RATE, read_wav, write_wav
from lyrebird.dsp import compute_lpc, estimate_formants_from_lpc, fft, yin_pitch
from lyrebird.g2p import format_phonemes, text_to_phonemes
from lyrebird.neural import LyreBirdModel, MLP
from lyrebird.vocoder import generate_synthetic_voice_note, synthesize_sequence

DEFAULT_MODEL_PATH = Path("models/lyrebird_model.json")


def _load_or_train_model(model_path: Path, auto_train: bool = True) -> LyreBirdModel:
    if model_path.exists():
        return LyreBirdModel.load(model_path)
    if not auto_train:
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python lyrebird_cli.py train` first."
        )
    print(f"[LyreBird] No saved model at {model_path}; training from scratch first...")
    model = LyreBirdModel()
    model.train_from_scratch(verbose=True)
    model.save(model_path)
    print(f"[LyreBird] Saved trained model to {model_path}\n")
    return model


def cmd_train(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    model = LyreBirdModel(seed=args.seed)
    metrics = model.train_from_scratch(epochs=args.epochs, lr=args.lr, verbose=True, seed=args.seed)
    out = model.save(Path(args.model))
    dt = time.perf_counter() - t0
    print(
        f"\n[LyreBird] Training complete in {dt:.2f}s  |  "
        f"MSE={metrics['acoustic_mse']:.5f}  |  "
        f"RegisterAcc={metrics['register_acc']*100:.1f}%  |  "
        f"CharacterAcc={metrics['character_acc']*100:.1f}%"
    )
    print(f"[LyreBird] Model saved to: {out}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    model = _load_or_train_model(Path(args.model), auto_train=True)
    profile = analyze_wav(args.voice)
    profile = model.classify_profile(profile)
    print(format_profile_report(profile))
    if args.save_profile:
        saved = profile.save(args.save_profile)
        print(f"\n[LyreBird] Voice profile saved to: {saved}")
    return 0


def cmd_synthesize(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    model = _load_or_train_model(Path(args.model), auto_train=True)

    if args.profile:
        profile = VoiceProfile.load(args.profile)
    elif args.voice:
        profile = analyze_wav(args.voice)
        if args.save_profile:
            profile.save(args.save_profile)
    else:
        raise ValueError("Provide either --voice <voice_note.wav> or --profile <profile.json>.")

    profile = model.classify_profile(profile)
    print(format_profile_report(profile))
    print("")

    # Optional online fine-tuning of neural acoustic model to match the voice note
    adapted = None
    if not args.no_adapt:
        print(f"[LyreBird] Adapting neural acoustic weights to '{profile.source_file}' ({args.adapt_steps} Adam steps)...")
        adapted = model.adapt_acoustic_net_to_speaker(profile, steps=args.adapt_steps)

    tokens = text_to_phonemes(args.text)
    if not tokens:
        raise ValueError("Input text produced no speakable phonemes.")
    print(f"[LyreBird] Text      : {args.text}")
    print(f"[LyreBird] Phonemes  : {format_phonemes(tokens)}")

    acoustic_seq = model.predict_sequence(tokens, profile, adapted_net=adapted)
    audio = synthesize_sequence(acoustic_seq, profile, sample_rate=TARGET_SAMPLE_RATE)
    out_path = write_wav(args.out, audio, sample_rate=TARGET_SAMPLE_RATE)
    dur = len(audio) / float(TARGET_SAMPLE_RATE)
    dt = time.perf_counter() - t0
    print(f"[LyreBird] Generated : {out_path} ({dur:.2f}s audio, synthesized in {dt:.2f}s)")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model)

    print("=== LyreBird From-Scratch Voice Cloning Demo ===")
    print("Zero external libraries. Zero APIs. Pure Python stdlib.\n")

    model = _load_or_train_model(model_path, auto_train=True)

    # Create two contrasting reference voice notes (deep warm vs bright high)
    ref_text = "Hello, this is my original voice note for testing pitch and vocals."
    new_text = args.text

    specs = [
        {
            "name": "deep_voice",
            "ref_wav": out_dir / "ref_deep_voice.wav",
            "gen_wav": out_dir / "cloned_deep_voice.wav",
            "profile_json": out_dir / "profile_deep_voice.json",
            "f0": 108.0, "std": 2.4, "vtl": 1.12, "breath": 0.16, "tilt": -11.2, "rate": 3.5,
        },
        {
            "name": "bright_voice",
            "ref_wav": out_dir / "ref_bright_voice.wav",
            "gen_wav": out_dir / "cloned_bright_voice.wav",
            "profile_json": out_dir / "profile_bright_voice.json",
            "f0": 238.0, "std": 3.6, "vtl": 0.86, "breath": 0.30, "tilt": -6.8, "rate": 4.2,
        },
    ]

    tokens = text_to_phonemes(new_text)
    print(f"Target new text: \"{new_text}\"")
    print(f"Phonemes       : {format_phonemes(tokens)}\n")

    for sp in specs:
        ref_audio = generate_synthetic_voice_note(
            ref_text,
            f0_median=sp["f0"],
            f0_std_st=sp["std"],
            vocal_tract_scale=sp["vtl"],
            breathiness=sp["breath"],
            spectral_tilt_db_oct=sp["tilt"],
            speaking_rate_sps=sp["rate"],
        )
        write_wav(sp["ref_wav"], ref_audio, TARGET_SAMPLE_RATE)

        # Analyze the generated reference note from scratch (blind!)
        profile = analyze_wav(sp["ref_wav"])
        profile = model.classify_profile(profile)
        profile.save(sp["profile_json"])
        print(format_profile_report(profile))

        # Adapt the neural model and generate new speech from text
        adapted = model.adapt_acoustic_net_to_speaker(profile, steps=22)
        ac_seq = model.predict_sequence(tokens, profile, adapted_net=adapted)
        gen_audio = synthesize_sequence(ac_seq, profile, TARGET_SAMPLE_RATE)
        write_wav(sp["gen_wav"], gen_audio, TARGET_SAMPLE_RATE)

        # Verify pitch of the newly generated speech!
        gen_check = analyze_wav(sp["gen_wav"])
        print(
            f"\n  [Check] True Ref F0: {sp['f0']:.1f} Hz  ->  "
            f"Analyzed: {profile.f0_median:.1f} Hz  ->  "
            f"Generated New Speech: {gen_check.f0_median:.1f} Hz"
        )
        print(f"  [Saved] {sp['ref_wav']}  |  {sp['gen_wav']}\n")

    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    print("=== LyreBird Self-Test Suite ===")
    failures = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal failures
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {name}" + (f" ({detail})" if detail else ""))
        if not cond:
            failures += 1

    # 1. FFT / IFFT roundtrip
    sig = [math.sin(2 * math.pi * 7 * i / 64.0) + 0.4 * math.cos(2 * math.pi * 13 * i / 64.0) for i in range(64)]
    re, im = fft(sig)
    rec, _ = fft(re, im, inverse=True)
    max_err = max(abs(sig[i] - rec[i]) for i in range(64))
    check("FFT/IFFT roundtrip accuracy", max_err < 1e-10, f"max_err={max_err:.2e}")

    # 2. YIN Pitch accuracy on pure tones across male/female vocal range
    for target_hz in (98.0, 147.0, 220.0, 311.0):
        sr = 16000
        tone = [0.6 * math.sin(2 * math.pi * target_hz * i / sr) + 0.25 * math.sin(4 * math.pi * target_hz * i / sr) for i in range(800)]
        est_hz, conf, _ = yin_pitch(tone, sr)
        err = abs(est_hz - target_hz)
        check(f"YIN pitch detector @ {target_hz:.0f} Hz", err < 2.0 and conf > 0.85, f"est={est_hz:.2f} Hz, conf={conf:.2f}")

    # 3. Neural backprop finite-difference gradient check
    net = MLP([5, 6, 3], ["tanh", "tanh"], seed=7)
    x = [0.2, -0.5, 0.7, -0.1, 0.4]
    y = [0.3, -0.6, 0.5]

    def loss_fn() -> float:
        p = net.forward(x)
        return sum((p[i] - y[i]) ** 2 for i in range(3)) / 3.0

    net.zero_grad()
    p = net.forward(x)
    net.backward([2.0 * (p[i] - y[i]) / 3.0 for i in range(3)])
    analytic = net.layers[0].gw[2][1]
    eps = 1e-5
    net.layers[0].w[2][1] += eps
    lp = loss_fn()
    net.layers[0].w[2][1] -= 2 * eps
    lm = loss_fn()
    net.layers[0].w[2][1] += eps
    numeric = (lp - lm) / (2 * eps)
    grad_err = abs(analytic - numeric)
    check("Neural backprop gradient check", grad_err < 1e-6, f"diff={grad_err:.2e}")

    # 4. G2P text normalization & phoneme conversion
    toks = text_to_phonemes("Hello world! In 2026, LyreBird uses 0 external APIs.")
    pstr = format_phonemes(toks)
    check("G2P text-to-phonemes & number expansion", len(toks) > 25 and "L AY1 ER0 B ER2 D" in pstr, f"{len(toks)} tokens")

    # 5. WAV write/read roundtrip
    tmp_wav = Path("demo_output/_selftest.wav")
    write_wav(tmp_wav, sig * 4, TARGET_SAMPLE_RATE, normalize_peak=None)
    loaded, sr_l = read_wav(tmp_wav)
    check("WAV PCM write/read roundtrip", sr_l == TARGET_SAMPLE_RATE and len(loaded) == len(sig) * 4)

    # 6. Full end-to-end analyze -> adapt -> synthesize pitch preservation check
    ref_low = generate_synthetic_voice_note("Hello, testing my deep voice.", f0_median=110.0, vocal_tract_scale=1.12, seed=1)
    ref_hi = generate_synthetic_voice_note("Hello, testing my bright voice.", f0_median=245.0, vocal_tract_scale=0.85, seed=2)
    write_wav(Path("demo_output/_st_low.wav"), ref_low, TARGET_SAMPLE_RATE)
    write_wav(Path("demo_output/_st_hi.wav"), ref_hi, TARGET_SAMPLE_RATE)

    model = LyreBirdModel()
    model.train_from_scratch(epochs=14, verbose=False)

    prof_low = model.classify_profile(analyze_wav("demo_output/_st_low.wav"))
    prof_hi = model.classify_profile(analyze_wav("demo_output/_st_hi.wav"))
    check("Analyzer distinguishes low vs high F0", abs(prof_low.f0_median - 110.0) < 12.0 and abs(prof_hi.f0_median - 245.0) < 18.0,
          f"low={prof_low.f0_median:.1f} Hz, hi={prof_hi.f0_median:.1f} Hz")
    check("Analyzer distinguishes vocal tract scale", prof_low.vocal_tract_scale > prof_hi.vocal_tract_scale,
          f"low_vtl={prof_low.vocal_tract_scale:.2f}, hi_vtl={prof_hi.vocal_tract_scale:.2f}")

    new_toks = text_to_phonemes("This new voice is generated from scratch.")
    gen_low = synthesize_sequence(model.predict_sequence(new_toks, prof_low, model.adapt_acoustic_net_to_speaker(prof_low, steps=10)), prof_low)
    gen_hi = synthesize_sequence(model.predict_sequence(new_toks, prof_hi, model.adapt_acoustic_net_to_speaker(prof_hi, steps=10)), prof_hi)
    chk_low = analyze_wav(write_wav("demo_output/_st_gen_low.wav", gen_low, TARGET_SAMPLE_RATE))
    chk_hi = analyze_wav(write_wav("demo_output/_st_gen_hi.wav", gen_hi, TARGET_SAMPLE_RATE))
    check("End-to-end voice pitch preservation", abs(chk_low.f0_median - 110.0) < 20.0 and abs(chk_hi.f0_median - 245.0) < 35.0,
          f"gen_low={chk_low.f0_median:.1f} Hz, gen_hi={chk_hi.f0_median:.1f} Hz")

    # Clean up temporary selftest wavs
    for p in ("_selftest.wav", "_st_low.wav", "_st_hi.wav", "_st_gen_low.wav", "_st_gen_hi.wav"):
        fp = Path("demo_output") / p
        if fp.exists():
            fp.unlink()

    print(f"\nSelf-test result: {'ALL PASSED' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


def cmd_bench(args: argparse.Namespace) -> int:
    import os
    from lyrebird.analyzer import analyze_audio

    info = get_backend_info()
    print("=== LyreBird Multi-Language Benchmark ===")
    print(f"Active backend : {info['active']}")
    print(f"Engines found  : {', '.join(info['engines'])}\n")

    text = "Hello world! This benchmark measures multi-language voice analysis and vocoding speed."
    ref = generate_synthetic_voice_note(text, f0_median=122.0, vocal_tract_scale=1.08)
    model = _load_or_train_model(Path(args.model), auto_train=True)
    toks = text_to_phonemes("Testing faster speech synthesis across Java and Python.")

    # Warm-up active backend
    prof_j = model.classify_profile(analyze_audio(ref, TARGET_SAMPLE_RATE, "bench.wav"))
    ac_seq = model.predict_sequence(toks, prof_j)

    t0 = time.perf_counter()
    prof_fast = analyze_audio(ref, TARGET_SAMPLE_RATE, "bench.wav")
    t_an_fast = time.perf_counter() - t0

    t0 = time.perf_counter()
    wav_fast = synthesize_sequence(ac_seq, prof_j, TARGET_SAMPLE_RATE)
    t_voc_fast = time.perf_counter() - t0

    # Pure Python baseline
    os.environ["LYREBIRD_NO_ACCEL"] = "1"
    try:
        t0 = time.perf_counter()
        prof_py = analyze_audio(ref, TARGET_SAMPLE_RATE, "bench.wav")
        t_an_py = time.perf_counter() - t0

        t0 = time.perf_counter()
        wav_py = synthesize_sequence(ac_seq, prof_j, TARGET_SAMPLE_RATE)
        t_voc_py = time.perf_counter() - t0
    finally:
        os.environ.pop("LYREBIRD_NO_ACCEL", None)

    print(f"  Analysis  (Python)     : {t_an_py*1000:7.1f} ms  (F0={prof_py.f0_median:.2f} Hz, VTL={prof_py.vocal_tract_scale:.3f})")
    print(f"  Analysis  ({info['active']}): {t_an_fast*1000:7.1f} ms  (F0={prof_fast.f0_median:.2f} Hz, VTL={prof_fast.vocal_tract_scale:.3f})")
    print(f"  -> Analysis speedup    : {t_an_py / max(1e-6, t_an_fast):.1f}x faster!\n")

    print(f"  Vocoding  (Python)     : {t_voc_py*1000:7.1f} ms  ({len(wav_py)} samples)")
    print(f"  Vocoding  ({info['active']}): {t_voc_fast*1000:7.1f} ms  ({len(wav_fast)} samples)")
    print(f"  -> Vocoding speedup    : {t_voc_py / max(1e-6, t_voc_fast):.1f}x faster!")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lyrebird",
        description="Pure-Python from-scratch Voice Pitch/Vocal Analyzer & Neural TTS (no APIs, no external libraries).",
    )
    p.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to trained model JSON file.")
    sub = p.add_subparsers(dest="command", required=True)

    pt = sub.add_parser("train", help="Train the neural models from scratch.")
    pt.add_argument("--epochs", type=int, default=28)
    pt.add_argument("--lr", type=float, default=0.012)
    pt.add_argument("--seed", type=int, default=2026)
    pt.set_defaults(func=cmd_train)

    pa = sub.add_parser("analyze", help="Analyze pitch and vocal profile of a WAV voice note.")
    pa.add_argument("voice", help="Input PCM .wav voice note path.")
    pa.add_argument("--save-profile", default="", help="Optional path to save extracted JSON profile.")
    pa.set_defaults(func=cmd_analyze)

    ps = sub.add_parser("synthesize", help="Generate new voice audio from text matching a voice note.")
    ps.add_argument("--text", required=True, help="Text to synthesize.")
    ps.add_argument("--voice", default="", help="Reference PCM .wav voice note.")
    ps.add_argument("--profile", default="", help="Previously saved VoiceProfile JSON.")
    ps.add_argument("--save-profile", default="", help="Optional path to save extracted JSON profile.")
    ps.add_argument("--out", default="output.wav", help="Output .wav file path.")
    ps.add_argument("--adapt-steps", type=int, default=24, help="Online Adam adaptation steps.")
    ps.add_argument("--no-adapt", action="store_true", help="Skip online neural speaker adaptation.")
    ps.set_defaults(func=cmd_synthesize)

    pd = sub.add_parser("demo", help="Run end-to-end demo with deep & bright synthetic voice notes.")
    pd.add_argument("--out-dir", default="demo_output", help="Directory for demo WAVs and profiles.")
    pd.add_argument(
        "--text",
        default="Hello world! This new voice was generated from scratch by LyreBird, using zero external libraries.",
        help="New text to speak in both cloned voices.",
    )
    pd.set_defaults(func=cmd_demo)

    pst = sub.add_parser("selftest", help="Run automated verification suite.")
    pst.set_defaults(func=cmd_selftest)

    pb = sub.add_parser("bench", help="Benchmark multi-language acceleration vs pure Python.")
    pb.set_defaults(func=cmd_bench)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
