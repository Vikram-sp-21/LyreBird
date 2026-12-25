# LyreBird

A **100% from-scratch** voice pitch/vocal analyzer and neural text-to-speech voice generator written in pure **Python 3** standard library.

- **Zero APIs**
- **Zero external libraries** (no NumPy, SciPy, PyTorch, TensorFlow, librosa, ffmpeg, etc.)
- Uses only Python built-ins (`math`, `wave`, `struct`, `json`, `random`, `re`, `argparse`, `pathlib`, `dataclasses`).

## What It Does

1. **Extracts Pitch & Vocals from a Voice Note** (`lyrebird/dsp.py` + `lyrebird/analyzer.py`)
   - Pure-Python **radix-2 Cooley-Tukey FFT & IFFT**
   - **YIN pitch detection** (`F0` median, range, expressiveness in semitones, pitch contour)
   - **LPC (Linear Predictive Coding)** via autocorrelation + **Levinson-Durbin recursion**
   - **Formants (F1–F4)**, bandwidths, and estimated **vocal tract length scale**
   - **Harmonic-to-Noise Ratio (HNR)**, breathiness, brightness, spectral centroid, spectral tilt, jitter, shimmer, speaking rate, and MFCC timbre
   - **Pitch-synchronous glottal residual pulse** extraction for source-filter cloning

2. **From-Scratch Neural AI Models** (`lyrebird/neural.py`)
   - Custom differentiable `DenseLayer` & `MLP` with exact analytical backpropagation and bias-corrected **Adam optimizer**
   - **`AcousticNeuralModel`** (37 → 36 → 24 → 12): predicts formant targets, bandwidths, voicing, prosody pitch deltas, energy, noise/aspiration, duration, and spectral tilt from phoneme context + speaker embedding
   - **Online Speaker Adaptation**: fine-tunes a cloned copy of the neural acoustic network directly on the user's extracted voice note frames before synthesis
   - **`VoiceClassifierMLP`**: classifies vocal register (`Bass`–`Soprano`) and vocal character (`Warm & Deep`, `Rich & Resonant`, `Balanced & Clear`, `Bright & Crisp`, `Soft & Breathy`)

3. **From-Scratch English Text-to-Phoneme Frontend** (`lyrebird/g2p.py`)
   - Number/year/symbol/abbreviation expansion
   - Built-in core English pronunciation lexicon + rule-based letter-to-phoneme fallback (digraphs, magic-e, suffixes, r-colored vowels, stress & phrase prosody)

4. **From-Scratch Formant + Source-Filter Vocoder** (`lyrebird/vocoder.py`)
   - Blends the voice note's extracted glottal pulse with an LF-inspired glottal flow wave
   - Natural micro-jitter, shimmer, vibrato, and breathiness noise matched to the voice note
   - 4 parallel biquad vocal-tract formant resonators + nasal murmur + fricative/plosive noise shaping + spectral tilt matching filter

## Quick Start

### Web App Interface (LyreBird Studio)
```powershell
python lyrebird_web.py
```
Opens **`http://127.0.0.1:8080`** automatically (still 100% pure Python stdlib + vanilla HTML/CSS/JS — zero external libraries or CDNs). Features:
- Drag-and-drop audio upload (`.wav`, plus in-browser Web Audio decoding for `.mp3`/`.m4a`/`.ogg`/`.webm` → 16 kHz PCM WAV)
- Live microphone voice note recording right in the browser with level meter
- One-click **Deep Bass** and **Bright Mezzo** demo voices
- Interactive **YIN Pitch Contour** hover plot & **Glottal Residual Pulse** visualizer
- Online neural speaker adaptation controls, real-time output waveform player, pitch-match verification readout, phoneme inspector, and `.wav`/`.json` downloads
- **Model Lab** modal to retrain the neural network from scratch and inspect the live MSE loss curve

### Command-Line Interface (CLI)
```powershell
# 1. Run self-tests (FFT, YIN pitch, backprop gradient check, G2P, end-to-end pitch preservation)
python lyrebird_cli.py selftest

# 2. Train the neural AI model from scratch (saves to models/lyrebird_model.json)
python lyrebird_cli.py train

# 3. Run the end-to-end demo (generates deep & bright reference voice notes, analyzes & clones both)
python lyrebird_cli.py demo

# 4. Analyze your own PCM .wav voice note
python lyrebird_cli.py analyze path\to\voice_note.wav --save-profile my_voice.json

# 5. Generate brand new speech from text matching your voice note
python lyrebird_cli.py synthesize --voice path\to\voice_note.wav --text "Hello, this is my generated voice!" --out generated.wav
```

## Notes
- Because zero external libraries/tools are used, input voice notes must be uncompressed **PCM `.wav`** files (8/16/24/32-bit, mono or stereo, any sample rate).
- This is an educational/from-scratch neural **formant + source-filter** synthesizer — it genuinely extracts pitch, formants, breathiness, tilt, and glottal shape and adapts a pure-Python neural network from zero, though it naturally sounds robotic compared to massive billion-parameter GPU neural vocoders trained on thousands of hours of audio.
