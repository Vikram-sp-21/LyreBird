/* LyreBird Studio — Pure Vanilla JS Frontend (zero external libraries) */

const state = {
  profile: null,
  refWavB64: null,
  refFilename: "voice_note.wav",
  outWavB64: null,
  outBlobUrl: null,
  refBlobUrl: null,
  lastContour: [],
  recording: false,
  recCtx: null,
  recStream: null,
  recProcessor: null,
  recChunks: [],
  recSampleRate: 16000,
  recTimerId: null,
  recStartedAt: 0,
  outWaveform: [],
  rafId: null,
};

const $ = (id) => document.getElementById(id);

function hzToNote(hz) {
  if (!hz || hz <= 0) return "—";
  const names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const midi = Math.round(69 + 12 * Math.log2(hz / 440));
  return `${names[((midi % 12) + 12) % 12]}${Math.floor(midi / 12) - 1}`;
}

function showError(elId, msg) {
  const el = $(elId);
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.textContent = msg;
    el.classList.remove("hidden");
  }
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64ToBlob(b64, mime = "audio/wav") {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

/* ---------- Pure-JS 16 kHz Mono PCM WAV Encoder ---------- */
function encodeWav16kMono(floatSamples, srcRate) {
  const targetRate = 16000;
  let data = floatSamples;
  if (srcRate !== targetRate && floatSamples.length > 0) {
    const ratio = srcRate / targetRate;
    const newLen = Math.max(1, Math.round(floatSamples.length / ratio));
    const resampled = new Float32Array(newLen);
    for (let i = 0; i < newLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = floatSamples[Math.min(floatSamples.length - 1, idx)];
      const b = floatSamples[Math.min(floatSamples.length - 1, idx + 1)];
      resampled[i] = a + (b - a) * frac;
    }
    data = resampled;
  }

  const buffer = new ArrayBuffer(44 + data.length * 2);
  const view = new DataView(buffer);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + data.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true);  // linear PCM
  view.setUint16(22, 1, true);  // mono
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, data.length * 2, true);

  let off = 44;
  for (let i = 0; i < data.length; i++) {
    const s = Math.max(-1, Math.min(1, data[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    off += 2;
  }
  return buffer;
}

/* ---------- Decode Any Browser-Supported Audio File to PCM WAV ---------- */
async function fileToWavBase64(file) {
  const buf = await file.arrayBuffer();
  if (file.name.toLowerCase().endsWith(".wav") || file.type === "audio/wav" || file.type === "audio/x-wav") {
    return arrayBufferToBase64(buf);
  }
  // Decode MP3/M4A/OGG/WebM client-side using Web Audio API (no server ffmpeg needed!)
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(buf.slice(0));
    const nCh = decoded.numberOfChannels;
    const len = decoded.length;
    const mono = new Float32Array(len);
    for (let c = 0; c < nCh; c++) {
      const chData = decoded.getChannelData(c);
      for (let i = 0; i < len; i++) mono[i] += chData[i] / nCh;
    }
    const wavBuf = encodeWav16kMono(mono, decoded.sampleRate);
    return arrayBufferToBase64(wavBuf);
  } finally {
    await ctx.close();
  }
}

/* ---------- API Calls ---------- */
async function loadStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const mse = data.acoustic_mse != null ? data.acoustic_mse.toFixed(4) : "—";
    const reg = data.register_acc != null ? `${(data.register_acc * 100).toFixed(1)}%` : "—";
    $("engineBadgeText").textContent = `Engine: ${data.backend?.active || "Python"}`;
    $("modelBadgeText").textContent = data.trained
      ? `Model Ready · MSE ${mse} · Reg ${reg}`
      : "Untrained";
    $("statMse").textContent = mse;
    $("statRegAcc").textContent = reg;
    $("statCharAcc").textContent = data.character_acc != null ? `${(data.character_acc * 100).toFixed(1)}%` : "—";
    drawLossCurve(data.history?.acoustic_mse || []);
  } catch (err) {
    $("modelBadgeText").textContent = "Server offline";
  }
}

async function analyzeBase64(wavB64, filename) {
  showError("analyzeError", "");
  $("profileEmpty").classList.add("hidden");
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ wav_base64: wavB64, filename }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Analysis failed.");

    state.refWavB64 = wavB64;
    state.refFilename = filename;
    state.profile = data.profile;
    setRefAudio(wavB64, filename, data.profile.duration_sec);
    renderProfile(data.profile, data.elapsed_sec);
    $("synthesizeBtn").disabled = false;
  } catch (err) {
    showError("analyzeError", err.message);
    if (!state.profile) $("profileEmpty").classList.remove("hidden");
  }
}

async function loadDemo(demoId) {
  showError("analyzeError", "");
  try {
    const res = await fetch(`/api/demo/${demoId}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Could not load demo.");
    state.refWavB64 = data.audio_base64;
    state.refFilename = data.name;
    state.profile = data.profile;
    setRefAudio(data.audio_base64, data.name, data.profile.duration_sec);
    renderProfile(data.profile, null);
    $("synthesizeBtn").disabled = false;
  } catch (err) {
    showError("analyzeError", err.message);
  }
}

function setRefAudio(wavB64, name, durationSec) {
  if (state.refBlobUrl) URL.revokeObjectURL(state.refBlobUrl);
  state.refBlobUrl = URL.createObjectURL(base64ToBlob(wavB64));
  $("refAudioPlayer").src = state.refBlobUrl;
  $("refFileName").textContent = name;
  $("refDuration").textContent = `${durationSec.toFixed(2)}s`;
  $("refAudioRow").classList.remove("hidden");
}

function renderProfile(p, elapsedSec) {
  $("profileEmpty").classList.add("hidden");
  $("profileResults").classList.remove("hidden");
  $("valF0").textContent = p.f0_median.toFixed(1);
  $("valNote").textContent = hzToNote(p.f0_median);
  $("valRange").textContent = `Range: ${p.f0_p10.toFixed(0)}–${p.f0_p90.toFixed(0)} Hz  ·  std ${p.f0_std_st.toFixed(2)} st`;
  $("valRegister").textContent = p.predicted_register || "—";
  $("valRegisterConf").textContent = p.predicted_register_conf ? `${(p.predicted_register_conf * 100).toFixed(1)}% confidence` : "";
  $("valCharacter").textContent = p.predicted_character || "—";
  $("valCharacterConf").textContent = p.predicted_character_conf ? `${(p.predicted_character_conf * 100).toFixed(1)}% confidence` : "";

  const [f1, f2, f3, f4] = p.formants_hz;
  $("valF12").textContent = `${Math.round(f1)} / ${Math.round(f2)} Hz`;
  $("valF34").textContent = `${Math.round(f3)} / ${Math.round(f4)} Hz`;
  $("valVtl").textContent = `${p.vocal_tract_scale.toFixed(3)}x`;
  $("valHnr").textContent = `${p.hnr_db.toFixed(1)} dB`;
  $("valBreath").textContent = p.breathiness.toFixed(2);
  $("valTilt").textContent = `${p.spectral_tilt_db_oct.toFixed(1)} dB/oct`;
  $("valJitShim").textContent = `${p.jitter_pct.toFixed(2)}% / ${p.shimmer_pct.toFixed(1)}%`;
  $("valRate").textContent = `${p.speaking_rate_sps.toFixed(2)} syl/s`;
  $("analyzeMeta").textContent = elapsedSec != null
    ? `Voiced ${(p.voiced_ratio * 100).toFixed(0)}% · Analyzed in ${elapsedSec.toFixed(2)}s`
    : `Voiced ${(p.voiced_ratio * 100).toFixed(0)}% · Demo voice loaded`;

  state.lastContour = p.pitch_contour_hz || [];
  drawPitchContour(state.lastContour);
  drawGlottalPulse(p.glottal_pulse || []);
}

async function synthesize() {
  if (!state.profile) return;
  showError("synthError", "");
  const text = $("textInput").value.trim();
  if (!text) {
    showError("synthError", "Please enter some text to synthesize.");
    return;
  }

  const adapt = $("adaptToggle").checked;
  const steps = parseInt($("adaptSteps").value, 10) || 24;
  $("synthesizeBtn").disabled = true;
  $("synthSpinner").classList.remove("hidden");
  $("synthBtnLabel").textContent = adapt ? "Adapting Neural Net & Synthesizing..." : "Synthesizing...";

  try {
    const res = await fetch("/api/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        profile: state.profile,
        adapt_steps: steps,
        no_adapt: !adapt,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Synthesis failed.");

    state.outWavB64 = data.audio_base64;
    state.outWaveform = data.waveform || [];
    if (state.outBlobUrl) URL.revokeObjectURL(state.outBlobUrl);
    state.outBlobUrl = URL.createObjectURL(base64ToBlob(data.audio_base64));
    const player = $("outAudioPlayer");
    player.src = state.outBlobUrl;

    $("outputEmpty").classList.add("hidden");
    $("outputCard").classList.remove("hidden");
    $("outputSummary").textContent = `${data.duration_sec.toFixed(2)}s generated in ${data.elapsed_sec.toFixed(2)}s` +
      (data.adapted_steps > 0 ? ` (${data.adapted_steps} Adam steps)` : "");

    const refF0 = data.profile.f0_median;
    const genF0 = data.output_pitch_hz;
    const delta = genF0 - refF0;
    $("matchRefF0").textContent = `${refF0.toFixed(1)} Hz (${hzToNote(refF0)})`;
    $("matchGenF0").textContent = `${genF0.toFixed(1)} Hz (${hzToNote(genF0)})`;
    $("matchDelta").textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} Hz`;
    $("phonemeText").textContent = data.phonemes;

    drawWaveform(state.outWaveform, 0);
    player.play().catch(() => {});
  } catch (err) {
    showError("synthError", err.message);
  } finally {
    $("synthesizeBtn").disabled = !state.profile;
    $("synthSpinner").classList.add("hidden");
    $("synthBtnLabel").textContent = "Generate New Voice";
  }
}

/* ---------- Canvas Visualizers ---------- */
function drawPitchContour(contour, hoverIdx = -1) {
  const canvas = $("pitchCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const voiced = contour.filter((v) => v > 0);
  if (voiced.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px sans-serif";
    ctx.fillText("No voiced pitch frames detected", 20, h / 2);
    return;
  }
  const minF = Math.min(...voiced) * 0.9;
  const maxF = Math.max(...voiced) * 1.08;
  const padL = 48, padR = 14, padT = 14, padB = 18;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  // Grid lines
  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px ui-monospace, monospace";
  for (let g = 0; g <= 2; g++) {
    const y = padT + (plotH * g) / 2;
    const val = maxF - ((maxF - minF) * g) / 2;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
    ctx.stroke();
    ctx.fillText(`${Math.round(val)}`, 8, y + 4);
  }

  // Contour line + dots
  const xFor = (i) => padL + (i / Math.max(1, contour.length - 1)) * plotW;
  const yFor = (f) => padT + (1 - (f - minF) / Math.max(1, maxF - minF)) * plotH;

  ctx.strokeStyle = "#2dd4bf";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  let open = false;
  contour.forEach((f, i) => {
    if (f > 0) {
      const x = xFor(i), y = yFor(f);
      if (!open) { ctx.moveTo(x, y); open = true; }
      else ctx.lineTo(x, y);
    } else {
      open = false;
    }
  });
  ctx.stroke();

  contour.forEach((f, i) => {
    if (f > 0) {
      ctx.fillStyle = i === hoverIdx ? "#fbbf24" : "#38bdf8";
      ctx.beginPath();
      ctx.arc(xFor(i), yFor(f), i === hoverIdx ? 4.5 : 2.1, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  if (hoverIdx >= 0 && contour[hoverIdx] > 0) {
    const x = xFor(hoverIdx);
    ctx.strokeStyle = "rgba(251,191,36,0.4)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, h - padB);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function drawGlottalPulse(pulse) {
  const canvas = $("glottalCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!pulse.length) return;

  ctx.strokeStyle = "rgba(148,163,184,0.18)";
  ctx.beginPath();
  ctx.moveTo(10, h / 2);
  ctx.lineTo(w - 10, h / 2);
  ctx.stroke();

  const grad = ctx.createLinearGradient(0, 0, w, 0);
  grad.addColorStop(0, "#38bdf8");
  grad.addColorStop(0.5, "#2dd4bf");
  grad.addColorStop(1, "#f59e0b");
  ctx.strokeStyle = grad;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  pulse.forEach((v, i) => {
    const x = 10 + (i / Math.max(1, pulse.length - 1)) * (w - 20);
    const y = h / 2 - v * (h * 0.4);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function drawWaveform(samples, progress = 0) {
  const canvas = $("outWaveCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!samples.length) return;

  const barW = w / samples.length;
  const mid = h / 2;
  samples.forEach((amp, i) => {
    const bh = Math.max(3, amp * (h * 0.86));
    const x = i * barW;
    ctx.fillStyle = i / samples.length <= progress ? "#2dd4bf" : "rgba(148,163,184,0.35)";
    ctx.fillRect(x + 0.5, mid - bh / 2, Math.max(1.5, barW - 1.5), bh);
  });
}

function drawLossCurve(losses) {
  const canvas = $("lossCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if (!losses || losses.length < 2) return;

  const maxL = Math.max(...losses);
  const minL = Math.min(...losses) * 0.9;
  const padL = 48, padR = 14, padT = 14, padB = 22;
  const pw = w - padL - padR, ph = h - padT - padB;

  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px ui-monospace, monospace";
  for (let g = 0; g <= 2; g++) {
    const y = padT + (ph * g) / 2;
    const val = maxL - ((maxL - minL) * g) / 2;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(val.toFixed(4), 4, y + 4);
  }

  ctx.strokeStyle = "#2dd4bf";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  losses.forEach((l, i) => {
    const x = padL + (i / (losses.length - 1)) * pw;
    const y = padT + (1 - (l - minL) / Math.max(1e-6, maxL - minL)) * ph;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#94a3b8";
  ctx.fillText("Epoch 1", padL, h - 5);
  ctx.fillText(`Epoch ${losses.length}`, w - 68, h - 5);
}

/* ---------- Live Microphone Recording (Pure Web Audio -> 16 kHz PCM WAV) ---------- */
async function toggleRecording() {
  if (state.recording) {
    stopRecording();
    return;
  }
  showError("analyzeError", "");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    const source = ctx.createMediaStreamSource(stream);
    const processor = ctx.createScriptProcessor(2048, 1, 1);
    const meterCanvas = $("micMeter");
    const mCtx = meterCanvas.getContext("2d");

    state.recStream = stream;
    state.recCtx = ctx;
    state.recProcessor = processor;
    state.recSampleRate = ctx.sampleRate;
    state.recChunks = [];
    state.recording = true;
    state.recStartedAt = Date.now();

    processor.onaudioprocess = (ev) => {
      if (!state.recording) return;
      const ch = ev.inputBuffer.getChannelData(0);
      state.recChunks.push(new Float32Array(ch));
      // Simple live RMS level bar
      let sum = 0;
      for (let i = 0; i < ch.length; i++) sum += ch[i] * ch[i];
      const rms = Math.min(1, Math.sqrt(sum / ch.length) * 5.0);
      mCtx.clearRect(0, 0, meterCanvas.width, meterCanvas.height);
      const grad = mCtx.createLinearGradient(0, 0, meterCanvas.width, 0);
      grad.addColorStop(0, "#2dd4bf");
      grad.addColorStop(0.7, "#38bdf8");
      grad.addColorStop(1, "#fb7185");
      mCtx.fillStyle = grad;
      mCtx.fillRect(0, 6, meterCanvas.width * rms, meterCanvas.height - 12);
    };

    source.connect(processor);
    processor.connect(ctx.destination);

    $("recordBtn").classList.add("recording");
    $("recordBtnLabel").textContent = "Stop & Analyze";
    state.recTimerId = setInterval(() => {
      const s = Math.floor((Date.now() - state.recStartedAt) / 1000);
      const mm = String(Math.floor(s / 60)).padStart(2, "0");
      const ss = String(s % 60).padStart(2, "0");
      $("recordTimer").textContent = `${mm}:${ss}`;
    }, 250);
  } catch (err) {
    showError("analyzeError", `Microphone unavailable: ${err.message}. You can upload a WAV/audio file or click a demo voice.`);
  }
}

async function stopRecording() {
  state.recording = false;
  clearInterval(state.recTimerId);
  $("recordBtn").classList.remove("recording");
  $("recordBtnLabel").textContent = "Record Voice Note";

  try {
    state.recProcessor?.disconnect();
    state.recStream?.getTracks().forEach((t) => t.stop());
    await state.recCtx?.close();
  } catch (_) {}

  const mCtx = $("micMeter").getContext("2d");
  mCtx.clearRect(0, 0, $("micMeter").width, $("micMeter").height);

  const totalLen = state.recChunks.reduce((acc, c) => acc + c.length, 0);
  if (totalLen < state.recSampleRate * 0.2) {
    showError("analyzeError", "Recording was too short. Please record at least 1 second of speech.");
    return;
  }
  const merged = new Float32Array(totalLen);
  let off = 0;
  for (const c of state.recChunks) {
    merged.set(c, off);
    off += c.length;
  }
  const wavBuf = encodeWav16kMono(merged, state.recSampleRate);
  await analyzeBase64(arrayBufferToBase64(wavBuf), "mic_voice_note.wav");
}

/* ---------- Event Wiring ---------- */
function bindEvents() {
  const dropZone = $("dropZone");
  const fileInput = $("fileInput");

  const handleFile = async (file) => {
    if (!file) return;
    showError("analyzeError", "");
    try {
      const b64 = await fileToWavBase64(file);
      await analyzeBase64(b64, file.name);
    } catch (err) {
      showError("analyzeError", `Could not decode audio: ${err.message}`);
    }
  };

  fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
  dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    handleFile(e.dataTransfer.files[0]);
  });

  $("recordBtn").addEventListener("click", toggleRecording);

  document.querySelectorAll("[data-demo]").forEach((btn) => {
    btn.addEventListener("click", () => loadDemo(btn.dataset.demo));
  });

  document.querySelectorAll("[data-text]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("textInput").value = btn.dataset.text;
      $("charCount").textContent = `${btn.dataset.text.length}/500`;
    });
  });

  $("textInput").addEventListener("input", () => {
    $("charCount").textContent = `${$("textInput").value.length}/500`;
  });

  $("adaptSteps").addEventListener("input", () => {
    $("adaptStepsVal").textContent = $("adaptSteps").value;
  });
  $("adaptToggle").addEventListener("change", () => {
    $("adaptSteps").disabled = !$("adaptToggle").checked;
  });

  $("synthesizeBtn").addEventListener("click", synthesize);

  $("downloadProfileBtn").addEventListener("click", () => {
    if (!state.profile) return;
    const blob = new Blob([JSON.stringify(state.profile, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `lyrebird_profile_${state.refFilename.replace(/\.[^.]+$/, "")}.json`;
    a.click();
  });

  $("downloadWavBtn").addEventListener("click", () => {
    if (!state.outWavB64) return;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(base64ToBlob(state.outWavB64));
    a.download = "lyrebird_generated_voice.wav";
    a.click();
  });

  // Hover inspection on pitch contour
  $("pitchCanvas").addEventListener("mousemove", (e) => {
    if (!state.lastContour.length) return;
    const rect = e.target.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * e.target.width;
    const padL = 48, padR = 14;
    const frac = Math.max(0, Math.min(1, (x - padL) / (e.target.width - padL - padR)));
    const idx = Math.round(frac * (state.lastContour.length - 1));
    const f = state.lastContour[idx];
    $("pitchHover").textContent = f > 0 ? `${f.toFixed(1)} Hz (${hzToNote(f)})` : "unvoiced / pause";
    drawPitchContour(state.lastContour, idx);
  });
  $("pitchCanvas").addEventListener("mouseleave", () => {
    $("pitchHover").textContent = "hover to inspect";
    drawPitchContour(state.lastContour, -1);
  });

  // Sync waveform playback progress bar
  const outAudio = $("outAudioPlayer");
  outAudio.addEventListener("timeupdate", () => {
    if (!state.outWaveform.length || !outAudio.duration) return;
    drawWaveform(state.outWaveform, outAudio.currentTime / outAudio.duration);
  });
  outAudio.addEventListener("ended", () => drawWaveform(state.outWaveform, 0));

  // Model Lab Modal
  const openModal = () => { $("trainModal").classList.remove("hidden"); loadStatus(); };
  const closeModal = () => $("trainModal").classList.add("hidden");
  $("openTrainBtn").addEventListener("click", openModal);
  $("closeTrainBtn").addEventListener("click", closeModal);
  $("modalBackdrop").addEventListener("click", closeModal);

  $("retrainBtn").addEventListener("click", async () => {
    const epochs = parseInt($("trainEpochs").value, 10) || 28;
    const lr = parseFloat($("trainLr").value) || 0.012;
    $("retrainBtn").disabled = true;
    $("trainSpinner").classList.remove("hidden");
    $("retrainLabel").textContent = "Training...";
    $("trainStatusMsg").textContent = `Training from zero (${epochs} epochs, lr=${lr})...`;
    try {
      const res = await fetch("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ epochs, lr }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Training failed.");
      drawLossCurve(data.history?.acoustic_mse || []);
      $("trainStatusMsg").textContent =
        `Done in ${data.elapsed_sec}s · MSE ${data.metrics.acoustic_mse.toFixed(5)} · ` +
        `Reg ${(data.metrics.register_acc * 100).toFixed(1)}% · Char ${(data.metrics.character_acc * 100).toFixed(1)}%`;
      await loadStatus();
    } catch (err) {
      $("trainStatusMsg").textContent = `Error: ${err.message}`;
    } finally {
      $("retrainBtn").disabled = false;
      $("trainSpinner").classList.add("hidden");
      $("retrainLabel").textContent = "Retrain from Zero";
    }
  });
}

bindEvents();
loadStatus();
