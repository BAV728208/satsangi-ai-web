const $ = (id) => document.getElementById(id);

const SAMPLE_AI_TEXT =
  "Furthermore, it is important to note that artificial intelligence plays a crucial role in modern digital workflows. Additionally, this comprehensive overview demonstrates how automated systems continue to evolve across multiple domains. In conclusion, thoughtful governance serves as a testament to responsible innovation.";

const SAMPLE_HUMAN_TEXT =
  "Honestly, I tried fixing my bike brakes before work on Tuesday and ended up with grease all over my favorite jacket! Have you ever started a 10-minute repair that somehow ate two hours? Next time I'm just walking to the shop down the street—no heroics before coffee.";

let selectedKind = "text";
let currentResult = null;
let scanHistory = loadHistory();

const drop = $("drop");
const fileInput = $("fileInput");
const resultEl = $("result");
const textBox = $("textBox");
const textInput = $("textInput");

function escapeHtml(s) {
  return String(s).replace(/[&<>'"]/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    "'": "&#39;",
    '"': "&quot;",
  }[c]));
}

function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem("satsangi_history_v2") || "[]");
  } catch {
    return [];
  }
}

function saveToHistory(data) {
  const slim = {
    id: Date.now(),
    timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    type: data.type,
    verdict: data.verdict,
    ai_likelihood: data.ai_likelihood,
    confidence: data.confidence,
    reasoning: data.reasoning,
    evidence: data.evidence,
    agent: data.agent,
    file_name: data.file_name || null,
    stylometry: data.stylometry || null,
    sentences: data.sentences || null,
    audio_features: data.audio_features || null,
    transcript: data.transcript || null,
    segments: data.segments || null,
    video: data.video || null,
    timeline: data.timeline || null,
    metadata: data.metadata || null,
    forensic_metrics: data.forensic_metrics || null,
  };
  scanHistory = [slim, ...scanHistory].slice(0, 12);
  try {
    localStorage.setItem("satsangi_history_v2", JSON.stringify(scanHistory));
  } catch {
    // Ignore storage quota errors
  }
  renderHistory();
}

function renderHistory() {
  $("historyCount").textContent = String(scanHistory.length);
  const list = $("historyList");
  if (!scanHistory.length) {
    list.innerHTML = `<p class="muted-small">No scans yet in this browser session.</p>`;
    return;
  }
  list.innerHTML = scanHistory
    .map(
      (item, idx) => `
      <button class="history-item" data-idx="${idx}" type="button">
        <div class="history-top">
          <span>${escapeHtml((item.type || "scan").toUpperCase())} • ${escapeHtml(item.timestamp)}</span>
          <strong>${Math.round(item.ai_likelihood)}%</strong>
        </div>
        <div><strong>${escapeHtml(item.verdict)}</strong></div>
        ${item.file_name ? `<div class="muted-small">${escapeHtml(item.file_name)}</div>` : ""}
      </button>`
    )
    .join("");
  list.querySelectorAll(".history-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const entry = scanHistory[Number(btn.dataset.idx)];
      if (entry) {
        renderResult(entry, false);
        $("historyDrawer").classList.remove("open");
      }
    });
  });
}

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("satsangi_theme", theme);
  $("themeToggle").textContent = theme === "light" ? "🌙 Dark" : "☀️ Light";
}

function setKind(kind) {
  selectedKind = kind;
  document.querySelectorAll(".mode").forEach((b) => {
    b.classList.toggle("active", b.dataset.kind === kind);
  });
  textBox.style.display = kind === "text" ? "block" : "none";
  drop.style.display = kind === "text" ? "none" : "block";
  if (kind !== "text") {
    const labels = {
      image: ["Choose an image", "JPG, PNG, WEBP, BMP, GIF, TIFF"],
      audio: ["Choose an audio recording", "WAV, MP3, M4A, FLAC, AAC, OGG"],
      video: ["Choose a video clip", "MP4, MOV, AVI, MKV, WEBM"],
    };
    $("dropTitle").textContent = labels[kind][0];
    $("dropSub").textContent = `${labels[kind][1]} • drag & drop or browse`;
    fileInput.accept = kind === "image" ? "image/*" : kind === "audio" ? "audio/*" : "video/*";
    fileInput.value = "";
  }
}

function updateTextStats() {
  const txt = textInput.value.trim();
  const words = txt ? txt.split(/\s+/).length : 0;
  $("textStats").textContent = `${words} words • ${textInput.value.length} characters`;
}

function showBusy(message) {
  resultEl.style.display = "block";
  resultEl.innerHTML = `
    <div style="text-align:center;padding:24px">
      <div class="spinner"></div>
      <h3 style="margin:6px 0">${escapeHtml(message)}</h3>
      <p class="muted-small">Running multimodal forensic agents. First run may download or initialize local models.</p>
    </div>`;
}

function showError(message) {
  resultEl.style.display = "block";
  resultEl.innerHTML = `
    <div style="padding:16px;border:1px solid rgba(255,94,122,.4);background:rgba(255,94,122,.09);border-radius:16px">
      <strong>⚠️ Something needs attention</strong>
      <p class="muted-small" style="margin:8px 0 0">${escapeHtml(message)}</p>
    </div>`;
}

async function analyzeText() {
  const text = textInput.value.trim();
  if (!text) {
    showError("Please paste or load some text first.");
    return;
  }
  showBusy("Analyzing text stylometry and LLM signals…");
  try {
    const res = await fetch("/api/analyze/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Text analysis failed.");
    renderResult(data, true);
  } catch (err) {
    showError(err.message);
  }
}

async function analyzeFile(file) {
  showBusy(`Inspecting ${file.name}…`);
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/analyze/file", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "File analysis failed.");
    renderResult(data, true);
  } catch (err) {
    showError(err.message);
  }
}

function buildTextVisuals(data) {
  const sty = data.stylometry || {};
  const sents = (data.sentences || [])
    .map((s) => {
      const cls = s.band === "high" ? "sent-high" : s.band === "low" ? "sent-low" : "sent-mid";
      return `<span class="sent-chip ${cls}" title="Sentence AI signal: ${s.ai_likelihood}% (${s.words} words)">${escapeHtml(s.text)}</span>`;
    })
    .join(" ");

  const tiles = [
    ["Word Count", sty.word_count ?? "-"],
    ["Burstiness", sty.burstiness ?? "-"],
    ["Vocab Richness (TTR)", sty.type_token_ratio ?? "-"],
    ["AI Phrase Density", sty.ai_phrase_density ?? "-"],
    ["Bigram Repetition", sty.repetition_ratio ?? "-"],
    ["Avg Sentence Words", sty.avg_sentence_words ?? "-"],
  ];
  if (sty.perplexity !== undefined) {
    tiles.push(["LM Perplexity", sty.perplexity]);
  }

  return `
    ${sents ? `
      <div class="subpanel">
        <div class="subpanel-head">
          <h4>Sentence-by-Sentence Style Map</h4>
          <span class="muted-small">Green: varied • Amber: mixed • Red: uniform/AI-like</span>
        </div>
        <div class="sentence-map">${sents}</div>
      </div>` : ""}
    <div class="subpanel">
      <div class="subpanel-head"><h4>Stylometry Metrics</h4></div>
      <div class="metrics-grid">
        ${tiles.map(([k, v]) => `<div class="metric-tile"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`).join("")}
      </div>
    </div>`;
}

function buildImageVisuals(data) {
  const tabs = [];
  if (data.preview) tabs.push({ id: "orig", label: "Original", src: data.preview });
  if (data.ela_heatmap) tabs.push({ id: "ela", label: "ELA Heatmap", src: data.ela_heatmap });
  if (data.fft_spectrum) tabs.push({ id: "fft", label: "2D FFT Spectrum", src: data.fft_spectrum });

  const fm = data.forensic_metrics || {};
  const meta = data.metadata || {};
  const tiles = [
    ["Dimensions", `${meta.width || "?"} × ${meta.height || "?"}`],
    ["ELA Mean Residual", fm.ela_signal ?? "-"],
    ["FFT High-Freq Ratio", fm.high_freq_ratio ?? "-"],
    ["Noise Kurtosis", fm.noise_kurtosis ?? "-"],
    ["RGB Channel Corr", fm.color_corr ?? "-"],
    ["EXIF Metadata", meta.has_exif ? "Present" : "Missing"],
  ];

  return `
    ${tabs.length ? `
      <div class="subpanel">
        <div class="subpanel-head">
          <h4>Visual Forensic Inspector</h4>
          <div class="tab-row">
            ${tabs.map((t, i) => `<button class="tab-btn ${i === 0 ? "active" : ""}" data-src="${t.src}" type="button">${escapeHtml(t.label)}</button>`).join("")}
          </div>
        </div>
        <div class="image-stage">
          <img id="inspectorImg" class="preview" src="${tabs[0].src}" alt="Visual forensic view">
        </div>
      </div>` : ""}
    <div class="subpanel">
      <div class="subpanel-head"><h4>Image Spectral &amp; Metadata Metrics</h4></div>
      <div class="metrics-grid">
        ${tiles.map(([k, v]) => `<div class="metric-tile"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`).join("")}
      </div>
    </div>`;
}

function buildAudioVisuals(data) {
  const af = data.audio_features || {};
  const tiles = [
    ["Duration", `${af.duration_sec ?? "-"}s`],
    ["Spectral Centroid", `${af.spectral_centroid_hz ?? "-"} Hz`],
    ["Spectral Flatness", af.spectral_flatness ?? "-"],
    ["High-Freq (>5.5kHz)", af.high_freq_rolloff_ratio ?? "-"],
    ["Pitch Jitter Proxy", af.pitch_jitter_proxy ?? "-"],
    ["Silence Ratio", af.silence_ratio ?? "-"],
  ];

  const segmentsHtml = (data.segments || [])
    .map(
      (s) => `
      <div class="segment-row" data-start="${s.start}">
        <span class="seg-time">${s.start}s</span>
        <span>${escapeHtml(s.text)}</span>
      </div>`
    )
    .join("");

  return `
    <div class="subpanel">
      <div class="subpanel-head"><h4>Waveform &amp; Acoustic Diagnostics</h4></div>
      ${data.waveform?.length ? `<canvas id="waveCanvas" class="waveform-canvas" width="900" height="110"></canvas>` : ""}
      ${data.audio_preview ? `<audio id="audioPlayer" controls src="${data.audio_preview}" style="width:100%;margin-bottom:12px"></audio>` : ""}
      <div class="metrics-grid">
        ${tiles.map(([k, v]) => `<div class="metric-tile"><span>${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`).join("")}
      </div>
    </div>
    ${data.transcript ? `
      <div class="subpanel">
        <div class="subpanel-head"><h4>Whisper Speech Transcript</h4><span class="muted-small">Click a segment to seek</span></div>
        ${segmentsHtml ? `<div class="segment-list">${segmentsHtml}</div>` : `<p class="muted-small">${escapeHtml(data.transcript)}</p>`}
      </div>` : ""}`;
}

function buildTimelineSvg(timeline) {
  if (!timeline?.length) return "";
  const w = 680;
  const h = 130;
  const pad = 16;
  const pts = timeline.map((pt, i) => {
    const x = pad + (i / Math.max(1, timeline.length - 1)) * (w - pad * 2);
    const y = h - pad - (Math.max(0, Math.min(100, pt.ai_likelihood)) / 100) * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const thresholdY = h - pad - 0.62 * (h - pad * 2);
  return `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:140px;background:var(--panel);border-radius:12px;border:1px solid var(--line)">
      <line x1="${pad}" y1="${thresholdY}" x2="${w - pad}" y2="${thresholdY}" stroke="rgba(255,94,122,0.45)" stroke-dasharray="5 4"/>
      <polyline fill="none" stroke="#40c7ff" stroke-width="3" points="${pts.join(" ")}"/>
      ${timeline
        .map((pt, i) => {
          const [cx, cy] = pts[i].split(",");
          const col = pt.ai_likelihood >= 62 ? "#ff5e7a" : pt.ai_likelihood <= 38 ? "#19c37d" : "#ffca3a";
          return `<circle cx="${cx}" cy="${cy}" r="4.5" fill="${col}"><title>${pt.timestamp}s: ${pt.ai_likelihood}%</title></circle>`;
        })
        .join("")}
    </svg>`;
}

function buildVideoVisuals(data) {
  const filmstrip = (data.filmstrip || [])
    .map(
      (f) => `
      <div class="frame-card">
        <img src="${f.thumb}" alt="Frame at ${f.timestamp}s">
        <div class="frame-meta">
          <span>${f.timestamp}s</span>
          <strong>${Math.round(f.ai_likelihood)}%</strong>
        </div>
      </div>`
    )
    .join("");

  return `
    ${data.timeline?.length ? `
      <div class="subpanel">
        <div class="subpanel-head">
          <h4>Frame-by-Frame AI Signal Timeline</h4>
          <span class="muted-small">Dashed line = 62% AI threshold</span>
        </div>
        ${buildTimelineSvg(data.timeline)}
        ${filmstrip ? `<div class="filmstrip">${filmstrip}</div>` : ""}
      </div>` : ""}
    ${data.audio_track ? `
      <div class="subpanel">
        <div class="subpanel-head"><h4>Embedded Audio Track</h4><span class="tag">${Math.round(data.audio_track.ai_likelihood)}% AI signal</span></div>
        <p class="muted-small"><strong>Verdict:</strong> ${escapeHtml(data.audio_track.verdict)}</p>
        ${data.audio_track.transcript ? `<p class="muted-small"><strong>Transcript:</strong> ${escapeHtml(data.audio_track.transcript)}</p>` : ""}
      </div>` : ""}`;
}

function drawWaveform(peaks) {
  const canvas = $("waveCanvas");
  if (!canvas || !peaks?.length) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const barW = w / peaks.length;
  peaks.forEach((amp, i) => {
    const barH = Math.max(4, amp * (h * 0.86));
    const x = i * barW;
    const y = (h - barH) / 2;
    ctx.fillStyle = "#40c7ff";
    ctx.fillRect(x + 1, y, Math.max(2, barW - 2), barH);
  });
}

function renderResult(data, recordHistory = false) {
  if (data.status === "Error") {
    showError(data.message || "Unknown analysis error.");
    return;
  }
  currentResult = data;
  if (recordHistory) saveToHistory(data);

  const score = Number(data.ai_likelihood ?? 50);
  const conf = Number(data.confidence ?? 0);
  const p = Math.max(0, Math.min(100, score));
  const icon = score >= 62 ? "🤖" : score <= 38 ? "✅" : "❓";
  const accent = score >= 62 ? "#ff5e7a" : score <= 38 ? "#19c37d" : "#ffca3a";

  const evidenceHtml = (data.evidence || [])
    .map((x) => {
      const parts = String(x).split(":");
      const head = parts[0] || "Signal";
      return `<div class="evidenceCard"><b>${escapeHtml(head)}</b><p>${escapeHtml(String(x))}</p></div>`;
    })
    .join("");

  let modalityVisuals = "";
  if (data.type === "text") modalityVisuals = buildTextVisuals(data);
  else if (data.type === "image") modalityVisuals = buildImageVisuals(data);
  else if (data.type === "audio") modalityVisuals = buildAudioVisuals(data);
  else if (data.type === "video") modalityVisuals = buildVideoVisuals(data);

  resultEl.style.display = "block";
  resultEl.innerHTML = `
    <div class="resultHead">
      <div class="gauge" style="background:conic-gradient(${accent} ${p}%, rgba(128,150,190,0.18) 0)">
        <b>${Math.round(p)}%</b>
        <span>AI signal</span>
      </div>
      <div>
        <h3 class="resultTitle">${icon} ${escapeHtml(data.verdict || "Uncertain")}</h3>
        <div class="resultSub">Confidence: <strong>${Math.round(conf)}%</strong> • Agents: ${escapeHtml(data.agent || "Forensic ensemble")}</div>
      </div>
      <div class="result-actions">
        <span class="tag">${escapeHtml(String(data.file_name || data.type || "report"))}</span>
        <div style="display:flex;gap:8px">
          <button id="exportJsonBtn" class="mini-btn" type="button">⬇ Export JSON</button>
          <button id="printBtn" class="mini-btn" type="button">🖨 Print / PDF</button>
        </div>
      </div>
    </div>

    <div class="notice" style="margin-top:16px">
      <span class="notice-icon">💡</span>
      <div><strong>Interpretation:</strong> ${escapeHtml(data.reasoning || "Analysis complete.")}</div>
    </div>

    <div class="evidence">${evidenceHtml}</div>
    ${modalityVisuals}
  `;

  // Wire dynamic result interactions
  $("exportJsonBtn")?.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(currentResult, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `satsangi-report-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  $("printBtn")?.addEventListener("click", () => window.print());

  resultEl.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      resultEl.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const img = $("inspectorImg");
      if (img) img.src = btn.dataset.src;
    });
  });

  if (data.type === "audio" && data.waveform?.length) {
    drawWaveform(data.waveform);
    resultEl.querySelectorAll(".segment-row").forEach((row) => {
      row.addEventListener("click", () => {
        const audio = $("audioPlayer");
        if (audio) {
          audio.currentTime = Number(row.dataset.start || 0);
          audio.play().catch(() => {});
        }
      });
    });
  }

  resultEl.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const h = await res.json();
    const ok = h.ollama && h.ffmpeg;
    $("healthDot").classList.toggle("warn", !ok);
    $("healthText").textContent = ok ? `Engine ready (${h.device.toUpperCase()})` : `Core ready (${h.device.toUpperCase()})`;

    const heads = h.trained_heads || {};
    $("modalBody").innerHTML = `
      <div class="metrics-grid" style="margin-bottom:14px">
        <div class="metric-tile"><span>Compute Device</span><strong>${escapeHtml(h.device.toUpperCase())}</strong></div>
        <div class="metric-tile"><span>FFmpeg</span><strong>${h.ffmpeg ? "Available" : "Missing"}</strong></div>
        <div class="metric-tile"><span>Ollama</span><strong>${h.ollama ? "Online" : "Offline"}</strong></div>
        <div class="metric-tile"><span>OpenCLIP</span><strong>${h.clip ? "Available" : "Missing"}</strong></div>
        <div class="metric-tile"><span>Faster-Whisper</span><strong>${h.whisper ? "Available" : "Missing"}</strong></div>
        <div class="metric-tile"><span>HF Transformers</span><strong>${h.transformers ? "Enabled" : "Missing"}</strong></div>
      </div>
      <p><strong>Text Agent Model:</strong> <code>${escapeHtml(h.text_agent_model)}</code></p>
      <p><strong>Vision Agent Model:</strong> <code>${escapeHtml(h.vision_agent_model)}</code></p>
      <p><strong>HF Image Detector:</strong> <code>${escapeHtml(h.hf_image_model)}</code></p>
      <p><strong>Trained Classifier Heads:</strong> Text (<code>${escapeHtml(heads.text || "n/a")}</code>), Image (<code>${escapeHtml(heads.image || "n/a")}</code>), Audio (<code>${escapeHtml(heads.audio || "n/a")}</code>)</p>
      ${h.ollama_models?.length ? `<p><strong>Detected Ollama Models:</strong> ${h.ollama_models.map((m) => `<code>${escapeHtml(m)}</code>`).join(" ")}</p>` : ""}
    `;
  } catch {
    $("healthText").textContent = "Backend unreachable";
    $("healthDot").classList.add("warn");
  }
}

// Event bindings
document.querySelectorAll(".mode").forEach((b) => b.addEventListener("click", () => setKind(b.dataset.kind)));
$("chooseBtn").addEventListener("click", () => fileInput.click());
drop.addEventListener("click", (e) => { if (e.target !== $("chooseBtn")) fileInput.click(); });
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files?.[0]; if (f) analyzeFile(f); });
fileInput.addEventListener("change", () => { if (fileInput.files?.[0]) analyzeFile(fileInput.files[0]); });

textInput.addEventListener("input", updateTextStats);
$("textAnalyze").addEventListener("click", analyzeText);
$("sampleAiBtn").addEventListener("click", () => { textInput.value = SAMPLE_AI_TEXT; updateTextStats(); });
$("sampleHumanBtn").addEventListener("click", () => { textInput.value = SAMPLE_HUMAN_TEXT; updateTextStats(); });
$("clearTextBtn").addEventListener("click", () => { textInput.value = ""; updateTextStats(); });

$("themeToggle").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  setTheme(cur === "dark" ? "light" : "dark");
});

$("healthBtn").addEventListener("click", () => $("modal").classList.add("open"));
$("closeModalBtn").addEventListener("click", () => $("modal").classList.remove("open"));
$("modal").addEventListener("click", (e) => { if (e.target === $("modal")) $("modal").classList.remove("open"); });

$("historyBtn").addEventListener("click", () => $("historyDrawer").classList.add("open"));
$("closeHistoryBtn").addEventListener("click", () => $("historyDrawer").classList.remove("open"));
$("clearHistoryBtn").addEventListener("click", () => {
  scanHistory = [];
  localStorage.removeItem("satsangi_history_v2");
  renderHistory();
});

// Initialize
setTheme(localStorage.getItem("satsangi_theme") || "dark");
setKind("text");
updateTextStats();
renderHistory();
loadHealth();
