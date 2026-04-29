/* Pipe Leak Detection — dashboard logic.
 *
 * The page expects to be served by the FastAPI app (so /health, /sensors,
 * /sample_window, /predict are all same-origin). If you open the HTML file
 * directly via file://, point API_BASE at your uvicorn URL.
 */
const API_BASE = ""; // same origin
const $ = (sel) => document.querySelector(sel);

let META = null;       // /health response (window_size, threshold, feature_names, ...)
let LAST_GT = null;    // ground-truth label of the most recently loaded sample window
let LAST_PRESSURE_IDX = 0;

// ----------------------------- helpers -----------------------------
async function api(path, opts = {}) {
  const res = await fetch(API_BASE + path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json();
}

function setStatus(kind, text) {
  const dot = $(".dot");
  dot.classList.remove("dot-ok", "dot-warn", "dot-err");
  dot.classList.add(kind === "ok" ? "dot-ok" : kind === "err" ? "dot-err" : "dot-warn");
  $("#status-text").textContent = text;
}

// ----------------------------- bootstrap -----------------------------
async function bootstrap() {
  try {
    META = await api("/health");
    setStatus("ok",
      `model: ${META.model.toUpperCase()} · threshold: ${META.threshold.toFixed(2)} · window: ${META.window_size}`);
    LAST_PRESSURE_IDX = META.feature_names.indexOf("Pressure");
    buildWindowTable(META.feature_names, META.window_size);
    await loadSensors();
  } catch (e) {
    setStatus("err", `API unreachable — ${e.message}`);
  }
}

async function loadSensors() {
  const { sensors } = await api("/sensors");
  const sel = $("#sensor");
  sel.innerHTML = "";
  sensors.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s; opt.textContent = s;
    sel.appendChild(opt);
  });
}

// ----------------------------- window table -----------------------------
function buildWindowTable(features, win) {
  const head = $("#window-head");
  head.innerHTML = `<th>t</th>` + features.map((f) => `<th>${f}</th>`).join("");
  const body = $("#window-body");
  body.innerHTML = "";
  for (let t = 0; t < win; t++) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>t-${win - 1 - t}</td>` +
      features.map(() => `<td><input type="number" step="any" value="0" /></td>`).join("");
    body.appendChild(tr);
  }
}

function fillWindowTable(window) {
  const rows = $("#window-body").querySelectorAll("tr");
  for (let i = 0; i < rows.length; i++) {
    const inputs = rows[i].querySelectorAll("input");
    for (let j = 0; j < inputs.length; j++) {
      inputs[j].value = (window[i][j]).toFixed(3);
    }
  }
  drawSparkline();
}

function readWindowFromTable() {
  const rows = $("#window-body").querySelectorAll("tr");
  return Array.from(rows).map((tr) =>
    Array.from(tr.querySelectorAll("input")).map((inp) => Number(inp.value)));
}

// ----------------------------- sample loading -----------------------------
async function loadSample(filter) {
  const sensor = $("#sensor").value;
  const qs = filter === undefined ? "" : `&leak=${filter}`;
  const hint = $("#sample-hint");
  hint.textContent = "loading sample…";
  try {
    const data = await api(`/sample_window?sensor_id=${encodeURIComponent(sensor)}${qs}`);
    fillWindowTable(data.window);
    LAST_GT = data.ground_truth;
    hint.textContent = `loaded — last-row ground truth: ${LAST_GT === 1 ? "LEAK" : "no leak"}` +
      (data.contains_leak ? " (window contains a leak row)" : "");
  } catch (e) {
    hint.textContent = `error: ${e.message}`;
    LAST_GT = null;
  }
}

// ----------------------------- predict -----------------------------
async function predict() {
  const sensor = $("#sensor").value;
  const window = readWindowFromTable();
  try {
    const res = await api("/predict", {
      method: "POST",
      body: JSON.stringify({ sensor_id: sensor, window }),
    });
    showResult(res);
  } catch (e) {
    setStatus("err", e.message);
  }
}

function showResult(res) {
  $("#empty-state").classList.add("hidden");
  $("#result").classList.remove("hidden");

  const verdict = $("#verdict");
  verdict.classList.remove("verdict-leak", "verdict-noleak");
  if (res.leak) {
    verdict.classList.add("verdict-leak");
    $("#verdict-icon").textContent = "⚠";
    $("#verdict-text").textContent = "LEAK detected";
  } else {
    verdict.classList.add("verdict-noleak");
    $("#verdict-icon").textContent = "✓";
    $("#verdict-text").textContent = "No leak";
  }

  const pct = (res.leak_probability * 100).toFixed(1);
  $("#prob-pct").textContent = `${pct}%`;
  $("#prob-bar").style.width = `${pct}%`;
  $("#thr-marker").style.left = `calc(${(res.threshold * 100).toFixed(1)}% - 1px)`;
  $("#thr-value").textContent = res.threshold.toFixed(2);
  $("#model-value").textContent = res.model.toUpperCase();
  $("#gt-value").textContent =
    LAST_GT === null ? "—" : (LAST_GT === 1 ? "LEAK" : "no leak");
}

// ----------------------------- sparkline -----------------------------
function drawSparkline() {
  const svg = $("#sparkline");
  if (LAST_PRESSURE_IDX < 0) return;
  const win = readWindowFromTable();
  const pressures = win.map((row) => row[LAST_PRESSURE_IDX]);

  const w = svg.clientWidth || 400;
  const h = 90, pad = 6;
  const min = Math.min(...pressures), max = Math.max(...pressures);
  const range = max - min || 1;

  const x = (i) => pad + (i / (pressures.length - 1)) * (w - 2 * pad);
  const y = (v) => h - pad - ((v - min) / range) * (h - 2 * pad);

  const path = pressures.map((v, i) => `${i === 0 ? "M" : "L"} ${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
  const area = `${path} L ${x(pressures.length - 1).toFixed(1)} ${h - pad} L ${x(0).toFixed(1)} ${h - pad} Z`;

  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.innerHTML = `
    <defs>
      <linearGradient id="g" x1="0" x2="0" y1="0" y2="1">
        <stop offset="0" stop-color="#4f9eff" stop-opacity="0.45"/>
        <stop offset="1" stop-color="#4f9eff" stop-opacity="0"/>
      </linearGradient>
    </defs>
    <path d="${area}" fill="url(#g)" stroke="none"/>
    <path d="${path}" stroke="#4f9eff" stroke-width="2" fill="none"/>
  `;
}

// ----------------------------- wire up -----------------------------
$("#btn-any").addEventListener("click", () => loadSample(undefined));
$("#btn-leak").addEventListener("click", () => loadSample(true));
$("#btn-clean").addEventListener("click", () => loadSample(false));
$("#btn-predict").addEventListener("click", predict);
$("#window-body").addEventListener("input", () => drawSparkline());
window.addEventListener("resize", drawSparkline);

bootstrap();
