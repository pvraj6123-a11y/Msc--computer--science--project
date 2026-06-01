/**
 * app.js
 * ------
 * Client-side logic for the Fake News Detection dashboard.
 *
 * Sections:
 *  1. Tab navigation
 *  2. Single-model prediction (Tab 1)
 *  3. Multi-model comparison (Tab 2)
 *  4. Training dashboard with Chart.js (Tab 3)
 *  5. Utility helpers
 */

// ── 1. Tab navigation ────────────────────────────────────────────────────────

const tabBtns   = document.querySelectorAll(".tab-btn");
const tabPanels = document.querySelectorAll(".tab-panel");

tabBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;

    tabBtns.forEach((b) => b.classList.remove("active"));
    tabPanels.forEach((p) => p.classList.remove("active"));

    btn.classList.add("active");
    document.getElementById(`tab-${target}`).classList.add("active");
  });
});


// ── 2. Single-model prediction ────────────────────────────────────────────────

const inputText  = document.getElementById("input-text");
const charCount  = document.getElementById("char-count");
const modelSel   = document.getElementById("model-select");
const btnPredict = document.getElementById("btn-predict");
const resultCard = document.getElementById("result-card");
const errorBox   = document.getElementById("error-box");

const ENDPOINT_MAP = {
  ml:   "/predict_ml",
  lstm: "/predict_lstm",
  bert: "/predict_bert",
};

inputText.addEventListener("input", () => {
  charCount.textContent = `${inputText.value.length} characters`;
});

btnPredict.addEventListener("click", async () => {
  const text = inputText.value.trim();
  if (!text) { showError(errorBox, "Please enter some text before analysing."); return; }

  const endpoint = ENDPOINT_MAP[modelSel.value];
  hideEl(resultCard);
  hideEl(errorBox);
  showLoading("Analysing with " + modelSel.options[modelSel.selectedIndex].text + "…");

  try {
    const data = await postJSON(endpoint, { text });
    renderSingleResult(data);
  } catch (err) {
    showError(errorBox, err.message);
  } finally {
    hideLoading();
  }
});

function renderSingleResult(data) {
  const badge = document.getElementById("result-badge");
  const label = data.prediction;      // "FAKE" | "REAL"
  const conf  = data.confidence;      // 0.0 – 1.0

  badge.textContent = label;
  badge.className   = `result-badge ${label.toLowerCase()}`;

  document.getElementById("result-model").textContent = data.model;
  document.getElementById("result-conf").textContent  = `${(conf * 100).toFixed(1)} %`;
  document.getElementById("result-clean").textContent = data.cleaned_text || "—";

  const bar   = document.getElementById("conf-bar");
  bar.style.width      = `${conf * 100}%`;
  bar.style.background = label === "REAL" ? "#3fb950" : "#f85149";

  showEl(resultCard);
}


// ── 3. Multi-model comparison ─────────────────────────────────────────────────

const compareText  = document.getElementById("compare-text");
const btnCompare   = document.getElementById("btn-compare");
const compareGrid  = document.getElementById("compare-grid");
const compareError = document.getElementById("compare-error");

btnCompare.addEventListener("click", async () => {
  const text = compareText.value.trim();
  if (!text) { showError(compareError, "Please enter some text."); return; }

  hideEl(compareGrid);
  hideEl(compareError);
  showLoading("Running all three models…");

  try {
    const data = await postJSON("/predict_all", { text });
    renderCompareGrid(data.results, data.errors);
  } catch (err) {
    showError(compareError, err.message);
  } finally {
    hideLoading();
  }
});

function renderCompareGrid(results, errors) {
  compareGrid.innerHTML = "";

  const modelMeta = {
    "Logistic Regression": { icon: "📊", color: "#58a6ff" },
    "LSTM":                { icon: "🔁", color: "#bc8cff" },
    "BERT":                { icon: "🤖", color: "#3fb950" },
  };

  // Merge successful results and errors
  const allModels = new Set([...Object.keys(results), ...Object.keys(errors)]);

  allModels.forEach((model) => {
    const card = document.createElement("div");
    card.className = "compare-card";

    const meta = modelMeta[model] || { icon: "🧠", color: "#8b949e" };

    if (errors[model]) {
      const nameEl = document.createElement("div");
      nameEl.className = "model-name";
      nameEl.textContent = meta.icon + " " + model;

      const badgeEl = document.createElement("div");
      badgeEl.className = "pred-badge error";
      badgeEl.textContent = "Unavailable";

      const errEl = document.createElement("div");
      errEl.className = "conf-text";
      errEl.style.fontSize = ".75rem";
      errEl.textContent = "Model not loaded — train first.";

      card.appendChild(nameEl);
      card.appendChild(badgeEl);
      card.appendChild(errEl);
    } else {
      const r        = results[model];
      const label    = r.prediction;
      const conf     = r.confidence;
      const barColor = label === "REAL" ? "#3fb950" : "#f85149";

      const nameEl = document.createElement("div");
      nameEl.className = "model-name";
      nameEl.textContent = meta.icon + " " + model;

      const badgeEl = document.createElement("div");
      badgeEl.className = "pred-badge " + label.toLowerCase();
      badgeEl.textContent = label;

      const confEl = document.createElement("div");
      confEl.className = "conf-text";
      const strong = document.createElement("strong");
      strong.textContent = (conf * 100).toFixed(1) + "%";
      confEl.append("Confidence: ", strong);

      const barWrap = document.createElement("div");
      barWrap.className = "mini-bar-wrap";
      const bar = document.createElement("div");
      bar.className = "mini-bar";
      bar.style.width      = (conf * 100) + "%";
      bar.style.background = barColor;
      barWrap.appendChild(bar);

      card.appendChild(nameEl);
      card.appendChild(badgeEl);
      card.appendChild(confEl);
      card.appendChild(barWrap);
    }

    compareGrid.appendChild(card);
  });

  showEl(compareGrid);
}


// ── 4. Training dashboard ─────────────────────────────────────────────────────

const btnLoadResults   = document.getElementById("btn-load-results");
const dashboardContent = document.getElementById("dashboard-content");
const dashboardError   = document.getElementById("dashboard-error");

let chartInstance = null;

const FIGURE_NAMES = [
  { file: "cm_logistic_regression.png",  label: "Confusion Matrix — Logistic Regression" },
  { file: "cm_lstm.png",                  label: "Confusion Matrix — LSTM" },
  { file: "cm_bert.png",                  label: "Confusion Matrix — BERT" },
  { file: "history_lstm.png",             label: "Training History — LSTM" },
  { file: "model_comparison.png",         label: "Model Comparison" },
];

btnLoadResults.addEventListener("click", async () => {
  hideEl(dashboardContent);
  hideEl(dashboardError);
  showLoading("Loading training results…");

  try {
    const res = await fetch("/api/results");
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || "Failed to load results");
    }
    const data = await res.json();
    renderDashboard(data);
  } catch (err) {
    showError(dashboardError, err.message);
  } finally {
    hideLoading();
  }
});

function renderDashboard(data) {
  // ── Metrics table
  const tbody = document.getElementById("metrics-tbody");
  tbody.innerHTML = "";

  Object.entries(data).forEach(([model, m]) => {
    const tr = document.createElement("tr");

    const tdModel = document.createElement("td");
    const strong = document.createElement("strong");
    strong.textContent = model;
    tdModel.appendChild(strong);

    [[m.accuracy, "accuracy"], [m.precision, "precision"], [m.recall, "recall"], [m.f1, "f1"]].forEach(([val]) => {
      const td = document.createElement("td");
      td.className = "td-score " + scoreClass(val);
      td.textContent = pct(val);
      tr.appendChild(td);
    });

    tr.insertBefore(tdModel, tr.firstChild);
    tbody.appendChild(tr);
  });

  // ── Chart.js grouped bar chart
  if (chartInstance) { chartInstance.destroy(); }

  const labels  = Object.keys(data);
  const metrics = ["accuracy", "precision", "recall", "f1"];
  const colors  = ["#58a6ff", "#bc8cff", "#3fb950", "#ffa657"];
  const labels2 = ["Accuracy", "Precision", "Recall", "F1-Score"];

  const datasets = metrics.map((m, i) => ({
    label: labels2[i],
    data: labels.map((model) => +(data[model][m] * 100).toFixed(2)),
    backgroundColor: colors[i] + "cc",
    borderColor: colors[i],
    borderWidth: 1.5,
    borderRadius: 4,
  }));

  const ctx = document.getElementById("comparison-chart").getContext("2d");
  chartInstance = new Chart(ctx, {
    type: "bar",
    data: { labels, datasets },
    options: {
      responsive: true,
      plugins: {
        legend: { labels: { color: "#8b949e", font: { size: 12 } } },
        tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: ${c.parsed.y.toFixed(2)}%` } },
      },
      scales: {
        x: { ticks: { color: "#8b949e" }, grid: { color: "#30363d" } },
        y: {
          min: 0, max: 100,
          ticks: { color: "#8b949e", callback: (v) => v + "%" },
          grid: { color: "#30363d" },
        },
      },
    },
  });

  // ── Figures
  const figuresGrid = document.getElementById("figures-grid");
  figuresGrid.innerHTML = "";

  FIGURE_NAMES.forEach(({ file, label }) => {
    const card = document.createElement("div");
    card.className = "figure-card";

    const img = document.createElement("img");
    img.src   = `/api/figures/${file}`;
    img.alt   = label;
    img.onerror = () => { card.style.display = "none"; };   // hide missing figures silently

    const cap = document.createElement("p");
    cap.className   = "figure-caption";
    cap.textContent = label;

    card.appendChild(img);
    card.appendChild(cap);
    figuresGrid.appendChild(card);
  });

  showEl(dashboardContent);
}

function scoreClass(v) {
  if (v >= 0.85) return "score-high";
  if (v >= 0.70) return "score-mid";
  return "score-low";
}

function pct(v) { return (v * 100).toFixed(2) + "%"; }


// ── 5. Utilities ──────────────────────────────────────────────────────────────

const loadingOverlay = document.getElementById("loading-overlay");
const loadingMsg     = document.getElementById("loading-msg");

function showLoading(msg = "Processing…") {
  loadingMsg.textContent = msg;
  loadingOverlay.classList.remove("hidden");
}

function hideLoading() {
  loadingOverlay.classList.add("hidden");
}

function showEl(el)  { el.classList.remove("hidden"); }
function hideEl(el)  { el.classList.add("hidden"); }

function showError(el, msg) {
  el.textContent = `⚠ ${msg}`;
  el.classList.remove("hidden");
}

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  const json = await res.json();
  if (!res.ok) { throw new Error(json.error || `HTTP ${res.status}`); }
  return json;
}
