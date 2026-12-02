const state = {
  elements: [
    { element: "Zr", amount: 65 },
    { element: "Cu", amount: 15 },
    { element: "Ni", amount: 12 },
    { element: "Al", amount: 8 },
  ],
  evaluationSummary: null,
  activeRegTarget: "dmax",
};

function switchTab(tabId) {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabId);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabId}`);
  });
}

document.getElementById("navList").addEventListener("click", (e) => {
  const btn = e.target.closest(".nav-item");
  if (btn) switchTab(btn.dataset.tab);
});

document.getElementById("btnStartPrediction").addEventListener("click", () => {
  switchTab("predictor");
});

document.getElementById("btnBackToPredict").addEventListener("click", () => {
  switchTab("predictor");
});

/* ---------- Alloy Predictor ---------- */
function parseFormulaString(formula) {
  const regex = /([A-Z][a-z]?)([0-9]*\.?[0-9]+)?/g;
  const parsed = [];
  let match;
  while ((match = regex.exec(formula.replace(/\s+/g, ""))) !== null) {
    parsed.push({
      element: match[1],
      amount: match[2] ? parseFloat(match[2]) : 1,
    });
  }
  return parsed;
}

function renderElements() {
  const container = document.getElementById("elementRows");
  container.innerHTML = "";

  state.elements.forEach((row, idx) => {
    const div = document.createElement("div");
    div.className = "elem-row";
    div.innerHTML = `
      <input type="text" class="input-control elem-sym" value="${row.element}" placeholder="El" data-idx="${idx}" />
      <input type="number" class="input-control elem-amt" value="${row.amount}" step="0.1" min="0" data-idx="${idx}" />
      <button type="button" class="btn-secondary elem-del" data-idx="${idx}" title="Remove">&times;</button>
    `;
    container.appendChild(div);
  });

  updatePreview();
}

function updatePreview() {
  const total = state.elements.reduce((acc, r) => acc + (Number(r.amount) || 0), 0);
  const valEl = document.getElementById("totalValidation");
  const isValid = Math.abs(total - 100) <= 0.5 && state.elements.some((r) => r.element && r.amount > 0);
  valEl.textContent = `Total: ${total.toFixed(1)}% \u2022 ${isValid ? "valid input" : "sum should be ~100%"}`;
  valEl.classList.toggle("invalid", !isValid);

  const bars = document.getElementById("compositionBars");
  bars.innerHTML = "";
  const denom = total > 0 ? total : 100;
  state.elements.forEach((r) => {
    if (!r.element) return;
    const pct = Math.max(0, (Number(r.amount) || 0) / denom * 100);
    const row = document.createElement("div");
    row.className = "pbar-row";
    row.innerHTML = `
      <strong>${r.element}</strong>
      <div class="pbar-track"><div class="pbar-fill" style="width:${Math.min(100, pct)}%"></div></div>
      <span class="muted">${(Number(r.amount) || 0).toFixed(1)}%</span>
    `;
    bars.appendChild(row);
  });
}

document.getElementById("elementRows").addEventListener("input", (e) => {
  const idx = Number(e.target.dataset.idx);
  if (e.target.classList.contains("elem-sym")) {
    state.elements[idx].element = e.target.value.trim();
  } else if (e.target.classList.contains("elem-amt")) {
    state.elements[idx].amount = parseFloat(e.target.value) || 0;
  }
  updatePreview();
});

document.getElementById("elementRows").addEventListener("click", (e) => {
  if (e.target.classList.contains("elem-del")) {
    const idx = Number(e.target.dataset.idx);
    state.elements.splice(idx, 1);
    renderElements();
  }
});

document.getElementById("btnAddElement").addEventListener("click", () => {
  state.elements.push({ element: "", amount: 0 });
  renderElements();
});

document.getElementById("btnParseFormula").addEventListener("click", () => {
  const raw = document.getElementById("formulaInput").value.trim();
  const parsed = parseFormulaString(raw);
  if (parsed.length > 0) {
    state.elements = parsed;
    renderElements();
  }
});

document.querySelectorAll(".chip[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const parsed = parseFormulaString(btn.dataset.preset);
    if (parsed.length > 0) {
      state.elements = parsed;
      document.getElementById("formulaInput").value = btn.dataset.preset;
      renderElements();
    }
  });
});

async function runPrediction(overrideFormula = null) {
  const errBox = document.getElementById("predictError");
  errBox.classList.add("hidden");
  const btn = document.getElementById("btnPredictGfa");
  btn.disabled = true;
  btn.textContent = "Running ML models...";

  try {
    const basis = document.getElementById("basisSelect").value;
    const payload = overrideFormula
      ? { formula: overrideFormula, basis: "at" }
      : {
          basis,
          formula: document.getElementById("formulaInput").value.trim(),
          elements: state.elements,
        };

    // Prefer element rows if formula input wasn't manually edited to differ
    if (!overrideFormula && !payload.formula) {
      delete payload.formula;
    } else if (!overrideFormula) {
      // If element rows exist, send elements so edits to rows always apply
      payload.formula = "";
    }

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Prediction failed");
    }

    renderPredictionResults(data);
    switchTab("results");
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict GFA";
  }
}

document.getElementById("btnPredictGfa").addEventListener("click", () => runPrediction());
document.getElementById("btnRunDefaultPredict").addEventListener("click", () => runPrediction("Zr65Cu15Ni12Al8"));

function renderPredictionResults(data) {
  document.getElementById("resultsEmpty").classList.add("hidden");
  document.getElementById("resultsContent").classList.remove("hidden");

  const isGlass = data.GFA_prediction === "Glass-forming";
  const banner = document.getElementById("resStatusBanner");
  banner.classList.toggle("negative", !isGlass);

  document.getElementById("resClassTitle").textContent = `${data.GFA_prediction} (${data.Composition})`;
  document.getElementById("resClassSub").textContent = `RandomForest GFA classifier \u2022 Basis: ${data.basis_used.toUpperCase()}`;
  document.getElementById("resProbBadge").textContent = `${(data.GFA_probability * 100).toFixed(1)}% GFA prob.`;

  document.getElementById("res-tg").textContent = `${data.TG.toFixed(1)} K`;
  document.getElementById("res-tx").textContent = `${data.TX.toFixed(1)} K`;
  document.getElementById("res-tl").textContent = `${data.TL.toFixed(1)} K`;
  document.getElementById("res-dtx").textContent = `${data.delta_Tx.toFixed(1)} K`;
  document.getElementById("res-trg").textContent = data.Trg.toFixed(3);
  document.getElementById("res-gamma").textContent = data.gamma.toFixed(3);
  document.getElementById("res-dmax").textContent = `${data.DMAX.toFixed(2)} mm`;

  const note = document.getElementById("resDomainNote");
  if (data.TG > data.TL || data.DMAX < 0) {
    note.textContent = "Note: Some regressed values fall outside typical physical bounds (e.g., Tg > Tl), indicating sparse training coverage in dataset_02.csv for this composition.";
    note.classList.remove("hidden");
  } else {
    note.classList.add("hidden");
  }
}

/* ---------- Overview & Evaluation & Explainability ---------- */
async function loadOverview() {
  try {
    const res = await fetch("/api/overview");
    const data = await res.json();
    const ds = data.datasets || {};
    document.getElementById("ov-clf-total").textContent = (ds.clf_total || 0).toLocaleString();
    document.getElementById("ov-clf-meta").textContent = `${ds.clf_positive || 0} glass / ${ds.clf_negative || 0} non-glass`;
    document.getElementById("ov-tl-total").textContent = (ds.tl_count || 0).toLocaleString();
    document.getElementById("ov-tx-total").textContent = (ds.tx_count || 0).toLocaleString();
    document.getElementById("ov-tg-total").textContent = (ds.tg_count || 0).toLocaleString();
  } catch (e) {
    console.error("Overview load failed", e);
  }
}

async function loadEvaluation() {
  try {
    const res = await fetch("/api/evaluation");
    const data = await res.json();
    if (!data.summary) return;
    state.evaluationSummary = data.summary;

    const clf = data.summary.classification;
    const bestClf = clf.metrics[0];
    document.getElementById("eval-best-clf").textContent = `${clf.best_model} (${(bestClf.test_accuracy * 100).toFixed(1)}% Acc)`;
    document.getElementById("eval-best-clf-sub").textContent = `CV ROC-AUC: ${bestClf.cv_roc_auc_mean.toFixed(4)} \u2022 Test ROC-AUC: ${bestClf.test_roc_auc.toFixed(4)}`;

    const dmax = data.summary.regression.dmax;
    const bestDmax = dmax.metrics[0];
    document.getElementById("eval-best-dmax").textContent = `${dmax.best_model} (R\u00b2 ${bestDmax.test_r2.toFixed(3)})`;
    document.getElementById("eval-best-dmax-sub").textContent = `CV R\u00b2: ${bestDmax.cv_r2_mean.toFixed(4)} \u2022 Test RMSE: ${bestDmax.test_rmse.toFixed(3)} mm`;

    const clfBody = document.querySelector("#clfMetricsTable tbody");
    clfBody.innerHTML = clf.metrics
      .map(
        (m) => `<tr>
        <td><strong>${m.model}</strong></td>
        <td>${m.cv_roc_auc_mean.toFixed(4)} &plusmn; ${m.cv_roc_auc_std.toFixed(4)}</td>
        <td>${m.cv_accuracy_mean.toFixed(4)}</td>
        <td>${m.cv_f1_mean.toFixed(4)}</td>
        <td>${m.test_roc_auc.toFixed(4)}</td>
        <td>${m.test_accuracy.toFixed(4)}</td>
        <td>${m.test_precision.toFixed(4)}</td>
        <td>${m.test_recall.toFixed(4)}</td>
        <td>${m.test_f1.toFixed(4)}</td>
      </tr>`
      )
      .join("");

    renderRegTable(state.activeRegTarget);

    const plotsGrid = document.getElementById("evalPlotsGrid");
    const plotEntries = [
      ["ROC Curves (Test Set)", data.plots.roc_curves],
      ["Confusion Matrix", data.plots.confusion_matrix],
      ["Predicted vs. Actual", data.plots.regression_pred_vs_actual],
    ].filter(([, url]) => Boolean(url));

    plotsGrid.innerHTML = plotEntries
      .map(
        ([title, url]) => `<div class="card plot-card">
        <h3>${title}</h3>
        <img src="${url}" alt="${title}" />
      </div>`
      )
      .join("");
  } catch (e) {
    console.error("Evaluation load failed", e);
  }
}

function renderRegTable(target) {
  if (!state.evaluationSummary) return;
  const regData = state.evaluationSummary.regression[target];
  if (!regData) return;
  const tbody = document.querySelector("#regMetricsTable tbody");
  tbody.innerHTML = regData.metrics
    .map(
      (m) => `<tr>
      <td><strong>${m.model}</strong></td>
      <td>${m.cv_r2_mean.toFixed(4)} &plusmn; ${m.cv_r2_std.toFixed(4)}</td>
      <td>${m.cv_rmse_mean.toFixed(3)}</td>
      <td>${m.cv_mae_mean.toFixed(3)}</td>
      <td>${m.test_r2.toFixed(4)}</td>
      <td>${m.test_rmse.toFixed(3)}</td>
      <td>${m.test_mae.toFixed(3)}</td>
    </tr>`
    )
    .join("");
}

document.getElementById("regTargetTabs").addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  document.querySelectorAll("#regTargetTabs .seg-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  state.activeRegTarget = btn.dataset.target;
  renderRegTable(state.activeRegTarget);
});

async function loadExplainability() {
  try {
    const res = await fetch("/api/explainability");
    const data = await res.json();
    if (!data.features) return;

    const top15 = data.features.slice(0, 15);
    const maxImp = top15[0]?.importance || 1;
    const container = document.getElementById("featureImportanceBars");
    container.innerHTML = top15
      .map(
        (f) => `<div class="fi-row">
        <span class="fi-name" title="${f.feature}">${f.feature}</span>
        <div class="pbar-track"><div class="pbar-fill" style="width:${(f.importance / maxImp) * 100}%"></div></div>
        <span class="muted">${f.importance.toFixed(4)}</span>
      </div>`
      )
      .join("");

    if (data.plot_url) {
      document.getElementById("topFeaturesImgWrap").innerHTML = `<img src="${data.plot_url}" alt="Top Features" />`;
    }
  } catch (e) {
    console.error("Explainability load failed", e);
  }
}

/* ---------- Optimization ---------- */
function renderOptCandidates(candidates, titleText) {
  document.getElementById("optTableTitle").textContent = titleText;
  document.getElementById("optCountBadge").textContent = `${candidates.length} unique candidates`;
  const tbody = document.querySelector("#optTable tbody");
  tbody.innerHTML = candidates
    .map(
      (c) => `<tr>
      <td><strong>${c.Composition}</strong></td>
      <td>${Number(c.Tx).toFixed(1)}</td>
      <td>${Number(c.Tg).toFixed(1)}</td>
      <td>${Number(c.Tl).toFixed(1)}</td>
      <td>${Number(c.Gamma).toFixed(4)}</td>
      <td>${(Number(c.GFA_probability) * 100).toFixed(1)}%</td>
      <td><button type="button" class="chip opt-inspect" data-formula="${c.Composition}">Predict</button></td>
    </tr>`
    )
    .join("");
}

document.querySelector("#optTable tbody").addEventListener("click", (e) => {
  const btn = e.target.closest(".opt-inspect");
  if (!btn) return;
  const formula = btn.dataset.formula;
  const parsed = parseFormulaString(formula);
  if (parsed.length > 0) {
    state.elements = parsed;
    renderElements();
  }
  runPrediction(formula.replace(/\s+/g, ""));
});

async function loadCachedOptimization() {
  try {
    const res = await fetch("/api/optimization");
    const data = await res.json();
    renderOptCandidates(data.candidates || [], "Optimized candidates (from results/optimized_alloys.csv)");
  } catch (e) {
    console.error("Cached optimization load failed", e);
  }
}

document.getElementById("btnRunOptimize").addEventListener("click", async () => {
  const btn = document.getElementById("btnRunOptimize");
  const errBox = document.getElementById("optError");
  errBox.classList.add("hidden");
  btn.disabled = true;
  btn.textContent = "Running NSGA-II...";

  try {
    const payload = {
      cu_bounds: [parseFloat(document.getElementById("cuMin").value), parseFloat(document.getElementById("cuMax").value)],
      ni_bounds: [parseFloat(document.getElementById("niMin").value), parseFloat(document.getElementById("niMax").value)],
      al_bounds: [parseFloat(document.getElementById("alMin").value), parseFloat(document.getElementById("alMax").value)],
      pop_size: parseInt(document.getElementById("optPop").value, 10),
      n_gen: parseInt(document.getElementById("optGen").value, 10),
      min_gfa: parseFloat(document.getElementById("optGfa").value),
    };

    const res = await fetch("/api/optimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Optimization failed");

    renderOptCandidates(data.candidates || [], "Live NSGA-II Pareto-optimal candidates");
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run NSGA-II Optimization";
  }
});

// Initialize
renderElements();
loadOverview();
loadEvaluation();
loadExplainability();
loadCachedOptimization();
