// ---------- helpers ----------
const $ = (id) => document.getElementById(id);
const API = (path) => `${location.origin}${path}`; // same host/port as Flask

async function fetchJSON(url, opts) {
  const res = await fetch(url, opts);
  let json = null;
  try { json = await res.json(); } catch {}
  if (!res.ok) throw new Error(json?.error || `HTTP ${res.status}`);
  return json;
}

function setVisible(el, show) {
  if (!el) return;
  el.style.display = show ? "block" : "none";
}

// ---------- eligibility (kept from your original, but uses relative URL) ----------
function checkEligibility() {
  const landSize = parseFloat($("landSize")?.value || "NaN");
  const income = parseFloat($("income")?.value || "NaN");

  const userData = { land_size: landSize, income: income };

  fetch(API("/check-eligibility"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(userData),
  })
    .then((r) => r.json())
    .then((data) => {
      const resultDiv = $("result");
      if (!resultDiv) return;
      if (Array.isArray(data.eligible_schemes) && data.eligible_schemes.length > 0) {
        resultDiv.innerHTML =
          "<strong>Eligible Schemes:</strong><br>" + data.eligible_schemes.join("<br>");
      } else {
        resultDiv.innerHTML = "No matching schemes found.";
      }
      setVisible(resultDiv, true);
    })
    .catch((err) => console.log("Error:", err));
}

// ---------- summarization w/ algorithm + model override ----------
/**
 * Reads text from either:
 *  - #scheme-details (existing UI)
 *  - or #inputText (new Summarization Tester panel)
 * Returns { text, sourceId }
 */
function readSummarizationText() {
  const schemeEl = $("scheme-details");
  if (schemeEl && schemeEl.innerText?.trim()) {
    return { text: schemeEl.innerText.trim(), sourceId: "scheme-details" };
  }
  const inputEl = $("inputText");
  if (inputEl && inputEl.value?.trim()) {
    return { text: inputEl.value.trim(), sourceId: "inputText" };
  }
  return { text: "", sourceId: null };
}

/**
 * Build request body with algo + optional model override if present in DOM.
 */
function buildSummarizeBody(text) {
  // defaults
  let algo = "bart";
  let model = "";

  const algoSel = $("algoSelect");
  if (algoSel && algoSel.value) algo = algoSel.value;

  const modelOv = $("modelOverride");
  if (modelOv && modelOv.value) model = modelOv.value.trim();

  const body = { text, algo };
  if (model && ["bart", "pegasus", "t5"].includes(algo)) {
    body.model = model;
  }
  return body;
}

function renderResultCard(json) {
  const card = $("resultCard");
  const header = $("resultHeader");
  const badges = $("resultBadges");
  const pre = $("resultSummary");
  if (!card || !header || !badges || !pre) return;

  setVisible(card, true);

  header.innerHTML =
    `<strong>${(json.algo || "bart").toUpperCase()}</strong>` +
    (json.model ? ` <span class="muted">(${json.model})</span>` : "");

  const chips = [];
  if (json.latency_s != null) chips.push(`latency: ${json.latency_s}s`);
  if (json.input_chars != null) chips.push(`in: ${json.input_chars}`);
  if (json.summary_chars != null) chips.push(`out: ${json.summary_chars}`);
  if (json.compression_ratio != null) chips.push(`compression: ${json.compression_ratio}`);

  badges.innerHTML = chips.map((c) => `<span class="badge">${c}</span>`).join(" ");
  pre.textContent = json.summary || "";
}

function renderResultFallback(targetId, jsonOrError, inLen) {
  const out = $(targetId); // e.g., "summary-output"
  if (!out) return;
  if (jsonOrError?.summary) {
    out.innerText = jsonOrError.summary;
  } else if (jsonOrError?.error) {
    out.innerText = `❌ ${jsonOrError.error}`;
  } else if (jsonOrError instanceof Error) {
    out.innerText = `❌ ${jsonOrError.message || jsonOrError}`;
  } else {
    out.innerText = inLen ? "No summary received." : "No input provided.";
  }
}

/**
 * Summarize handler used by both old and new UI.
 * - Reads text from #scheme-details or #inputText
 * - Sends {text, algo, model?} to /api/summarize
 * - Renders either:
 *    - new result card (if present) OR
 *    - legacy #summary-output content
 */
async function summarizeScheme() {
  const { text, sourceId } = readSummarizationText();
  const inputLen = text.length;

  // target for legacy UI
  const legacyOutId = "summary-output";

  if (!inputLen) {
    renderResultFallback(legacyOutId, null, inputLen);
    return;
  }

  const body = buildSummarizeBody(text);

  try {
    const json = await fetchJSON(API("/api/summarize"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });

    // Prefer new card if it's on the page
    if ($("resultCard")) renderResultCard(json);
    else renderResultFallback(legacyOutId, json, inputLen);

    // Optionally refresh quick health box if present
    refreshHealth();
  } catch (err) {
    if ($("resultCard")) {
      renderResultCard({
        algo: body.algo,
        model: body.model,
        summary: `❌ ${err.message || err}`,
        latency_s: null,
        input_chars: inputLen,
        summary_chars: 0,
        compression_ratio: null,
      });
    } else {
      renderResultFallback(legacyOutId, err, inputLen);
    }
  }
}

// ---------- quick /health viewer (optional) ----------
async function refreshHealth() {
  const box = $("quickHealth");
  if (!box) return;
  try {
    const json = await fetchJSON(API("/health"));
    box.textContent = JSON.stringify(json, null, 2);
  } catch (e) {
    box.textContent = `❌ ${e.message || e}`;
  }
}

// ---------- wiring ----------
document.addEventListener("DOMContentLoaded", function () {
  // legacy summarize button
  const summarizeBtn = $("summarize-btn");
  if (summarizeBtn) summarizeBtn.addEventListener("click", summarizeScheme);

  // new panel buttons (if present)
  const btnRun = $("btnRun");
  if (btnRun) btnRun.addEventListener("click", summarizeScheme);

  const btnClear = $("btnClear");
  if (btnClear) {
    btnClear.addEventListener("click", () => {
      setVisible($("resultCard"), false);
      const ids = ["resultHeader", "resultBadges", "resultSummary"];
      ids.forEach((id) => {
        const el = $(id);
        if (el) el.innerHTML = "";
      });
      const legacyOut = $("summary-output");
      if (legacyOut) legacyOut.innerText = "";
    });
  }

  // eligibility trigger if your page uses it somewhere (optional)
  const eligibilityBtn = $("eligibility-btn");
  if (eligibilityBtn) eligibilityBtn.addEventListener("click", checkEligibility);

  // initial health load (if box exists)
  refreshHealth();
});
