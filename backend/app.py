from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import requests
import time
import threading
from collections import deque
from statistics import mean

# ---------- Optional local extractive baseline (TextRank) ----------
_TEXTRANK_AVAILABLE = True
try:
    import re
    import networkx as nx
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    _TEXTRANK_AVAILABLE = False


_METRICS_LOCK = threading.Lock()

# Global rolling metrics (kept compatible with your original)
LATENCIES = deque(maxlen=1000)
BYTES_IN = 0
BYTES_OUT = 0
COMPRESSION_RATIOS = deque(maxlen=1000)
REQUESTS = []   # list of {input_chars, summary_chars, compression_ratio, latency_s, error, algo}
ERRORS = 0

# Per-algorithm metrics
ALGOS = ["bart", "pegasus", "t5", "textrank"]
PERF = {
    algo: {
        "total": 0,
        "errors": 0,
        "latencies": deque(maxlen=2000),
        "bytes_in": 0,
        "bytes_out": 0,
        "compression": deque(maxlen=2000),
        "last_10": deque(maxlen=10),
    }
    for algo in ALGOS
}

def _percentile(seq, p):
    if not seq:
        return None
    s = sorted(seq)
    k = int(round((p / 100) * (len(s) - 1)))
    return s[k]

# alias used in your original /metrics
def _p(seq, p):
    return _percentile(seq, p)

def _record(algo: str, input_text: str, summary: str, latency_s: float, error: bool):
    """Record both global and per-algorithm metrics."""
    global ERRORS, BYTES_IN, BYTES_OUT

    with _METRICS_LOCK:
        # global-style record compatible with your original /metrics
        REQUESTS.append({
            "input_chars": len(input_text),
            "summary_chars": len(summary) if summary else 0,
            "compression_ratio": (len(summary) / len(input_text)) if input_text else None,
            "latency_s": latency_s,
            "error": error,
            "algo": algo,
        })
        if error:
            ERRORS += 1
        else:
            LATENCIES.append(latency_s)
            BYTES_IN += len((input_text or "").encode("utf-8"))
            BYTES_OUT += len((summary or "").encode("utf-8"))
            if input_text:
                COMPRESSION_RATIOS.append(len(summary) / len(input_text))

        # per-algorithm rollups
        m = PERF.get(algo)
        if m:
            m["total"] += 1
            m["errors"] += int(bool(error))
            if not error:
                m["latencies"].append(latency_s)
                m["bytes_in"] += len((input_text or "").encode("utf-8"))
                m["bytes_out"] += len((summary or "").encode("utf-8"))
                if input_text:
                    m["compression"].append(len(summary) / len(input_text))
            m["last_10"].append({
                "in": len(input_text or ""),
                "out": len(summary or ""),
                "dt_s": round(latency_s, 4),
                "error": error,
            })

# ---------------------------
# Flask setup
# ---------------------------
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)  # Allow frontend JS to access the API

# ---------------------------
# HF config
# ---------------------------
HF_API_TOKEN = os.getenv("HUGGINGFACE_API_KEY")
if not HF_API_TOKEN:
    raise RuntimeError("Set HUGGINGFACE_API_KEY env var before running.")

# Default models (can override via env)
HF_MODEL_BART = os.getenv("HF_MODEL_BART", "facebook/bart-large-cnn")
HF_MODEL_PEGASUS = os.getenv("HF_MODEL_PEGASUS", "google/pegasus-xsum")
HF_MODEL_T5 = os.getenv("HF_MODEL_T5", "t5-small")

# ✅ New Inference Providers router endpoint
def _hf_url_for(model_id: str) -> str:
    return f"https://router.huggingface.co/hf-inference/models/{model_id}"

HEADERS = {"Authorization": f"Bearer {HF_API_TOKEN}"}

# ---------------------------
# Summarizers
# ---------------------------
def _hf_summarize(model_id: str, text: str, min_len: int = 50, max_len: int = 200, timeout: int = 60) -> str:
    payload = {
        "inputs": text,
        "parameters": {"min_length": min_len, "max_length": max_len}
    }
    resp = requests.post(_hf_url_for(model_id), headers=HEADERS, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    # Typical HF summarization returns [{"summary_text": "..."}]
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return (data[0].get("summary_text") or "").strip()
    if isinstance(data, dict) and "error" in data:
        raise RuntimeError(f"Hugging Face API error: {data.get('error')}")
    return (str(data) or "").strip()

def _split_sentences(text: str):
    if not _TEXTRANK_AVAILABLE:
        return [text.strip()] if text.strip() else []
    # lightweight splitter with fallbacks
    S_RE = re.compile(r'(?<=[.?!])\s+(?=[A-Z0-9])')
    sents = [s.strip() for s in S_RE.split(text.strip()) if s.strip()]
    if len(sents) <= 1:
        sents = [t.strip() for t in re.split(r'[.\n]', text) if t.strip()]
    return sents

def summarize_textrank(text: str, max_sentences: int = 5) -> str:
    if not _TEXTRANK_AVAILABLE:
        raise RuntimeError("TextRank not available: install 'networkx' and 'scikit-learn'.")
    sents = _split_sentences(text)
    if not sents:
        return ""
    if len(sents) <= max_sentences:
        return " ".join(sents)

    vect = TfidfVectorizer(min_df=1, stop_words="english")
    X = vect.fit_transform(sents)
    sim = cosine_similarity(X)
    # zero out diagonal
    for i in range(sim.shape[0]):
        sim[i, i] = 0.0

    g = nx.from_numpy_array(sim)
    scores = nx.pagerank(g, max_iter=200, tol=1e-6)
    ranked = sorted(((scores[i], i) for i in range(len(sents))), reverse=True)
    top_idx = sorted([i for _, i in ranked[:max_sentences]])  # keep original order
    return " ".join(sents[i] for i in top_idx)

# Map algo -> (callable, default_model or None)
ALGO_MAP = {
    "bart":     (lambda txt: _hf_summarize(HF_MODEL_BART, txt), HF_MODEL_BART),
    "pegasus":  (lambda txt: _hf_summarize(HF_MODEL_PEGASUS, txt), HF_MODEL_PEGASUS),
    "t5":       (lambda txt: _hf_summarize(HF_MODEL_T5, txt), HF_MODEL_T5),
    "textrank": (summarize_textrank, None),
}

# ---------------------------
# Routes (kept from your structure)
# ---------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/form")
def form():
    return render_template("form.html")

@app.route("/result")
def result():
    return render_template("result.html")

# Health route
@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "algorithms": list(ALGO_MAP.keys()),
        "models": {
            "bart": HF_MODEL_BART,
            "pegasus": HF_MODEL_PEGASUS,
            "t5": HF_MODEL_T5
        },
        "textrank_available": _TEXTRANK_AVAILABLE,
        "hf_endpoint_template": "https://router.huggingface.co/hf-inference/models/{model_id}",
        "requests_so_far": len(REQUESTS),
        "errors": ERRORS
    })

# Main API (choose algorithm via JSON)
@app.route("/api/summarize", methods=["POST"])
def api_summarize():
    data = request.get_json() or {}
    user_text = (data.get("text") or "").strip()
    algo = (data.get("algo") or "bart").lower()
    # Optional: allow overriding the HF model_id when using an HF algo
    model_override = (data.get("model") or "").strip()

    if not user_text:
        _record(algo, "", "", 0.0, error=True)
        return jsonify({"error": "No input text provided."}), 400

    if algo not in ALGO_MAP:
        return jsonify({"error": f"Unknown algo '{algo}'", "allowed": list(ALGO_MAP.keys())}), 400

    fn, default_model = ALGO_MAP[algo]

    try:
        t0 = time.perf_counter()
        if model_override and default_model is not None:
            # call HF with the provided model id
            summary = _hf_summarize(model_override, user_text)
            used_model = model_override
        else:
            summary = fn(user_text)
            used_model = default_model
        dt = time.perf_counter() - t0

        _record(algo, user_text, summary, dt, error=False)
        return jsonify({
            "algo": algo,
            "model": used_model,
            "summary": summary,
            "latency_s": round(dt, 4),
            "input_chars": len(user_text),
            "summary_chars": len(summary),
            "compression_ratio": round(len(summary)/len(user_text), 4) if user_text else None
        })
    except requests.HTTPError as e:
        _record(algo, user_text, "", 0.0, error=True)
        return jsonify({"algo": algo, "error": f"Hugging Face HTTP error: {e}"}), 502
    except Exception as e:
        _record(algo, user_text, "", 0.0, error=True)
        return jsonify({"algo": algo, "error": str(e)}), 500

# Metrics (keeps your original fields and adds per-algo breakdown)
@app.route("/metrics")
def metrics():
    with _METRICS_LOCK:
        reqs = list(REQUESTS)
        total = len(reqs)
        errors = ERRORS
        ok_lat = [r["latency_s"] for r in reqs if not r["error"]]
        ratios = [r["compression_ratio"] for r in reqs if r.get("compression_ratio") is not None]

        per_algo = {}
        for algo, m in PERF.items():
            lat = list(m["latencies"])
            comp = list(m["compression"])
            per_algo[algo] = {
                "total": m["total"],
                "errors": m["errors"],
                "error_rate": round(m["errors"]/m["total"], 4) if m["total"] else 0.0,
                "latency_avg_s": round(mean(lat), 4) if lat else None,
                "latency_p95_s": round(_p(lat, 95), 4) if lat else None,
                "latency_p99_s": round(_p(lat, 99), 4) if lat else None,
                "compression_avg": round(mean(comp), 4) if comp else None,
                "bytes_in_total": m["bytes_in"],
                "bytes_out_total": m["bytes_out"],
                "last_10": list(m["last_10"]),
            }

        summary = {
            # original-style rollups
            "total_requests": total,
            "errors": errors,
            "error_rate": round(errors / total, 4) if total else 0.0,
            "latency_avg_s": round(mean(ok_lat), 4) if ok_lat else None,
            "latency_p95_s": round(_p(ok_lat, 95), 4) if ok_lat else None,
            "latency_p99_s": round(_p(ok_lat, 99), 4) if ok_lat else None,
            "compression_avg": round(mean(ratios), 4) if ratios else None,
            "bytes_in_total": BYTES_IN,
            "bytes_out_total": BYTES_OUT,
            "last_request": reqs[-1] if reqs else None,
            "last_10": reqs[-10:] if total else [],
            # extended breakdown
            "per_algo": per_algo
        }
    return jsonify(summary)

# ---------------------------
# Entrypoint
# ---------------------------
if __name__ == "__main__":
    # print routes to help debug 404s
    print(app.url_map)
    app.run(debug=True)
