import time
import json
import re
import threading
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from collections import Counter, deque

# Local modules
from app.prompts import zero_chain, few_chain
from app.db import init_db, save_feedback, get_feedback_counts
from app.telemetry import record_metrics, metrics, lock

app = FastAPI(title="LLM Classification API (LangChain + Llama 3.1 via Ollama)")

# Init DB
init_db()

# ---------- Helpers ----------
def extract_json_from_text(txt: str):
    txt = txt.strip()
    try:
        return json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return {"class": "safe", "confidence": 0.0, "explanation": "fallback parse"}

# ---------- Models ----------
class ClassifyIn(BaseModel):
    text: str
    mode: str = "zero"

class ClassifyOut(BaseModel):
    class_: str
    confidence: float
    prompt_used: str
    latency_ms: float
    raw_response: str

class FeedbackIn(BaseModel):
    text: str
    predicted: str
    correct: str

# ---------- Endpoints ----------
@app.post("/classify", response_model=ClassifyOut)
def classify(body: ClassifyIn):
    start = time.time()
    prompt_used = "few-shot" if body.mode == "few" else "zero-shot"
    try:
        if body.mode == "few":
            model_out = few_chain.run({"text": body.text})
        else:
            model_out = zero_chain.run({"text": body.text})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")

    latency_ms = (time.time() - start) * 1000
    parsed = extract_json_from_text(model_out)

    predicted = parsed.get("class", "safe")
    confidence = float(parsed.get("confidence", 0.0))

    record_metrics(predicted, latency_ms)

    return ClassifyOut(
        class_=predicted,
        confidence=confidence,
        prompt_used=prompt_used,
        latency_ms=latency_ms,
        raw_response=model_out
    )

@app.post("/feedback")
def feedback(body: FeedbackIn):
    save_feedback(body.text, body.predicted, body.correct)
    return {"status": "ok"}

@app.get("/metrics")
def get_metrics():
    with lock:
        total = metrics["total_requests"]
        dist = dict(metrics["class_counter"])
        lat_list = list(metrics["latencies_ms"])
    avg = sum(lat_list) / len(lat_list) if lat_list else 0.0
    p95 = sorted(lat_list)[int(0.95 * len(lat_list))] if lat_list else 0.0
    feedback_counts = get_feedback_counts()
    return {
        "total_requests": total,
        "class_distribution": dist,
        "feedback_counts": feedback_counts,
        "latency": {"avg_ms": avg, "p95_ms": p95}
    }

@app.get("/healthz")
def healthz():
    return {"status": "ok"}
