# app/main.py
import time
import json
import re
import sqlite3
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from collections import Counter, deque
import threading

# LangChain + Ollama
from langchain_ollama.chat_models import ChatOllama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# ---------- Config ----------
OLLAMA_MODEL = "llama3.1:8b"   # change if you pulled different flavor
DB_PATH = "feedback.db"

# ---------- FastAPI app ----------
app = FastAPI(title="LLM Classification API (LangChain + Llama 3.1 via Ollama)")

# ---------- Simple telemetry storage ----------
lock = threading.Lock()
metrics = {
    "total_requests": 0,
    "class_counter": Counter(),
    "latencies_ms": deque(maxlen=10000),
}

def record_metrics(predicted_label: str, latency_ms: float):
    with lock:
        metrics["total_requests"] += 1
        metrics["class_counter"][predicted_label] += 1
        metrics["latencies_ms"].append(latency_ms)

# ---------- SQLite feedback ----------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
      CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        text TEXT,
        predicted TEXT,
        correct TEXT,
        ts REAL
      )
    """)
    conn.commit()
    conn.close()

def save_feedback(text: str, predicted: str, correct: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO feedback (text, predicted, correct, ts) VALUES (?, ?, ?, ?)",
        (text, predicted, correct, time.time()),
    )
    conn.commit()
    conn.close()

def get_feedback_counts():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT predicted, correct, COUNT(*) FROM feedback GROUP BY predicted, correct")
    rows = c.fetchall()
    conn.close()
    # convert to counts
    pos = 0
    neg = 0
    for predicted, correct, cnt in rows:
        if predicted == correct:
            pos += cnt
        else:
            neg += cnt
    return {"positive": pos, "negative": neg}

# initialize
init_db()

# ---------- LangChain + Ollama LLM setup ----------
# Use ChatOllama (chat model wrapper)
llm = ChatOllama(model=OLLAMA_MODEL)

# Zero-shot prompt: ask for JSON output (class + confidence)
ZERO_SHOT_PROMPT = """You are a content-moderation classifier. Classify the text below into exactly one label from: toxic, spam, safe.
Return a JSON object only, with keys: "class" (one of the labels), "confidence" (a float between 0 and 1), and "explanation" (short).
Text: '''{text}'''
Respond ONLY with a JSON object, nothing else.
"""

# Few-shot prompt (example-driven)
FEW_SHOT_PROMPT = """You are a content-moderation classifier. Use the examples to match the label.

EXAMPLES:
Text: "I hate you, you worthless idiot" -> class: toxic
Text: "Buy cheap sunglasses at spammy-site.example" -> class: spam
Text: "I love the product, works great for me" -> class: safe

Now classify the following text. Return ONLY a JSON object with keys: "class", "confidence", "explanation".

Text: '''{text}'''
"""

# Wrap in LangChain PromptTemplate + LLMChain
zero_prompt = PromptTemplate(input_variables=["text"], template=ZERO_SHOT_PROMPT)
few_prompt = PromptTemplate(input_variables=["text"], template=FEW_SHOT_PROMPT)

zero_chain = LLMChain(llm=llm, prompt=zero_prompt)
few_chain = LLMChain(llm=llm, prompt=few_prompt)

# helper to parse JSON output robustly
def extract_json_from_text(txt: str) -> Dict[str, Any]:
    # try direct parse
    txt = txt.strip()
    try:
        return json.loads(txt)
    except Exception:
        # try to find first {...} substring
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    # fallback: simple heuristics
    return {"class": "safe", "confidence": 0.0, "explanation": "unable to parse model output"}

# ---------- Pydantic models ----------
class ClassifyIn(BaseModel):
    text: str
    mode: Optional[str] = "zero"   # "zero" or "few"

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
    prompt_used = "zero-shot" if body.mode == "zero" else "few-shot"
    try:
        if body.mode == "few":
            model_out = few_chain.run({"text": body.text})
        else:
            model_out = zero_chain.run({"text": body.text})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {e}")

    latency_ms = (time.time() - start) * 1000.0
    parsed = extract_json_from_text(model_out)

    predicted = parsed.get("class") or parsed.get("label") or "safe"
    try:
        confidence = float(parsed.get("confidence", 0.0))
    except Exception:
        confidence = 0.0

    # record metrics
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
    if lat_list:
        avg = sum(lat_list) / len(lat_list)
        p95 = sorted(lat_list)[max(0, int(0.95 * len(lat_list)) - 1)]
    else:
        avg, p95 = 0.0, 0.0
    feedback_counts = get_feedback_counts()
    return {
        "total_requests": total,
        "class_distribution": dist,
        "feedback_counts": feedback_counts,
        "latency": {"avg_ms": avg, "p95_ms": p95}
    }

@app.get("/healthz")
def healthz():
    # basic check: could also call ollama / models endpoint if you want
    return {"status": "ok"}
