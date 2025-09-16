from collections import Counter, deque
import threading

lock = threading.Lock()
metrics = {
    "total_requests": 0,
    "class_counter": Counter(),
    "latencies_ms": deque(maxlen=10000),
}

def record_metrics(label, latency):
    with lock:
        metrics["total_requests"] += 1
        metrics["class_counter"][label] += 1
        metrics["latencies_ms"].append(latency)
