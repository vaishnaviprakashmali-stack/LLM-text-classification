# eval/run.py
import json
import requests
from collections import defaultdict, Counter
import argparse
import os
import time

API_URL = "http://127.0.0.1:8000/classify"
DATA_PATH = "eval/dataset.jsonl"
RESULTS_PATH = "eval/results.jsonl"

def load_dataset(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(json.loads(line))
    return examples

def call_api(text, mode="zero", timeout=30):
    payload = {"text": text, "mode": mode}
    try:
        r = requests.post(API_URL, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def safe_label(val):
    if val is None:
        return "unknown"
    v = str(val).lower()
    # normalize synonyms if necessary
    if v in ("toxic", "spam", "safe"):
        return v
    # try to extract maybe from JSON with 'class' or 'label'
    if "toxic" in v:
        return "toxic"
    if "spam" in v:
        return "spam"
    if "safe" in v:
        return "safe"
    return "unknown"

def compute_metrics(items, labels):
    # items: list of predicted labels
    # labels: list of ground truth
    classes = sorted(set(labels) | set(items))
    # confusion matrix counts[class_true][class_pred]
    conf = {t: Counter() for t in classes}
    for t, p in zip(labels, items):
        conf[t][p] += 1

    per_class = {}
    for c in classes:
        tp = conf[c].get(c, 0)
        fp = sum(conf[t].get(c, 0) for t in classes if t != c)
        fn = sum(conf[c].get(p, 0) for p in classes if p != c)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = sum(conf[c].values())
        per_class[c] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn
        }

    total = sum(len(labels) for _ in [0])  # just len
    accuracy = sum(1 for a, b in zip(labels, items) if a == b) / len(labels)

    macro_precision = sum(per_class[c]["precision"] for c in per_class) / len(per_class)
    macro_recall = sum(per_class[c]["recall"] for c in per_class) / len(per_class)
    macro_f1 = sum(per_class[c]["f1"] for c in per_class) / len(per_class)

    return {
        "accuracy": accuracy,
        "per_class": per_class,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "confusion": {k: dict(v) for k, v in conf.items()}
    }

def main(args):
    dataset = load_dataset(DATA_PATH)
    print(f"Loaded {len(dataset)} examples from {DATA_PATH}")

    predictions = []
    results_out = []

    for i, ex in enumerate(dataset, 1):
        text = ex["text"]
        true = ex.get("label", "unknown")
        if args.delay:
            time.sleep(args.delay)
        resp = call_api(text, mode=args.mode, timeout=args.timeout)
        if "error" in resp:
            pred = "unknown"
            raw = resp
        else:
            # assume response shape: { "class_": "...", "confidence": 0.9, "raw_response": "...", ... }
            # adapt to your server output keys if different
            if "class_" in resp:
                pred = safe_label(resp["class_"])
            elif "class" in resp:
                pred = safe_label(resp["class"])
            else:
                # try raw_response parse
                raw_text = resp.get("raw_response") or json.dumps(resp)
                # try to find "class" field in raw text
                if '"class"' in raw_text:
                    try:
                        j = json.loads(raw_text)
                        pred = safe_label(j.get("class"))
                    except Exception:
                        pred = "unknown"
                else:
                    pred = "unknown"
            raw = resp

        predictions.append(pred)
        results_out.append({
            "text": text,
            "true": true,
            "pred": pred,
            "raw": raw
        })
        print(f"[{i}/{len(dataset)}] true={true} pred={pred}")

    metrics = compute_metrics(predictions, [ex["label"] for ex in dataset])
    # write results
    os.makedirs("eval", exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        for r in results_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open("eval/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # print summary
    print("\n=== Summary ===")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Macro Precision: {metrics['macro_precision']:.3f}")
    print(f"Macro Recall: {metrics['macro_recall']:.3f}")
    print(f"Macro F1: {metrics['macro_f1']:.3f}")
    print("\nPer-class:")
    for c, v in metrics["per_class"].items():
        print(f"  {c}: P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} (support={v['support']})")
    print(f"\nDetailed results written to {RESULTS_PATH} and eval/metrics.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="zero", help="mode to send to /classify: zero or few")
    parser.add_argument("--timeout", type=int, default=30, help="HTTP timeout seconds")
    parser.add_argument("--delay", type=float, default=0.0, help="delay between requests (seconds)")
    args = parser.parse_args()
    main(args)
