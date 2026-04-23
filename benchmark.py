import time
import json
import argparse
import threading
import requests
import numpy as np
from datasets import load_dataset

URL = "http://localhost:8000/classify"

# 加载 AG News 测试集
print("loading dataset...")
ds = load_dataset("pietrolesci/agnews", split="test[:200]")
texts = ds["text"]
labels = ds["labels"]  # 0=World, 1=Sports, 2=Business, 3=Sci/Tech
label_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}

results = []
lock = threading.Lock()

def send_request(text, true_label):
    try:
        t0 = time.time()
        resp = requests.post(URL, json={"text": text}, timeout=60)
        total = time.time() - t0
        data = resp.json()
        with lock:
            results.append({
                "latency": data["latency_s"],
                "total_time": round(total, 4),
                "label": data["label"],
                "true_label": label_map[true_label],
                "correct": data["label"].strip() == label_map[true_label]
            })
    except Exception as e:
        with lock:
            results.append({"error": str(e)})

def run_benchmark(concurrency, n_requests=50):
    global results
    results = []
    subset_texts = texts[:n_requests]
    subset_labels = labels[:n_requests]

    print(f"\n concurrency={concurrency}, n_requests={n_requests}")
    threads = []
    t_start = time.time()

    for i in range(n_requests):
        t = threading.Thread(target=send_request, args=(subset_texts[i], subset_labels[i]))
        threads.append(t)

    # 按并发数分批发
    for i in range(0, n_requests, concurrency):
        batch = threads[i:i+concurrency]
        for t in batch:
            t.start()
        for t in batch:
            t.join()

    total_time = time.time() - t_start
    ok = [r for r in results if "error" not in r]
    latencies = [r["latency"] for r in ok]
    correct = sum(1 for r in ok if r["correct"])

    print(f"  completed: {len(ok)}/{n_requests}")
    print(f"  throughput: {len(ok)/total_time:.2f} req/s")
    print(f"  latency avg: {np.mean(latencies):.3f}s")
    print(f"  latency p50: {np.percentile(latencies, 50):.3f}s")
    print(f"  latency p95: {np.percentile(latencies, 95):.3f}s")
    print(f"  latency p99: {np.percentile(latencies, 99):.3f}s")
    print(f"  accuracy: {correct/len(ok)*100:.1f}%")

    return {
        "concurrency": concurrency,
        "n_requests": n_requests,
        "throughput": round(len(ok)/total_time, 4),
        "latency_avg": round(np.mean(latencies), 4),
        "latency_p50": round(np.percentile(latencies, 50), 4),
        "latency_p95": round(np.percentile(latencies, 95), 4),
        "latency_p99": round(np.percentile(latencies, 99), 4),
        "accuracy": round(correct/len(ok)*100, 2)
    }

if __name__ == "__main__":
    pip_check = __import__("subprocess").run(["pip3", "install", "-q", "datasets", "numpy"], capture_output=True)
    
    all_results = []
    for c in [1, 2, 4, 8]:
        r = run_benchmark(concurrency=c, n_requests=50)
        all_results.append(r)

    with open("benchmark_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nresults saved to benchmark_results.json")
