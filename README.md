# Baseline: HuggingFace + PyTorch (BF16)

This is the baseline inference service for the project "Benchmarking and Optimizing LLM Inference Frameworks for Text Classification in the Cloud".

**Owner:** Haotian Lei (hl3945)

---

## Overview

A REST API inference service built with HuggingFace Transformers and PyTorch, serving Mistral-7B-Instruct-v0.3 in BF16 precision on a single NVIDIA L4 GPU. This baseline uses standard single-request inference with no batching optimizations, serving as the performance reference point for all other optimized configurations.

---

## Setup

**Hardware:** GCP g2-standard-4, NVIDIA L4 (24GB VRAM), us-east4-c

**Environment:**
- Python 3.10
- PyTorch 2.11 + CUDA 13.0
- Transformers 5.6.1
- FastAPI + Uvicorn

**Install dependencies:**
```bash
pip3 install torch transformers accelerate fastapi uvicorn huggingface_hub datasets numpy
```

**Download model:**
```bash
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='mistralai/Mistral-7B-Instruct-v0.3', local_dir='/home/hl3945/mistral-7b')
"
```

---

## Running the Service

```bash
python3 -m uvicorn server:app --host 0.0.0.0 --port 8000
```

**Test:**
```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "Apple releases new iPhone with improved AI features"}'
```

Expected response:
```json
{"label": "Sci/Tech", "latency_s": 1.19}
```

---

## Running the Benchmark

```bash
python3 benchmark.py
```

Sends 50 requests per concurrency level (1, 2, 4, 8, 16) using AG News test set. Results saved to `benchmark_results.json`.

---

## Results

**Dataset:** AG News (pietrolesci/agnews), 200 test samples

**GPU Memory:** 14758 MiB used / 23034 MiB total (64% utilization)

| Concurrency | Throughput (req/s) | Latency Avg | p50 | p95 | p99 | Accuracy |
|-------------|-------------------|-------------|-----|-----|-----|----------|
| 1 | 4.18 | 0.234s | 0.144s | 0.339s | 0.615s | 76.0% |
| 2 | 4.22 | 0.429s | 0.288s | 0.681s | 0.756s | 76.0% |
| 4 | 4.02 | 0.862s | 0.599s | 1.380s | 1.386s | 76.0% |
| 8 | 2.90 | 2.390s | 1.669s | 3.687s | 3.705s | 76.0% |
| 16 | 3.00 | 4.422s | 3.079s | 6.972s | 6.993s | 76.0% |

**Key observations:**
- Throughput peaks at concurrency=2 (~4.22 req/s) and degrades under higher load
- Latency grows ~19x from concurrency 1 to 16, due to lack of continuous batching
- Classification accuracy remains stable at 76% across all concurrency levels
- HuggingFace standard inference processes requests sequentially, causing latency to accumulate under concurrent load
