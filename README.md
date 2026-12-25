# InsightAI Platform — Arabic Aspect-Based Sentiment Analysis (ABSA)

[![CI](https://github.com/mohmamed-elashri/InsightAI-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/mohmamed-elashri/InsightAI-Platform/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**InsightAI** is a bilingual (Arabic RTL / English LTR) Aspect-Based Sentiment Analysis platform built for real-world Arabic and Egyptian dialectal customer feedback. Unlike document-level sentiment classifiers that collapse mixed reviews into a single score, InsightAI extracts **every mentioned aspect** (`food`, `service`, `price`, `cleanliness`, `delivery`, `ambiance`, `app_experience`, `general`, `none`) and assigns an **independent polarity** (`positive`, `negative`, `neutral`) with span-level evidence.

> **Portfolio Release Notice:** Proprietary customer review datasets, fine-tuned `.pt` checkpoints, and learned `.npz` n-gram artifacts are intentionally excluded from this public repository for privacy and licensing compliance. Out of the box, the server automatically runs in **Demo Mode** (Arabic normalization + clause-level aspect & negation engine) so you can launch the full dashboard and API immediately without downloading gigabytes of weights.

---

## Live Demo

![InsightAI Bilingual Dashboard Demo](assets/insightai-demo.gif)

🎥 **[Watch / Download Full 720p HD Demo Video (MP4)](assets/insightai-demo.mp4)** — demonstrates Arabic RTL mixed-sentiment analysis with span-level evidence, 6-review batch comparison across 4 pipelines, interactive aspect-bar filtering, and live English LTR switching.

---

## Key Capabilities

- **Mixed-Sentiment & Negation Handling:** Separates contrasting clauses (e.g., *"الأكل كان تحفة بس الخدمة بطيئة جدا"* → `food: positive`, `service: negative`) and resolves Egyptian/MSA negation windows (`مش`, `مو`, `غير`, `مفيش`).
- **Four-Stage Modeling Progression:**
  1. **Base Encoders (`MARBERT` & `CAMeLBERT-Mix`)** — Dual-head `[CLS]` + mean-pooled transformer with 9 per-aspect sentiment heads.
  2. **InsightAI (Calibrated Decoder)** — Text-only probability thresholding and top-margin decoding (`threshold=0.65`, `margin=0.15`) that cut spurious aspect predictions by **63%**.
  3. **InsightAI Pro (Hybrid Pipeline)** — Blends MARBERT aspect scores with character n-gram TF-IDF logistic regression priors plus deterministic clause-level evidence extraction.
  4. **InsightAI Lab & CUDA (Fine-Tuned Attention)** — Adds aspect-specific token attention (`TwoStage`) with partial CPU fine-tuning (`Lab`) and full 12-block BF16 CUDA fine-tuning (`GPU`), reaching **79.76% Joint Micro-F1** and **97/155 exact matches** on the internal comparison split.
- **Bilingual Analytics Dashboard (`dashboard.html`):** Zero-dependency RTL/LTR UI supporting single-review analysis, batch CSV/XLSX upload (up to 500 rows), side-by-side model disagreement auditing, irony/question review flags, Egyptian dialect challenge explorer, and CSV/JSON/PDF export.
- **Production-Ready API & Containerization:** FastAPI backend with `/health`, `/analyze`, `/import`, `/metrics`, `/evaluation`, interactive OpenAPI `/docs`, and Docker support.

---

## System Architecture

```mermaid
flowchart TD
    A["Arabic Review Text / CSV / XLSX"] --> B["cleaning.py<br/>Arabic Normalization, Elongation & Emoji Tokens"]
    B --> C{"Checkpoint Available?"}
    C -- "Full Mode (.pt loaded)" --> D["MARBERT / CAMeLBERT-Mix<br/>Joint Aspect + 9 Sentiment Heads"]
    D --> E["Hybrid Scoring<br/>Transformer + Char N-Gram Prior"]
    E --> F["calibrate.py<br/>Threshold + Margin Decoding"]
    F --> G["clauses.py<br/>Clause Split & Evidence Spans"]
    C -- "Demo Mode (No .pt)" --> G
    G --> H["FastAPI (/analyze, /lab, /gpu-predict)<br/>+ Bilingual Dashboard UI"]
```

---

## Benchmark Progression

All metrics measure **Joint Micro-F1** over exact `(review, aspect, sentiment)` tuples and **Exact Match** (all aspects and sentiments predicted with zero extras or misses).

### Internal Comparison Split (155 held-out validation reviews)

| Pipeline | Joint Micro-F1 | Precision | Recall | Exact Match | Extra Aspects |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original MARBERT API | 51.79% | 42.56% | 66.14% | — | 159 |
| InsightAI (Calibrated MARBERT) | 74.37% | 72.01% | 76.89% | — | 59 |
| InsightAI Pro (Hybrid + Clauses) | 76.17% | 77.92% | 74.50% | 85 / 155 (54.8%) | 35 |
| InsightAI Lab (Block-12 + Token Attention) | 78.78% | **80.75%** | 76.89% | 95 / 155 (61.3%) | **28** |
| **InsightAI GPU (Full 12-Block BF16 CUDA)** | **79.76%** | 80.24% | **79.28%** | **97 / 155 (62.6%)** | 34 |

### Synthetic Stress Tests (Zero-Overlap Egyptian Dialect, Negation, Sarcasm & Neutral Questions)

| Benchmark | InsightAI Pro F1 | InsightAI Lab F1 | InsightAI GPU F1 |
| --- | ---: | ---: | ---: |
| New Synthetic Suite (`fresh.csv`, n=40) | 45.71% | 57.14% | **57.89%** |
| Egyptian Challenge (`challenge.csv`, n=42) | 55.65% | 53.21% | **56.14%** |

> **Methodology Transparency:** The 155-row internal comparison split is a deterministic holdout from the original validation corpus (after deduplication and leakage filtering against training text) and was used across iterative development rather than as a blind external test. Synthetic suites (`fresh.csv`, `challenge.csv`) are included in this repo for reproducible inspection; their labels are author-proposed and not independently annotated. See [LAB.md](LAB.md) and [GPU.md](GPU.md) for full experimental notes.

---

## Quick Start

### 1. Run Immediately in Demo Mode (No GPU / No Weights Required)

```bash
git clone https://github.com/mohmamed-elashri/InsightAI-Platform.git
cd InsightAI-Platform
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8767
```

Open **http://127.0.0.1:8767** in your browser and click **Try 6 reviews** (or **جرّب ٦ تعليقات**).

Verify the server health and active mode:

```bash
curl http://127.0.0.1:8767/health
# {"status":"ok","mode":"demo","available_checkpoints":[]}
```

### 2. Run in Full Transformer Mode (With Local Checkpoints)

Place your fine-tuned checkpoints under `checkpoints/`:
- `checkpoints/MARBERT_best.pt`
- `checkpoints/CAMeLBERT-Mix_best.pt`
- *(Optional)* `polarity.npz` and `topics.npz` in the repository root for hybrid n-gram priors

Restart `uvicorn app:app --host 127.0.0.1 --port 8767`. `/health` will automatically report `"mode": "full"`.

### 3. Docker

```bash
docker build -t insightai .
docker run --rm -p 127.0.0.1:8767:8767 insightai
```

### 4. Run Tests

```bash
python -m unittest discover -s tests -v
```

---

## API Reference

Interactive Swagger documentation is available at `/docs`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Bilingual Arabic/English Analytics Dashboard |
| `GET` | `/health` | Service status, active mode (`demo` or `full`), and loaded checkpoints |
| `POST` | `/analyze` | Batch ABSA inference (`hybrid`, `audit`, `optimized`, `compare`, `MARBERT`, `CAMeLBERT-Mix`, `both`) |
| `POST` | `/import` | Parse uploaded CSV or XLSX file (up to 500 rows, 3 MB max) |
| `GET` | `/sample` | Download the 6-row `sample.csv` template |
| `GET` | `/metrics` | Validation metadata for fine-tuned encoders |
| `GET` | `/evaluation` | Calibrated vs. original MARBERT internal comparison report |

Example request:

```bash
curl -X POST http://127.0.0.1:8767/analyze \
  -H "Content-Type: application/json" \
  -d '{"model":"hybrid","reviews":[{"text":"الأكل كان تحفة بس الخدمة بطيئة جدا","rating":3}]}'
```

---

## Repository Structure

```text
InsightAI-Platform/
├── app.py                   # FastAPI production server (Demo & Full Transformer modes)
├── lab_server.py            # InsightAI Lab API server (partial fine-tuning comparison)
├── gpu_server.py            # InsightAI CUDA API server (full 12-block GPU comparison)
├── model.py                 # Dual-head ABSAModel & masked ABSALoss (PyTorch)
├── cleaning.py              # Arabic normalization, dialect cleanup & emoji polarity tokens
├── inference.py             # Batched single-model & ensemble inference engine
├── calibrate.py             # Threshold + top-margin multi-label decoder & F1 scorer
├── clauses.py               # Clause splitter, negation cues, n-gram scorer & demo engine
├── dialect.py               # Experimental Egyptian dialect expression matcher
├── train_lab.py             # Partial fine-tuning (block 12 + aspect token attention)
├── train_cuda.py            # Full 12-block BF16 CUDA fine-tuning pipeline
├── train_polarity.py        # Character n-gram binary polarity classifier trainer
├── train_topics.py          # Character n-gram 9-aspect topic prior trainer
├── dashboard.html           # Bilingual RTL/LTR interactive dashboard UI
├── sample.csv               # 6 synthetic demo reviews
├── fresh.csv                # 40 synthetic evaluation reviews
├── challenge.csv            # 42 synthetic Egyptian dialect stress-test reviews
├── checkpoints/             # Checkpoint metadata JSONs (binary .pt weights excluded)
├── benchmarks/              # Saved CUDA evaluation metrics & training history JSONs
├── tests/                   # Automated unit & FastAPI endpoint tests
├── Dockerfile               # CPU container image
└── .github/workflows/ci.yml # GitHub Actions CI pipeline
```

---

## Privacy & Data Governance

- **No customer data included:** Original customer review spreadsheets (`train_fixed.xlsx`, `validation_fixed.xlsx`, `unlabeled_fixed.xlsx`) are never committed.
- **No model weights or private caches:** `.pt` checkpoints, `.npz` learned n-gram arrays, and local virtual environments are git-ignored.
- **Configurable training data path:** Training scripts read `INSIGHTAI_DATA_DIR` (default: `data/`) instead of hardcoded machine paths.

## Contributors

- **Mohamed Elashri** ([@mohmamed-elashri](https://github.com/mohmamed-elashri)) — Architecture, hybrid/Lab/CUDA modeling pipelines, FastAPI serving & bilingual dashboard
- **Mohamed Awad Moneer Awad** ([@MohamedAwadMoneer](https://github.com/MohamedAwadMoneer)) — Initial version & early prototyping

## License

Released under the [MIT License](LICENSE).
