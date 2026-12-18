# aimlkit.py — Personal AI/ML Toolkit

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

One unified Python AI/ML toolkit growing step by step through a 99-day AIML engineering ladder: **Days 9–19 (Foundations)**, followed by **Days 21–40 (Machine Learning)**, **Days 41–70 (Deep Learning)**, and **Days 71–99 (Applied AI Systems)**. Every kit is self-contained, CLI-ready, documented, and verified with a known-answer self-test.

---

## Kits (Days 9–19)

| Kit | Day | What It Does | Tech | Status |
| :--- | :---: | :--- | :--- | :---: |
| **`csvkit`** | 9 | ML-readiness audit, 0–100 score, auto-fix & stratified 80/20 split | `pandas`, `numpy` | ✅ Verified (`69/D` → `95/A`, `38x7`, `30/8`) |
| **`plotforge`** | 10 | Auto column typing, chart recommender & 150 DPI dashboard grid | `pandas`, `matplotlib` | ✅ Verified (`17` recs, `r=0.95`, dashboard PNG) |
| **`numkit`** | 11 | 10M sum-of-squares benchmark, CSV matrix algebra & image-as-array | `numpy`, `Pillow` | ✅ Verified (`9.9x` speedup, exact `det=5`, `(80,100,3)`) |
| **`scrapekit`** | 12 | Polite scraper with `robots.txt` check, backoff retries & HTML tables | `requests`, `bs4`, `pandas` | ✅ Verified (3x3 HTML→CSV exact, `Example Domain`) |
| **`apikit`** | 13 | Reusable GET client with SHA-256 disk cache, retries & env-var auth | `requests`, `hashlib` | ✅ Verified (`prasadkumar13` cached `0.14ms`, `20.4°C`) |
| **`sqlkit`** | 14 | Import CSVs to SQLite, run SQL, preset stats, history & CSV export | `sqlite3`, `pandas` | ✅ Verified (`36` rows, `AVG(marks)` `76.5/71.5/66.5`) |
| **`textkit`** | 15 | Stopword removal, top-20 frequencies, Flesch readability & sentiment | Python stdlib, `pandas` | ✅ Verified (`cat x2`, `pos=1.0`, `neg=-1.0`) |
| **`imgkit`** | 16 | CV transforms, binary threshold, NumPy Sobel edges & batch folder mode | `Pillow`, `numpy` | ✅ Verified (`L (100,80)`, `{0,255}`, `(50,40)`) |
| **`statkit`** | 17 | Descriptive stats, IQR outliers, skewness, correlation & plain English | `numpy`, `pandas` | ✅ Verified (`mean=5.0, std=2.0`, `r=0.9534`) |
| **`probkit`** | 18 | Coin/dice convergence, Birthday Paradox, Monty Hall, Bayes & chart PNG | `numpy`, `matplotlib` | ✅ Verified (`66.37%` switch, `16.67%` Bayes) |
| **`vectorkit`** | 19 | Vector math, TF-IDF semantic search & 2D PCA embedding plot | `scikit-learn`, `numpy`, `matplotlib` | ✅ Verified (`0.0`/`1.0`, `"cat on mat"` `0.6615`) |

---

## How to Run Each Kit

Run interactively or pass `--self-test` (for Days 11–19) using the project's virtual environment:

```powershell
# Day 9 — csvkit
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" csvkit\csvkit.py

# Day 10 — plotforge
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" plotforge\plotforge.py

# Day 11 — numkit
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" numkit\numkit.py --self-test

# Day 12 — scrapekit
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" scrapekit\scrapekit.py --self-test

# Day 13 — apikit
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" apikit\apikit.py --self-test

# Day 14 — sqlkit
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" sqlkit\sqlkit.py --self-test

# Day 15 — textkit
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" textkit\textkit.py --self-test

# Day 16 — imgkit
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" imgkit\imgkit.py --self-test

# Day 17 — statkit
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" statkit\statkit.py --self-test

# Day 18 — probkit
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" probkit\probkit.py --self-test

# Day 19 — vectorkit
& "E:\PYTHON_ENVIRONMENT\venv\Scripts\python.exe" vectorkit\vectorkit.py --self-test
```

*(Omit `--self-test` on Days 11–19 to launch each kit's interactive CLI menu.)*

---

## Project Structure

```text
aimlkit.py/
├── csvkit/          # Day 9  — csvkit.py + README.md
├── plotforge/       # Day 10 — plotforge.py + README.md
├── numkit/          # Day 11 — numkit.py + README.md
├── scrapekit/       # Day 12 — scrapekit.py + README.md
├── apikit/          # Day 13 — apikit.py + README.md
├── sqlkit/          # Day 14 — sqlkit.py + README.md
├── textkit/         # Day 15 — textkit.py + README.md
├── imgkit/          # Day 16 — imgkit.py + README.md
├── statkit/         # Day 17 — statkit.py + README.md
├── probkit/         # Day 18 — probkit.py + README.md
├── vectorkit/       # Day 19 — vectorkit.py + README.md
├── tests/           # Recreated CSV/HTML test fixtures + expected-results.md
├── .gitignore
└── README.md
```

---

## Roadmap

- **Days 9–19 — Foundations ✅:** Data auditing, plotting, NumPy, scraping, APIs, SQLite, NLP, CV preprocessing, statistics, probability, and vector search.
- **Days 21–40 — Classical Machine Learning (Next):** Regression, classification pipelines, cross-validation, feature engineering, clustering, and ensembles.
- **Days 41–70 — Deep Learning:** PyTorch autograd, MLP/CNN/RNN architectures, training loops, and transfer learning.
- **Days 71–99 — Applied AI:** RAG search, LLM tool integrations, RL agents, and end-to-end deployable systems.

---

## Author

**Prasad Kumar Pradhan** — CSE (AI & ML), GITA Autonomous College, Bhubaneswar  
- GitHub: [@prasadkumar13](https://github.com/prasadkumar13)  
- LinkedIn: [linkedin.com/in/prasad-kumar-b47bb7378](https://www.linkedin.com/in/prasad-kumar-b47bb7378)
