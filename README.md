# aimlkit.py — Personal AI/ML Toolkit

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Kits](https://img.shields.io/badge/Kits-11%20verified-brightgreen)

One unified Python AI/ML toolkit growing step by step through a 99-day AIML engineering ladder: **Days 9–19 (Foundations)** ✅, followed by **Days 21–40 (Machine Learning)**, **Days 41–70 (Deep Learning)**, and **Days 71–99 (Applied AI Systems)**.

Every kit is self-contained, CLI-ready, documented, and verified with a known-answer self-test — real numbers, no placeholders. The idea: raw data in one end, clean, understood, visualized, model-ready data out the other — the daily workflow of data/ML jobs, in one repo.

---

## The Pipeline

The kits are designed to chain together:

```text
scrapekit  →  collect data from the web into CSV
csvkit     →  score the mess (0–100), auto-fix, train/test split
statkit    →  understand it: stats, outliers, correlations in plain English
plotforge  →  visualize it: auto-recommended charts + dashboard PNG
sqlkit     →  query it with SQL
(model)    →  train on the split csvkit prepared (Phase B, Days 21–40)
```

Plus standalone kits for text (`textkit`), images (`imgkit`), APIs (`apikit`), math (`numkit`, `probkit`), and semantic search (`vectorkit`).

---

## Kits (Days 9–19)

| Kit | Day | What It Does | Tech | Verified |
| :--- | :---: | :--- | :--- | :--- |
| **`csvkit`** | 9 | ML-readiness audit, 0–100 score, auto-fix & stratified 80/20 split | `pandas`, `numpy` | ✅ `69/D` → `95/A`, `38x7`, `30/8` split |
| **`plotforge`** | 10 | Auto column typing, chart recommender & dashboard grid | `pandas`, `matplotlib` | ✅ `17` recommendations, `r=0.95`, dashboard PNG |
| **`numkit`** | 11 | 10M sum-of-squares benchmark, matrix algebra & image-as-array | `numpy`, `Pillow` | ✅ exact sum both ways, `det=5`, eigenvalues `3.618/1.382`, shape `(80,100,3)` |
| **`scrapekit`** | 12 | Polite scraper: `robots.txt` check, backoff retries, HTML tables → CSV | `requests`, `bs4`, `pandas` | ✅ 3x3 table→CSV exact, `Example Domain` |
| **`apikit`** | 13 | Reusable API client: disk cache, retries, env-var keys (never hardcoded) | `requests`, `hashlib` | ✅ GitHub login verified, 2nd call cached `0.14ms`, live weather |
| **`sqlkit`** | 14 | Import CSVs to SQLite, run SQL, preset stats, history & CSV export | `sqlite3`, `pandas` | ✅ `36` rows, `AVG(marks)` by city `76.5/71.5/66.5` |
| **`textkit`** | 15 | Cleaning, stopwords, top-20 frequencies, readability & sentiment | stdlib, `pandas` | ✅ top word `cat x2`, sentiment `+1.0 / -1.0` |
| **`imgkit`** | 16 | Resize/grayscale/threshold, NumPy Sobel edges & batch folder mode | `Pillow`, `numpy` | ✅ `L (100,80)`, threshold `{0,255}`, 50% → `(50,40)` |
| **`statkit`** | 17 | Descriptive stats, IQR outliers, skewness, correlation, plain-English summary | `numpy`, `pandas` | ✅ `mean=5.0, median=4.5, std=2.0`, strongest `r=0.9534` |
| **`probkit`** | 18 | Coin/dice convergence, Birthday Paradox, Monty Hall, Bayes calculator | `numpy`, `matplotlib` | ✅ Monty Hall switch `66.37%`, Bayes `16.67%` |
| **`vectorkit`** | 19 | Vector math, TF-IDF semantic search & 2D PCA embedding plot | `scikit-learn`, `numpy` | ✅ cosine `0.0/1.0`, top search hit correct |

Each kit folder has its own README with features, usage, and its known-answer test. Test fixtures and expected results live in [`tests/`](tests/).

---

## Quick Start

```bash
git clone https://github.com/prasadkumar13/aimlkit.py.git
cd aimlkit.py
pip install numpy pandas matplotlib scikit-learn requests beautifulsoup4 pillow
```

Run any kit interactively (it asks for file paths / menu choices):

```bash
python csvkit/csvkit.py        # clean a messy CSV
python plotforge/plotforge.py  # charts + dashboard from a CSV
python numkit/numkit.py        # numpy benchmark + matrices
python scrapekit/scrapekit.py  # website tables -> CSV
python apikit/apikit.py        # GitHub / weather API demos
python sqlkit/sqlkit.py        # SQL over your CSVs
python textkit/textkit.py      # text cleaning + sentiment
python imgkit/imgkit.py        # image processing / batch mode
python statkit/statkit.py      # statistics in plain English
python probkit/probkit.py      # probability simulations
python vectorkit/vectorkit.py  # semantic search by meaning
```

Or verify a kit against its known-answer test (Days 11–19):

```bash
python numkit/numkit.py --self-test
```

### In Jupyter Notebook

```bash
jupyter notebook
```

```python
# run a whole kit inside a cell
%run csvkit/csvkit.py

# or import and explore step by step
import pandas as pd
df = pd.read_csv('tests/students_messy.csv')
df.head()
```

---

## Example: Messy CSV → Model-Ready

```text
$ python csvkit/csvkit.py
  file: students_messy.csv   target: Passed
  ML-readiness score: 69/100 (D)   ← missing values, duplicates, junk columns
  [1] auto-fix  → students_mlready.csv, score 95/100 (A), 38x7
  [2] split     → train 30 rows / test 8 rows (stratified)
```

Then `statkit` explains the data, `plotforge` draws the dashboard, `sqlkit` answers questions — and the train/test split is ready for a model.

---

## Project Structure

```text
aimlkit.py/
├── csvkit/          # Day 9  — ML-readiness audit + auto-fix + split
├── plotforge/       # Day 10 — chart recommender + dashboard
├── numkit/          # Day 11 — NumPy benchmark + matrix toolkit
├── scrapekit/       # Day 12 — respectful web scraper
├── apikit/          # Day 13 — cached API client
├── sqlkit/          # Day 14 — SQLite over CSVs
├── textkit/         # Day 15 — NLP preprocessing + sentiment
├── imgkit/          # Day 16 — image processing pipeline
├── statkit/         # Day 17 — statistics toolkit
├── probkit/         # Day 18 — probability simulator
├── vectorkit/       # Day 19 — vectors + semantic search
├── tests/           # known-answer fixtures + expected-results.md
├── .gitignore
└── README.md
```

---

## Roadmap

- **Days 9–19 — Foundations ✅:** data auditing, plotting, NumPy, scraping, APIs, SQLite, NLP basics, CV preprocessing, statistics, probability, vector search.
- **Day 20 — GitHub profile & portfolio:** pin the best work, present the ladder.
- **Days 21–40 — Classical Machine Learning:** regression, classification pipelines, cross-validation, feature engineering, clustering, ensembles.
- **Days 41–70 — Deep Learning:** PyTorch autograd, MLP/CNN/RNN, training loops, transfer learning.
- **Days 71–99 — Applied AI:** RAG search, LLM tool integrations, RL agents, end-to-end deployable systems.

---

## Author

**Prasad Kumar Pradhan** — CSE (AI & ML), GITA Autonomous College, Bhubaneswar
- GitHub: [@prasadkumar13](https://github.com/prasadkumar13)
- LinkedIn: [linkedin.com/in/prasad-kumar-b47bb7378](https://www.linkedin.com/in/prasad-kumar-b47bb7378)
