# csvkit.py — Is Your Dataset ML-Ready?

A fast command-line tool built with `pandas` and `numpy` to audit CSV datasets for common machine learning issues, score their ML-readiness, automatically clean and encode them, and export reproducible 80/20 train/test splits.

## What It Does

1. **Dataset Analysis Report**
   - Displays row/column dimensions, column names, and data types
   - Counts missing values (count and %) per column
   - Detects duplicate rows and constant columns (only 1 unique value)
   - Summarizes numeric columns (`min`, `max`, `mean`, `median`) and text columns (`unique` count + top 3 values)
   - Flags near-duplicate numeric columns with `|correlation| > 0.95`
2. **Target Class Balance Check**
   - Optionally inspects your target column, prints per-class percentages, and warns if any minority class is below 20%
3. **Auto-Fix & ML-Ready Export (`<name>_mlready.csv`)**
   - Strips leading/trailing whitespace, drops duplicate rows and constant columns
   - Standardizes column names to `lowercase_underscore`
   - Imputes missing numeric values with the median and missing text values with the mode
   - Label-encodes text columns to integers and prints every mapping
   - Reports before/after dimensions and the updated ML-readiness score
4. **Train/Test Split Export (`train.csv` & `test.csv`)**
   - Exports a shuffled 80/20 split (`random_state=42`) next to the original CSV, stratified by the target column when provided

## The ML-Readiness Score (0–100)

Starts at **100** and deducts points across five categories:

$$\text{Score} = \max\big(0,\, 100 - (\text{Missing} + \text{Duplicates} + \text{Constants} + \text{HighCardText} + \text{HighCorr})\big)$$

| Category | Max Deduction | Rule |
| :--- | :---: | :--- |
| Missing values | 30 pts | `min(30, round(missing_cell_% * 2))` (min 1 pt if any missing) |
| Duplicate rows | 20 pts | `min(20, round(duplicate_row_% * 2))` (min 1 pt if any duplicate) |
| Constant columns | 20 pts | `10` pts per column with `<= 1` unique value |
| High-cardinality text | 15 pts | `8` pts per text column with `> 50%` unique values |
| Correlated pairs | 15 pts | `5` pts per numeric pair with `\|r\| > 0.95` |

Grades: **A** (90–100), **B** (80–89), **C** (70–79), **D** (60–69), **F** (<60).

## Requirements

- Python 3.10+
- `pandas` (also installs `numpy`)

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

```bash
python csvkit.py
```
