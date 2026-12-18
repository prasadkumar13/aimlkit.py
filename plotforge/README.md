# plotforge.py — Charts That Choose Themselves

An automatic chart recommender and PNG generator for CSV datasets powered by `pandas` and `matplotlib`. Point it at any CSV file and it detects column types, suggests meaningful visualizations with explanations, and renders publication-ready charts into a `charts/` folder.

## What It Does

1. **Automatic Column Type Detection**
   - Classifies columns into **numeric**, **categorical** (text/boolean with `<= 20` unique values), and **date** (parseable timestamps)
   - Automatically ignores constant columns (`<= 1` unique value) and high-cardinality text (`> 20` unique values)
2. **Smart Chart Recommendations**
   - Ranks and presents tailored chart options with a one-line explanation for each
   - Supports generating individual charts (e.g. `1` or `1,3`), **[A]ll** charts, or a **[D]ashboard** grid
3. **Clean Styled PNG Export (`charts/` at 150 DPI)**
   - Consistent multi-color palette, clean spines, light dashed grid, clear titles/axis labels, and value labels directly on bars
   - **Dashboard Mode** builds a single summary grid PNG (up to 6 diverse charts) titled with the dataset name

## Recommendation Rules

| Column Combination | Recommended Chart | Details |
| :--- | :--- | :--- |
| **Date + Numeric** | Line Chart | Tracks numeric values over time, sorted chronologically |
| **Numeric + Numeric** | Scatter Plot | Includes linear trend line and Pearson correlation `r` (ranked by `|r|`) |
| **Categorical + Numeric** | Bar Chart | Mean per category sorted descending with bar value labels |
| **Single Numeric** | Histogram | Distribution with dashed **Mean** and solid **Median** lines marked |
| **Categorical Alone** | Horizontal Bar Chart | Category frequency value counts with bar labels |

## Requirements

- Python 3.10+
- `pandas`
- `matplotlib`

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

```bash
python plotforge.py
```
