# sqlkit (Day 14) — SQLite Toolkit Over CSVs

Load any CSV into SQLite with automatic column types, run SQL or preset analyses, log query history, and export results to CSV.

## Features

- CSV-to-SQLite table import with schema inspection
- Custom SQL execution + CSV export (`outputs/`) + query history (`history.txt`)
- Preset analyses: row count, nulls per column, top values, `GROUP BY` average

## How to Run

```bash
python sqlkit.py
python sqlkit.py --self-test
```
