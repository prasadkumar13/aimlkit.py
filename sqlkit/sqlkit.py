"""sqlkit.py — SQLite Toolkit Over CSVs (Day 14).

Imports CSV files into SQLite with automatic column types, inspects tables and
schemas, runs SQL queries and preset analyses, logs history, and exports CSVs.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import re
import sqlite3
from typing import Any

import pandas as pd

BASE_DIR: Path = Path(__file__).resolve().parent
DEFAULT_DB_PATH: Path = BASE_DIR / "sqlkit.db"
HISTORY_PATH: Path = BASE_DIR / "history.txt"
OUTPUT_DIR: Path = BASE_DIR / "outputs"


def sanitize_identifier(name: str) -> str:
    """Sanitize a table or column name for safe SQLite identifiers."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


def import_csv_to_sqlite(csv_path: Path, db_path: Path, table_name: str | None = None) -> tuple[str, int]:
    """Import a CSV into a SQLite table with inferred types and return (table_name, row_count)."""
    df = pd.read_csv(csv_path)
    tbl = sanitize_identifier(table_name or csv_path.stem)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            df.to_sql(tbl, conn, if_exists="replace", index=False)
    return tbl, len(df)


def list_tables_and_schemas(db_path: Path) -> dict[str, list[tuple[str, str]]]:
    """Return {table_name: [(col_name, col_type), ...]} for all user tables in db_path."""
    schemas: dict[str, list[tuple[str, str]]] = {}
    with closing(sqlite3.connect(db_path)) as conn:
        cur = conn.cursor()
        tables = [
            row[0]
            for row in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
        ]
        for tbl in tables:
            cols = cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()
            schemas[tbl] = [(c[1], c[2]) for c in cols]
    return schemas


def run_sql_query(
    db_path: Path,
    sql: str,
    history_path: Path | None = HISTORY_PATH,
) -> pd.DataFrame:
    """Execute a SQL query and return results as a pandas DataFrame."""
    if history_path is not None:
        with history_path.open("a", encoding="utf-8") as fp:
            fp.write(sql.strip().replace("\n", " ") + "\n")
    with closing(sqlite3.connect(db_path)) as conn:
        return pd.read_sql_query(sql, conn)


def preset_analysis(db_path: Path, table_name: str) -> dict[str, Any]:
    """Run preset diagnostics: row count, nulls per column, and sample top values."""
    tbl = sanitize_identifier(table_name)
    with closing(sqlite3.connect(db_path)) as conn:
        cols_info = conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()
        col_names = [c[1] for c in cols_info]
        row_count = int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])

        null_counts: dict[str, int] = {}
        top_values: dict[str, list[tuple[Any, int]]] = {}
        for col in col_names:
            n_null = int(
                conn.execute(f'SELECT COUNT(*) FROM "{tbl}" WHERE "{col}" IS NULL').fetchone()[0]
            )
            null_counts[col] = n_null
            top_rows = conn.execute(
                f'SELECT "{col}", COUNT(*) AS cnt FROM "{tbl}" '
                f'GROUP BY "{col}" ORDER BY cnt DESC LIMIT 3'
            ).fetchall()
            top_values[col] = top_rows

    return {"table": tbl, "row_count": row_count, "null_counts": null_counts, "top_values": top_values}


def group_by_average(db_path: Path, table_name: str, group_col: str, value_col: str) -> pd.DataFrame:
    """Compute GROUP BY average of value_col across group_col."""
    tbl = sanitize_identifier(table_name)
    sql = (
        f'SELECT "{group_col}" AS group_key, ROUND(AVG("{value_col}"), 4) AS avg_{value_col}, '
        f'COUNT(*) AS n FROM "{tbl}" GROUP BY "{group_col}" ORDER BY avg_{value_col} DESC'
    )
    return run_sql_query(db_path, sql, history_path=None)


def run_self_test() -> None:
    """Run known-answer test importing tests/students_charts.csv and checking grouped AVG."""
    print("=== sqlkit Known-Answer Self-Test ===")
    test_csv = BASE_DIR.parent / "tests" / "students_charts.csv"
    test_db = BASE_DIR / "_selftest_sqlkit.db"
    if test_db.exists():
        test_db.unlink()

    try:
        tbl, row_count = import_csv_to_sqlite(test_csv, test_db, table_name="students")
        assert row_count == 36, f"Expected 36 rows, got {row_count}"

        df_avg = run_sql_query(
            test_db,
            "SELECT city, AVG(marks) AS avg_marks FROM students GROUP BY city ORDER BY avg_marks DESC",
            history_path=None,
        )
        got = {row["city"]: round(float(row["avg_marks"]), 2) for _, row in df_avg.iterrows()}
        expected = {"Bhubaneswar": 76.5, "Cuttack": 71.5, "Puri": 66.5}
        assert got == expected, f"Expected {expected}, got {got}"

        preset = preset_analysis(test_db, tbl)
        assert preset["row_count"] == 36
        assert sum(preset["null_counts"].values()) == 0
        print(f"[PASS] Imported {test_csv.name} -> {row_count} rows into table '{tbl}'")
        print(f"[PASS] SELECT city, AVG(marks) -> {got}")
    finally:
        if test_db.exists():
            test_db.unlink()
    print("ALL SQLKIT TESTS PASSED")


def interactive_menu() -> None:
    """Run interactive CLI menu for sqlkit."""
    print("=== sqlkit — SQLite Toolkit Over CSVs ===")
    db_path = DEFAULT_DB_PATH
    while True:
        print("\n[1] Import CSV into SQLite")
        print("[2] List tables & schemas")
        print("[3] Run custom SQL query (with CSV export)")
        print("[4] Preset analysis (row count, nulls, top values, group-by AVG)")
        print("[5] Run known-answer self-test")
        print("[6] Exit")
        choice = input("Choose (1-6): ").strip()

        if choice == "1":
            csv_in = Path(input("CSV path: ").strip().strip('"'))
            if not csv_in.is_file():
                print(f"Error: File not found: {csv_in}")
                continue
            tname = input("Table name (Enter for filename): ").strip() or None
            tbl, rows = import_csv_to_sqlite(csv_in, db_path, tname)
            print(f"Imported {rows} rows into table '{tbl}' ({db_path.name}).")
        elif choice == "2":
            schemas = list_tables_and_schemas(db_path)
            if not schemas:
                print("No tables found.")
            for tbl, cols in schemas.items():
                print(f"  {tbl}: " + ", ".join(f"{c} ({t})" for c, t in cols))
        elif choice == "3":
            sql = input("SQL: ").strip()
            if not sql:
                continue
            try:
                df = run_sql_query(db_path, sql)
                print(df.to_string(index=False))
                save = input("Export to CSV? (y/n): ").strip().lower()
                if save == "y":
                    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    out_p = OUTPUT_DIR / "query_result.csv"
                    df.to_csv(out_p, index=False)
                    print(f"Saved -> {out_p}")
            except Exception as exc:
                print(f"SQL error: {exc}")
        elif choice == "4":
            tbl = input("Table name: ").strip()
            try:
                rep = preset_analysis(db_path, tbl)
                print(f"Rows: {rep['row_count']} | Nulls: {rep['null_counts']}")
                g_col = input("Group-by column (Enter to skip): ").strip()
                v_col = input("Numeric column to average (Enter to skip): ").strip()
                if g_col and v_col:
                    print(group_by_average(db_path, tbl, g_col, v_col).to_string(index=False))
            except Exception as exc:
                print(f"Error: {exc}")
        elif choice == "5":
            run_self_test()
        elif choice == "6":
            print("Goodbye!")
            break
        else:
            print("Invalid choice.")


def main() -> None:
    parser = argparse.ArgumentParser(description="sqlkit — SQLite Toolkit Over CSVs")
    parser.add_argument("--self-test", action="store_true", help="Run known-answer tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
