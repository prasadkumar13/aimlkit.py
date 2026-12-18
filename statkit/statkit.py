"""statkit.py — Statistics & Plain-English Data Interpretation Toolkit (Day 17).

Computes descriptive statistics, IQR outliers, skewness normality checks,
and correlation matrices, translating results into plain-English insights.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR: Path = Path(__file__).resolve().parent


def describe_series(values: list[float] | np.ndarray | pd.Series, name: str = "value") -> dict[str, Any]:
    """Compute descriptive stats, IQR outliers, skewness, and plain-English summary."""
    s = pd.Series(values, dtype="float64").dropna()
    if s.empty:
        raise ValueError(f"Column '{name}' has no numeric values.")

    arr = s.to_numpy()
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    modes = s.mode().tolist()
    std_pop = float(np.std(arr, ddof=0))
    std_samp = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    var_pop = float(np.var(arr, ddof=0))
    q1, q2, q3 = [float(x) for x in np.percentile(arr, [25, 50, 75])]
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    outliers = [float(v) for v in arr if v < low_fence or v > high_fence]
    skew = float(s.skew()) if len(arr) >= 3 else 0.0

    notes: list[str] = []
    cv = (std_pop / abs(mean)) if abs(mean) > 1e-9 else 0.0
    if cv > 0.25:
        notes.append(f"{name} spread is high (std={std_pop:.2f}, CV={cv:.2f}).")
    elif cv < 0.10:
        notes.append(f"{name} values are tightly clustered (std={std_pop:.2f}).")
    else:
        notes.append(f"{name} has moderate spread (std={std_pop:.2f}).")

    if abs(skew) < 0.5:
        notes.append(f"{name} is approximately symmetric/normal (skew={skew:.2f}).")
    elif skew > 0:
        notes.append(f"{name} is right-skewed (skew={skew:.2f}).")
    else:
        notes.append(f"{name} is left-skewed (skew={skew:.2f}).")

    if outliers:
        notes.append(f"Detected {len(outliers)} IQR outlier(s) in {name}: {outliers[:5]}.")
    else:
        notes.append(f"No IQR outliers detected in {name}.")

    return {
        "name": name,
        "count": int(len(arr)),
        "mean": mean,
        "median": median,
        "mode": modes,
        "std_pop": std_pop,
        "std_sample": std_samp,
        "variance_pop": var_pop,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "range": float(np.max(arr) - np.min(arr)),
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "iqr": iqr,
        "outliers": outliers,
        "skewness": skew,
        "plain_english": notes,
    }


def correlation_report(df: pd.DataFrame) -> dict[str, Any]:
    """Compute numeric correlation matrix and highlight the strongest pair."""
    num_df = df.select_dtypes(include="number")
    if num_df.shape[1] < 2:
        raise ValueError("Need at least 2 numeric columns for correlation analysis.")
    corr = num_df.corr()
    cols = list(corr.columns)
    pairs: list[tuple[str, str, float]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if not np.isnan(val):
                pairs.append((cols[i], cols[j], val))
    pairs.sort(key=lambda item: abs(item[2]), reverse=True)
    strongest = pairs[0] if pairs else None
    summary = ""
    if strongest is not None:
        c1, c2, r = strongest
        strength = "strongly" if abs(r) >= 0.7 else ("moderately" if abs(r) >= 0.4 else "weakly")
        direction = "positively" if r >= 0 else "negatively"
        summary = f"{c1} {strength} {direction} predicts/tracks {c2} (r = {r:.4f})."
    return {"matrix": corr, "pairs": pairs, "strongest": strongest, "plain_english": summary}


def run_self_test() -> None:
    """Run known-answer descriptive stats and correlation tests."""
    print("=== statkit Known-Answer Self-Test ===")
    sample = [2, 4, 4, 4, 5, 5, 7, 9]
    rep = describe_series(sample, name="sample")
    assert rep["mean"] == 5.0, f"Expected mean 5.0, got {rep['mean']}"
    assert rep["median"] == 4.5, f"Expected median 4.5, got {rep['median']}"
    assert abs(rep["std_pop"] - 2.0) < 1e-9, f"Expected std_pop 2.0, got {rep['std_pop']}"
    print(f"[PASS] [2,4,4,4,5,5,7,9] -> mean={rep['mean']}, median={rep['median']}, std_pop={rep['std_pop']}")

    csv_path = BASE_DIR.parent / "tests" / "students_charts.csv"
    df = pd.read_csv(csv_path)
    corr_rep = correlation_report(df)
    strongest = corr_rep["strongest"]
    assert strongest is not None
    pair_names = {strongest[0], strongest[1]}
    assert pair_names == {"study_hours", "marks"}, f"Unexpected strongest pair: {strongest}"
    assert 0.90 <= strongest[2] <= 0.99, f"Unexpected r: {strongest[2]}"
    print(f"[PASS] students_charts.csv strongest pair: {strongest[0]} <-> {strongest[1]} (r={strongest[2]:.4f})")
    print(f"       Summary: {corr_rep['plain_english']}")
    print("ALL STATKIT TESTS PASSED")


def interactive_menu() -> None:
    """Run interactive CLI menu for statkit."""
    print("=== statkit — Statistics & Plain-English Interpreter ===")
    while True:
        print("\n[1] Analyze a CSV column (stats, IQR outliers, normality, English summary)")
        print("[2] Correlation matrix on a CSV")
        print("[3] Run known-answer self-test")
        print("[4] Exit")
        choice = input("Choose (1-4): ").strip()

        if choice == "1":
            p = Path(input("CSV path: ").strip().strip('"'))
            if not p.is_file():
                print(f"Error: File not found: {p}")
                continue
            df = pd.read_csv(p)
            print("Columns:", list(df.columns))
            col = input("Numeric column name: ").strip()
            if col not in df.columns:
                print("Column not found.")
                continue
            try:
                rep = describe_series(df[col], name=col)
                print(
                    f"mean={rep['mean']:.3f}, median={rep['median']:.3f}, mode={rep['mode']}, "
                    f"std(pop)={rep['std_pop']:.3f}, var={rep['variance_pop']:.3f}, "
                    f"Q1={rep['q1']:.2f}, Q3={rep['q3']:.2f}, IQR={rep['iqr']:.2f}"
                )
                for line in rep["plain_english"]:
                    print(" -", line)
            except Exception as exc:
                print(f"Error: {exc}")
        elif choice == "2":
            p = Path(input("CSV path: ").strip().strip('"'))
            if not p.is_file():
                print(f"Error: File not found: {p}")
                continue
            df = pd.read_csv(p)
            rep = correlation_report(df)
            print(rep["matrix"].round(3).to_string())
            print("Insight:", rep["plain_english"])
        elif choice == "3":
            run_self_test()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice.")


def main() -> None:
    parser = argparse.ArgumentParser(description="statkit — Statistics Toolkit")
    parser.add_argument("--self-test", action="store_true", help="Run known-answer tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
