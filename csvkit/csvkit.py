import os
import re
import numpy as np
import pandas as pd


def get_numeric_columns(df):
    """Return numeric column names, excluding booleans."""
    return list(df.select_dtypes(include="number").columns)


def get_text_columns(df):
    """Return non-numeric, non-boolean (text/categorical) column names."""
    return [
        col
        for col in df.columns
        if not pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
    ]


def standardize_column_name(name):
    """Convert a column name to lowercase_underscore format."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return cleaned or "column"


def standardize_columns(df, target_col=None):
    """Standardize all DataFrame column names uniquely and map target_col if set."""
    used = {}
    new_names = []
    target_mapped = target_col

    for col in df.columns:
        base = standardize_column_name(col)
        if base in used:
            used[base] += 1
            unique_name = f"{base}_{used[base]}"
        else:
            used[base] = 1
            unique_name = base
        new_names.append(unique_name)
        if target_col is not None and col == target_col:
            target_mapped = unique_name

    renamed = df.copy()
    renamed.columns = new_names
    return renamed, target_mapped


def analyze_dataframe(df):
    """Collect structural, statistical, correlation, and readiness metrics for df."""
    rows, cols = df.shape
    total_cells = rows * cols

    # Missing values per column
    missing_info = []
    total_missing = 0
    for col in df.columns:
        miss_count = int(df[col].isna().sum())
        miss_pct = (miss_count / rows * 100.0) if rows > 0 else 0.0
        total_missing += miss_count
        missing_info.append((col, miss_count, miss_pct))

    # Duplicate rows
    duplicate_count = int(df.duplicated().sum())
    duplicate_pct = (duplicate_count / rows * 100.0) if rows > 0 else 0.0

    # Constant columns (<= 1 unique non-null value)
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=True) <= 1]

    # Numeric column summary
    numeric_cols = get_numeric_columns(df)
    numeric_stats = []
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            numeric_stats.append((col, None, None, None, None))
        else:
            numeric_stats.append(
                (
                    col,
                    float(series.min()),
                    float(series.max()),
                    float(series.mean()),
                    float(series.median()),
                )
            )

    # Text column summary + high-cardinality check (>50% unique among non-null rows)
    text_cols = get_text_columns(df)
    text_stats = []
    high_cardinality_cols = []
    for col in text_cols:
        non_null = df[col].dropna()
        non_null_count = len(non_null)
        unique_count = int(non_null.nunique())
        top3 = list(non_null.value_counts().head(3).items())
        text_stats.append((col, unique_count, top3))
        if non_null_count > 0 and (unique_count / non_null_count) > 0.50:
            high_cardinality_cols.append((col, unique_count, non_null_count))

    # Correlation warnings: numeric pairs with |corr| > 0.95
    correlated_pairs = []
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(numeric_only=True)
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                c1, c2 = numeric_cols[i], numeric_cols[j]
                val = corr_matrix.loc[c1, c2]
                if pd.notna(val) and abs(float(val)) > 0.95:
                    correlated_pairs.append((c1, c2, float(val)))

    # ML-Readiness Score (0-100) formula breakdown
    missing_pct_overall = (total_missing / total_cells * 100.0) if total_cells > 0 else 0.0
    deduct_missing = (
        min(30, max(1, round(missing_pct_overall * 2))) if total_missing > 0 else 0
    )
    deduct_duplicates = (
        min(20, max(1, round(duplicate_pct * 2))) if duplicate_count > 0 else 0
    )
    deduct_constants = min(20, len(constant_cols) * 10)
    deduct_high_card = min(15, len(high_cardinality_cols) * 8)
    deduct_corr = min(15, len(correlated_pairs) * 5)

    breakdown = [
        (
            "Missing values",
            deduct_missing,
            30,
            f"{total_missing}/{total_cells} cells ({missing_pct_overall:.1f}%)",
        ),
        (
            "Duplicate rows",
            deduct_duplicates,
            20,
            f"{duplicate_count}/{rows} rows ({duplicate_pct:.1f}%)",
        ),
        (
            "Constant columns",
            deduct_constants,
            20,
            f"{len(constant_cols)} column(s): {', '.join(constant_cols) if constant_cols else 'none'}",
        ),
        (
            "High-cardinality text (>50% unique)",
            deduct_high_card,
            15,
            f"{len(high_cardinality_cols)} column(s): "
            + (
                ", ".join(f"{c} ({u}/{n})" for c, u, n in high_cardinality_cols)
                if high_cardinality_cols
                else "none"
            ),
        ),
        (
            "Near-duplicate correlated pairs (|r|>0.95)",
            deduct_corr,
            15,
            f"{len(correlated_pairs)} pair(s)",
        ),
    ]

    total_deduction = sum(item[1] for item in breakdown)
    score = max(0, min(100, 100 - total_deduction))

    if score >= 90:
        grade = "A"
    elif score >= 80:
        grade = "B"
    elif score >= 70:
        grade = "C"
    elif score >= 60:
        grade = "D"
    else:
        grade = "F"

    top_reasons = sorted(
        [item for item in breakdown if item[1] > 0],
        key=lambda item: item[1],
        reverse=True,
    )

    return {
        "rows": rows,
        "cols": cols,
        "dtypes": [(col, str(df[col].dtype)) for col in df.columns],
        "missing_info": missing_info,
        "total_missing": total_missing,
        "duplicate_count": duplicate_count,
        "duplicate_pct": duplicate_pct,
        "constant_cols": constant_cols,
        "numeric_stats": numeric_stats,
        "text_stats": text_stats,
        "high_cardinality_cols": high_cardinality_cols,
        "correlated_pairs": correlated_pairs,
        "breakdown": breakdown,
        "total_deduction": total_deduction,
        "score": score,
        "grade": grade,
        "top_reasons": top_reasons,
    }


def print_analysis_report(report):
    """Print the full dataset analysis report and ML-readiness score."""
    print("\n" + "=" * 68)
    print("ANALYSIS REPORT")
    print("=" * 68)
    print(f"Shape: {report['rows']} rows x {report['cols']} columns")

    print("\nColumns & Data Types:")
    for col, dtype in report["dtypes"]:
        print(f"  - {col}: {dtype}")

    print("\nMissing Values:")
    for col, count, pct in report["missing_info"]:
        print(f"  - {col}: {count} ({pct:.1f}%)")

    print(f"\nDuplicate Rows: {report['duplicate_count']} ({report['duplicate_pct']:.1f}%)")
    if report["constant_cols"]:
        print(f"Constant Columns (<=1 unique value): {', '.join(report['constant_cols'])}")
    else:
        print("Constant Columns (<=1 unique value): None")

    print("\nNumeric Columns (min / max / mean / median):")
    if not report["numeric_stats"]:
        print("  (none)")
    else:
        for col, mn, mx, mean, med in report["numeric_stats"]:
            if mn is None:
                print(f"  - {col}: all values missing")
            else:
                print(
                    f"  - {col}: min={mn:.4g}, max={mx:.4g}, mean={mean:.4g}, median={med:.4g}"
                )

    print("\nText Columns (unique count + top 3 values):")
    if not report["text_stats"]:
        print("  (none)")
    else:
        for col, uniq, top3 in report["text_stats"]:
            top_str = ", ".join(f"{val!r} ({cnt})" for val, cnt in top3) if top3 else "none"
            print(f"  - {col}: {uniq} unique | top 3: {top_str}")

    print("\nCorrelation Warnings (|correlation| > 0.95):")
    if not report["correlated_pairs"]:
        print("  None")
    else:
        for c1, c2, corr_val in report["correlated_pairs"]:
            print(f"  [!] {c1} <-> {c2}: r = {corr_val:.4f}")

    print("\n" + "=" * 68)
    print(f"ML-READINESS SCORE: {report['score']} / 100  (Grade: {report['grade']})")
    print("=" * 68)
    print("Score Formula Breakdown (Base = 100):")
    print("  100 - [Missing(max 30) + Duplicates(max 20) + Constants(max 20)")
    print("         + HighCardText(max 15) + HighCorr(max 15)]")
    for label, ded, cap, detail in report["breakdown"]:
        print(f"  - {label:<42} -{ded:>2} / {cap:<2}  ({detail})")
    print(f"  Total Deduction: -{report['total_deduction']}  =>  Final Score: {report['score']}/100 ({report['grade']})")

    if report["top_reasons"]:
        print("\nTop Reasons for Deductions:")
        for idx, (label, ded, _cap, detail) in enumerate(report["top_reasons"], start=1):
            print(f"  {idx}. -{ded} pts — {label} ({detail})")
    else:
        print("\nTop Reasons for Deductions: None (dataset is ML-ready!)")


def check_target_balance(df, target_col):
    """Display class balance percentages for target_col and warn on minority < 20%."""
    series = df[target_col]
    counts = series.value_counts(dropna=False)
    total = len(series)

    print(f"\nTarget Column Class Balance ('{target_col}'):")
    print("-" * 50)
    min_pct = 100.0
    for cls_val, cnt in counts.items():
        pct = (cnt / total * 100.0) if total > 0 else 0.0
        if pct < min_pct:
            min_pct = pct
        label = "<MISSING>" if pd.isna(cls_val) else repr(cls_val)
        print(f"  - {label}: {cnt} ({pct:.1f}%)")

    if len(counts) > 1 and min_pct < 20.0:
        print(
            f"[!] IMBALANCE WARNING: Minority class is {min_pct:.1f}% (< 20%). "
            "Consider stratified splitting, resampling, or class weights."
        )


def auto_fix_dataframe(df, target_col=None):
    """Clean, impute, standardize column names, and label-encode text columns."""
    fixed = df.copy()

    # Strip whitespace from string values without converting nulls to 'nan'
    for col in get_text_columns(fixed):
        fixed[col] = fixed[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    # Drop duplicate rows
    dup_dropped = int(fixed.duplicated().sum())
    fixed = fixed.drop_duplicates().reset_index(drop=True)

    # Drop constant columns
    const_cols = [col for col in fixed.columns if fixed[col].nunique(dropna=True) <= 1]
    if const_cols:
        fixed = fixed.drop(columns=const_cols)
        if target_col in const_cols:
            target_col = None

    # Standardize column names to lowercase_underscore
    fixed, mapped_target = standardize_columns(fixed, target_col=target_col)

    # Fill missing numeric values with median
    for col in get_numeric_columns(fixed):
        if fixed[col].isna().any():
            median_val = fixed[col].median()
            fill_val = 0 if pd.isna(median_val) else median_val
            fixed[col] = fixed[col].fillna(fill_val)

    # Fill missing boolean columns with mode -> int
    for col in [c for c in fixed.columns if pd.api.types.is_bool_dtype(fixed[c])]:
        if fixed[col].isna().any():
            modes = fixed[col].dropna().mode()
            fixed[col] = fixed[col].fillna(modes.iloc[0] if not modes.empty else False)
        fixed[col] = fixed[col].astype("int64")

    # Fill missing text values with mode and label-encode
    label_mappings = {}
    for col in get_text_columns(fixed):
        if fixed[col].isna().any():
            modes = fixed[col].dropna().mode()
            fill_val = modes.iloc[0] if not modes.empty else "unknown"
            fixed[col] = fixed[col].fillna(fill_val)

        unique_vals = sorted(fixed[col].astype(str).unique())
        mapping = {val: idx for idx, val in enumerate(unique_vals)}
        fixed[col] = fixed[col].astype(str).map(mapping).astype("int64")
        label_mappings[col] = mapping

    return fixed, mapped_target, {
        "duplicates_dropped": dup_dropped,
        "constants_dropped": const_cols,
        "label_mappings": label_mappings,
    }


def train_test_split_df(df, target_col=None, test_ratio=0.2, random_state=42):
    """Shuffled 80/20 split using pure pandas/numpy, stratified if target_col is given."""
    n_total = len(df)
    if n_total < 2:
        raise ValueError("Dataset must have at least 2 rows to perform a train/test split.")

    if target_col is None or target_col not in df.columns:
        shuffled = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
        n_test = max(1, int(round(n_total * test_ratio)))
        n_train = n_total - n_test
        train_df = shuffled.iloc[:n_train].reset_index(drop=True)
        test_df = shuffled.iloc[n_train:].reset_index(drop=True)
        return train_df, test_df

    # Stratified split using largest-remainder apportionment for exact 80/20 total counts
    rng = np.random.RandomState(random_state)
    target_series = df[target_col].fillna("__NA__")
    groups = []
    for _, grp in df.groupby(target_series, sort=False):
        idxs = grp.index.to_numpy().copy()
        rng.shuffle(idxs)
        groups.append(idxs)

    target_test_total = max(1, min(n_total - 1, int(round(n_total * test_ratio))))
    raw_quotas = [len(g) * (target_test_total / n_total) for g in groups]
    test_counts = [int(np.floor(q)) for q in raw_quotas]

    # Ensure no group loses all samples if len(g) >= 2 and total permits
    remainders = sorted(
        range(len(groups)),
        key=lambda i: raw_quotas[i] - test_counts[i],
        reverse=True,
    )
    needed = target_test_total - sum(test_counts)
    for i in remainders:
        if needed <= 0:
            break
        if test_counts[i] < len(groups[i]):
            test_counts[i] += 1
            needed -= 1

    train_indices = []
    test_indices = []
    for idxs, n_t in zip(groups, test_counts):
        test_indices.extend(idxs[:n_t].tolist())
        train_indices.extend(idxs[n_t:].tolist())

    train_df = df.loc[train_indices].sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    test_df = df.loc[test_indices].sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return train_df, test_df


def load_csv_prompt():
    """Prompt until a valid CSV file is loaded, returning (abs_path, DataFrame)."""
    while True:
        raw_path = input("\nEnter CSV file path: ").strip().strip('"').strip("'")
        if not raw_path:
            print("Error: Please enter a file path.")
            continue

        abs_path = os.path.abspath(raw_path)
        if not os.path.exists(abs_path):
            print(f"Error: File not found: {abs_path}")
            continue
        if not os.path.isfile(abs_path):
            print(f"Error: Path is not a file: {abs_path}")
            continue
        if not abs_path.lower().endswith(".csv"):
            print("Error: Please provide a .csv file.")
            continue

        try:
            df = pd.read_csv(abs_path)
        except pd.errors.EmptyDataError:
            print("Error: The CSV file is empty.")
            continue
        except pd.errors.ParserError as exc:
            print(f"Error: Could not parse CSV ({exc}).")
            continue
        except (UnicodeDecodeError, OSError, ValueError) as exc:
            print(f"Error: Could not read CSV ({exc}).")
            continue

        if df.empty or len(df.columns) == 0:
            print("Error: CSV contains no data rows or columns.")
            continue

        return abs_path, df


def prompt_target_column(df):
    """Ask the user for an optional target column and print class balance if given."""
    while True:
        target = input(
            "\ntarget column (the one you want to predict, Enter to skip)? "
        ).strip()
        if not target:
            return None
        if target in df.columns:
            check_target_balance(df, target)
            return target
        print(f"Error: Column '{target}' not found. Available: {', '.join(df.columns)}")


def main():
    """Run the interactive csvkit.py ML-readiness checker and fixer."""
    print("=== csvkit.py — Is Your Dataset ML-Ready? ===")

    while True:
        csv_path, original_df = load_csv_prompt()
        working_df = original_df.copy()

        report = analyze_dataframe(working_df)
        print_analysis_report(report)
        target_col = prompt_target_column(working_df)

        reload_requested = False
        while True:
            print("\nMENU:")
            print("  [1] Auto-fix & save ML-ready CSV")
            print("  [2] Train/test split export (80/20)")
            print("  [3] Analyze another CSV")
            print("  [4] Exit")
            choice = input("Choose an option (1-4): ").strip()

            if choice == "1":
                before_rows, before_cols = working_df.shape
                fixed_df, mapped_target, details = auto_fix_dataframe(
                    working_df, target_col=target_col
                )
                base, _ = os.path.splitext(csv_path)
                out_path = f"{base}_mlready.csv"
                fixed_df.to_csv(out_path, index=False)

                after_rows, after_cols = fixed_df.shape
                new_report = analyze_dataframe(fixed_df)

                print("\n--- Auto-Fix Summary ---")
                print(f"Saved ML-ready CSV : {out_path}")
                print(
                    f"Dimensions         : {before_rows}x{before_cols} -> {after_rows}x{after_cols}"
                )
                print(f"Duplicates dropped : {details['duplicates_dropped']}")
                print(
                    "Constants dropped  : "
                    + (", ".join(details["constants_dropped"]) or "none")
                )
                print("Label Encodings:")
                if not details["label_mappings"]:
                    print("  (none)")
                else:
                    for col, mapping in details["label_mappings"].items():
                        print(f"  - {col}: {mapping}")
                print(
                    f"New ML-Readiness   : {new_report['score']} / 100 (Grade: {new_report['grade']})"
                )

                working_df = fixed_df
                target_col = mapped_target

            elif choice == "2":
                try:
                    train_df, test_df = train_test_split_df(
                        working_df, target_col=target_col, test_ratio=0.2, random_state=42
                    )
                except ValueError as exc:
                    print(f"Error: {exc}")
                    continue

                folder = os.path.dirname(csv_path)
                train_path = os.path.join(folder, "train.csv")
                test_path = os.path.join(folder, "test.csv")
                train_df.to_csv(train_path, index=False)
                test_df.to_csv(test_path, index=False)

                strat_note = (
                    f"stratified by '{target_col}'" if target_col else "unstratified"
                )
                print("\n--- Train/Test Split Export (80/20, random_state=42) ---")
                print(f"Split mode : {strat_note}")
                print(f"train.csv  : {len(train_df)} rows -> {train_path}")
                print(f"test.csv   : {len(test_df)} rows -> {test_path}")

            elif choice == "3":
                reload_requested = True
                break

            elif choice == "4":
                print("Goodbye!")
                return

            else:
                print("Invalid choice. Please enter 1, 2, 3, or 4.")

        if not reload_requested:
            break


if __name__ == "__main__":
    main()
