import math
import os
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = [
    "#2563EB",  # blue
    "#0D9488",  # teal
    "#F59E0B",  # amber
    "#6366F1",  # indigo
    "#10B981",  # emerald
    "#EC4899",  # pink
]
TREND_COLOR = "#EF4444"
MEAN_COLOR = "#EF4444"
MEDIAN_COLOR = "#F59E0B"
TEXT_COLOR = "#1E293B"
GRID_COLOR = "#CBD5E1"


def sanitize_filename(name):
    """Convert a string into a safe lowercase filename stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name).strip()).strip("_")
    return cleaned.lower() or "chart"


def format_number(val):
    """Format numeric bar labels cleanly without unnecessary decimals."""
    if abs(val) >= 1000:
        return f"{val:,.0f}"
    if abs(val) >= 10 or float(val).is_integer():
        return f"{val:.1f}".rstrip("0").rstrip(".")
    return f"{val:.2f}"


def is_date_column(series):
    """Return True if a non-numeric series is reliably parseable as dates."""
    non_null = series.dropna()
    if non_null.empty:
        return False
    if pd.api.types.is_datetime64_any_dtype(non_null):
        return True

    as_str = non_null.astype(str).str.strip()
    # Reject purely numeric strings (e.g., IDs or years stored as plain numbers)
    if as_str.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.8:
        return False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        parsed = pd.to_datetime(as_str, errors="coerce", format="mixed")

    return float(parsed.notna().mean()) >= 0.80


def detect_column_types(df):
    """Classify columns into numeric, categorical (<=20 unique), date, and ignored."""
    numeric_cols = []
    categorical_cols = []
    date_cols = []
    ignored_cols = []

    for col in df.columns:
        series = df[col]
        unique_count = int(series.nunique(dropna=True))

        if unique_count <= 1:
            ignored_cols.append((col, "constant"))
            continue

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_cols.append(col)
            continue

        if pd.api.types.is_bool_dtype(series):
            categorical_cols.append(col)
            continue

        if is_date_column(series):
            date_cols.append(col)
            continue

        if unique_count <= 20:
            categorical_cols.append(col)
        else:
            ignored_cols.append((col, f"high-cardinality text ({unique_count} unique)"))

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "date": date_cols,
        "ignored": ignored_cols,
    }


def recommend_charts(df, col_types):
    """Build prioritized chart recommendations with one-line reasons."""
    numeric_cols = col_types["numeric"]
    categorical_cols = col_types["categorical"]
    date_cols = col_types["date"]

    recommendations = []

    # 1. Date + numeric -> line chart over time
    for d_col in date_cols[:2]:
        for n_col in numeric_cols[:4]:
            recommendations.append(
                {
                    "kind": "line",
                    "cols": (d_col, n_col),
                    "title": f"{n_col} over {d_col}",
                    "reason": f"Line chart tracks how {n_col} trends over time ({d_col}).",
                    "filename": f"line_{sanitize_filename(n_col)}_over_{sanitize_filename(d_col)}.png",
                }
            )

    # 2. Numeric + numeric -> scatter with trend line + correlation r (sorted by |r|)
    scatter_candidates = []
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            c1, c2 = numeric_cols[i], numeric_cols[j]
            pair_df = df[[c1, c2]].dropna()
            if len(pair_df) < 2 or pair_df[c1].std() == 0 or pair_df[c2].std() == 0:
                continue
            r_val = float(pair_df[c1].corr(pair_df[c2]))
            if math.isnan(r_val):
                continue
            strength = (
                "Strong"
                if abs(r_val) >= 0.7
                else "Moderate" if abs(r_val) >= 0.4 else "Weak"
            )
            scatter_candidates.append(
                (
                    abs(r_val),
                    {
                        "kind": "scatter",
                        "cols": (c1, c2),
                        "r": r_val,
                        "title": f"{c2} vs {c1} (r = {r_val:.2f})",
                        "reason": (
                            f"{strength} correlation (r = {r_val:.2f}) — "
                            f"scatter plot with trend line."
                        ),
                        "filename": f"scatter_{sanitize_filename(c1)}_vs_{sanitize_filename(c2)}.png",
                    },
                )
            )
    scatter_candidates.sort(key=lambda item: item[0], reverse=True)
    for _, rec in scatter_candidates[:6]:
        recommendations.append(rec)

    # 3. Categorical + numeric -> bar chart of mean per category, sorted
    cat_num_recs = []
    for c_col in categorical_cols[:3]:
        for n_col in numeric_cols[:4]:
            cat_num_recs.append(
                {
                    "kind": "bar_cat_num",
                    "cols": (c_col, n_col),
                    "title": f"Mean {n_col} by {c_col}",
                    "reason": f"Sorted bar chart compares mean {n_col} across {c_col} groups.",
                    "filename": f"bar_{sanitize_filename(n_col)}_by_{sanitize_filename(c_col)}.png",
                }
            )
    recommendations.extend(cat_num_recs[:6])

    # 4. Single numeric -> histogram with mean/median lines marked
    for n_col in numeric_cols[:6]:
        recommendations.append(
            {
                "kind": "hist",
                "cols": (n_col,),
                "title": f"Distribution of {n_col}",
                "reason": f"Histogram shows spread and skew of {n_col} with mean/median markers.",
                "filename": f"hist_{sanitize_filename(n_col)}.png",
            }
        )

    # 5. Categorical alone -> horizontal bar of value counts
    for c_col in categorical_cols[:4]:
        uniq = int(df[c_col].nunique(dropna=True))
        recommendations.append(
            {
                "kind": "barh_counts",
                "cols": (c_col,),
                "title": f"{c_col} Value Counts",
                "reason": f"Horizontal bar chart shows frequency across {uniq} {c_col} categories.",
                "filename": f"counts_{sanitize_filename(c_col)}.png",
            }
        )

    return recommendations


def select_dashboard_charts(recommendations, max_charts=6):
    """Pick up to max_charts using round-robin across chart kinds for visual variety."""
    if len(recommendations) <= max_charts:
        return list(recommendations)

    buckets = {}
    order = []
    for rec in recommendations:
        kind = rec["kind"]
        if kind not in buckets:
            buckets[kind] = []
            order.append(kind)
        buckets[kind].append(rec)

    selected = []
    while len(selected) < max_charts:
        added_any = False
        for kind in order:
            if buckets[kind] and len(selected) < max_charts:
                selected.append(buckets[kind].pop(0))
                added_any = True
        if not added_any:
            break
    return selected


def apply_base_style(ax, title, xlabel, ylabel):
    """Apply consistent clean styling, titles, labels, and light grid to an axis."""
    ax.set_title(title, fontsize=11, fontweight="bold", color=TEXT_COLOR, pad=10)
    ax.set_xlabel(xlabel, fontsize=9.5, color=TEXT_COLOR)
    ax.set_ylabel(ylabel, fontsize=9.5, color=TEXT_COLOR)
    ax.grid(True, linestyle="--", linewidth=0.6, color=GRID_COLOR, alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8.5)


def render_chart_to_axis(df, rec, ax, color_idx=0):
    """Render a recommended chart onto a matplotlib Axes object."""
    kind = rec["kind"]
    primary_color = PALETTE[color_idx % len(PALETTE)]

    if kind == "scatter":
        x_col, y_col = rec["cols"]
        pair_df = df[[x_col, y_col]].dropna()
        x = pair_df[x_col].to_numpy(dtype=float)
        y = pair_df[y_col].to_numpy(dtype=float)

        ax.scatter(x, y, color=primary_color, alpha=0.75, edgecolors="white", linewidth=0.5, s=42)
        if len(x) >= 2 and np.std(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            x_line = np.linspace(x.min(), x.max(), 100)
            y_line = slope * x_line + intercept
            r_val = rec.get("r", float(pair_df[x_col].corr(pair_df[y_col])))
            ax.plot(
                x_line,
                y_line,
                color=TREND_COLOR,
                linestyle="--",
                linewidth=1.8,
                label=f"Trend (r = {r_val:.2f})",
            )
            ax.legend(frameon=True, fontsize=8.5, loc="best")
        apply_base_style(ax, rec["title"], x_col, y_col)

    elif kind == "bar_cat_num":
        c_col, n_col = rec["cols"]
        grouped = (
            df[[c_col, n_col]]
            .dropna()
            .groupby(c_col)[n_col]
            .mean()
            .sort_values(ascending=False)
        )
        labels = [str(idx) for idx in grouped.index]
        values = grouped.to_numpy(dtype=float)
        bar_colors = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]

        bars = ax.bar(labels, values, color=bar_colors, edgecolor="white", linewidth=0.6)
        ax.margins(y=0.16)
        for bar, val in zip(bars, values):
            height = bar.get_height()
            offset_y = height + (abs(values.max() - min(0, values.min())) * 0.02 if len(values) else 0)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                offset_y,
                format_number(val),
                ha="center",
                va="bottom",
                fontsize=8,
                color=TEXT_COLOR,
                fontweight="bold",
            )
        if len(labels) > 4 or any(len(lbl) > 10 for lbl in labels):
            ax.tick_params(axis="x", rotation=25)
            for lbl in ax.get_xticklabels():
                lbl.set_horizontalalignment("right")
        apply_base_style(ax, rec["title"], c_col, f"Mean {n_col}")

    elif kind == "hist":
        (n_col,) = rec["cols"]
        vals = df[n_col].dropna().to_numpy(dtype=float)
        mean_val = float(np.mean(vals))
        median_val = float(np.median(vals))

        ax.hist(vals, bins="auto", color=primary_color, edgecolor="white", alpha=0.82)
        ax.axvline(
            mean_val,
            color=MEAN_COLOR,
            linestyle="--",
            linewidth=1.8,
            label=f"Mean: {format_number(mean_val)}",
        )
        ax.axvline(
            median_val,
            color=MEDIAN_COLOR,
            linestyle="-",
            linewidth=1.8,
            label=f"Median: {format_number(median_val)}",
        )
        ax.legend(frameon=True, fontsize=8.5, loc="best")
        apply_base_style(ax, rec["title"], n_col, "Count")

    elif kind == "line":
        d_col, n_col = rec["cols"]
        sub = df[[d_col, n_col]].dropna().copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sub["_dt"] = pd.to_datetime(sub[d_col], errors="coerce", format="mixed")
        sub = sub.dropna(subset=["_dt"])
        series_df = sub.groupby("_dt", as_index=False)[n_col].mean().sort_values("_dt")

        ax.plot(
            series_df["_dt"],
            series_df[n_col],
            color=primary_color,
            marker="o",
            markersize=3.5,
            linewidth=1.8,
        )
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))
        ax.tick_params(axis="x", rotation=25)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")
        apply_base_style(ax, rec["title"], d_col, n_col)

    elif kind == "barh_counts":
        (c_col,) = rec["cols"]
        counts = df[c_col].dropna().astype(str).value_counts().sort_values(ascending=True)
        labels = list(counts.index)
        values = counts.to_numpy(dtype=float)
        bar_colors = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]

        bars = ax.barh(labels, values, color=bar_colors, edgecolor="white", linewidth=0.6)
        ax.margins(x=0.16)
        max_v = values.max() if len(values) else 1
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_width() + max_v * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{int(val)}",
                ha="left",
                va="center",
                fontsize=8,
                color=TEXT_COLOR,
                fontweight="bold",
            )
        apply_base_style(ax, rec["title"], "Count", c_col)


def save_single_chart(df, rec, out_dir, color_idx=0):
    """Render and save one recommendation as a 150 DPI PNG file."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=150)
    render_chart_to_axis(df, rec, ax, color_idx=color_idx)
    fig.tight_layout()
    out_path = os.path.join(out_dir, rec["filename"])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_dashboard(df, recommendations, out_dir, dataset_name):
    """Render up to 6 top recommended charts into a single dashboard PNG."""
    chosen = select_dashboard_charts(recommendations, max_charts=6)
    count = len(chosen)
    if count == 0:
        return None

    if count == 1:
        nrows, ncols = 1, 1
    elif count == 2:
        nrows, ncols = 1, 2
    elif count <= 4:
        nrows, ncols = 2, 2
    else:
        nrows, ncols = 2, 3

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(6.2 * ncols, 4.4 * nrows),
        dpi=150,
        squeeze=False,
    )
    flat_axes = axes.flatten()

    for idx, rec in enumerate(chosen):
        render_chart_to_axis(df, rec, flat_axes[idx], color_idx=idx)

    for idx in range(count, len(flat_axes)):
        flat_axes[idx].set_visible(False)

    fig.suptitle(
        f"{dataset_name} — Dashboard ({count} Charts)",
        fontsize=15,
        fontweight="bold",
        color=TEXT_COLOR,
        y=1.01,
    )
    fig.tight_layout()
    out_path = os.path.join(out_dir, "dashboard.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def load_csv_prompt():
    """Prompt for a valid CSV file path until loaded cleanly."""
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
            print(f"Error: Failed to parse CSV ({exc}).")
            continue
        except (UnicodeDecodeError, OSError, ValueError) as exc:
            print(f"Error: Could not read CSV ({exc}).")
            continue

        if df.empty or len(df.columns) == 0:
            print("Error: CSV contains no data.")
            continue

        return abs_path, df


def print_column_summary(col_types):
    """Display detected and ignored column classifications."""
    print("\nDetected Column Types:")
    print(f"  - Numeric     : {', '.join(col_types['numeric']) or 'none'}")
    print(f"  - Categorical : {', '.join(col_types['categorical']) or 'none'}")
    print(f"  - Date        : {', '.join(col_types['date']) or 'none'}")
    if col_types["ignored"]:
        ignored_str = ", ".join(f"{c} ({reason})" for c, reason in col_types["ignored"])
        print(f"  - Ignored     : {ignored_str}")


def print_recommendations_menu(recommendations):
    """Print the numbered list of recommended charts plus A/D/Q options."""
    print("\nRecommended Charts:")
    print("-" * 70)
    for idx, rec in enumerate(recommendations, start=1):
        print(f"  [{idx:>2}] {rec['title']}")
        print(f"       {rec['reason']}")
    print("-" * 70)
    print("  [A]ll       Generate all recommended charts")
    print("  [D]ashboard Generate summary grid PNG (up to 6 charts)")
    print("  [Q]uit      Exit plotforge.py")


def parse_selection(raw_choice, total):
    """Parse user input into ('all',), ('dashboard',), ('quit',), or ('indices', list)."""
    cleaned = raw_choice.strip().lower()
    if cleaned in ("a", "all"):
        return "all", []
    if cleaned in ("d", "dashboard"):
        return "dashboard", []
    if cleaned in ("q", "quit", "exit"):
        return "quit", []

    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if not parts:
        return "invalid", []

    indices = []
    for part in parts:
        if not part.isdigit():
            return "invalid", []
        num = int(part)
        if num < 1 or num > total:
            return "invalid", []
        if num - 1 not in indices:
            indices.append(num - 1)
    return "indices", indices


def main():
    """Run the interactive plotforge.py chart recommender and generator."""
    print("=== plotforge.py — Charts That Choose Themselves ===")

    csv_path, df = load_csv_prompt()
    dataset_name = os.path.splitext(os.path.basename(csv_path))[0]
    charts_dir = os.path.join(os.path.dirname(csv_path), "charts")

    col_types = detect_column_types(df)
    print_column_summary(col_types)

    recommendations = recommend_charts(df, col_types)
    if not recommendations:
        print("\nNo plottable columns found (all columns were constant or ignored).")
        return

    while True:
        print_recommendations_menu(recommendations)
        choice = input("\nSelect chart number(s), [A]ll, [D]ashboard, or [Q]uit: ")
        action, indices = parse_selection(choice, len(recommendations))

        if action == "quit":
            print("Goodbye!")
            break
        if action == "invalid":
            print("Invalid selection. Enter chart number(s) (e.g. 1 or 1,3), A, D, or Q.")
            continue

        os.makedirs(charts_dir, exist_ok=True)
        saved_paths = []

        if action == "all":
            for idx, rec in enumerate(recommendations):
                saved_paths.append(save_single_chart(df, rec, charts_dir, color_idx=idx))
        elif action == "dashboard":
            dash_path = save_dashboard(df, recommendations, charts_dir, dataset_name)
            if dash_path:
                saved_paths.append(dash_path)
        elif action == "indices":
            for idx in indices:
                saved_paths.append(
                    save_single_chart(df, recommendations[idx], charts_dir, color_idx=idx)
                )

        print("\nSaved Chart(s):")
        for path in saved_paths:
            print(f"  - {path}")


if __name__ == "__main__":
    main()
