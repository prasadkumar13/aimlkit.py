"""probkit.py — Probability Simulator & Bayes Theorem Calculator (Day 18).

Compares Monte Carlo experiments against theoretical probabilities across coin/dice
convergence, Birthday Paradox, Monty Hall, and medical-test Bayes theorem, with
PNG chart export.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = BASE_DIR / "outputs"


def simulate_coin_convergence(trials: int = 10_000, seed: int = 42) -> dict[str, Any]:
    """Simulate fair coin flips and track running P(Heads) vs theoretical 0.5."""
    rng = np.random.default_rng(seed)
    flips = rng.integers(0, 2, size=trials)
    running_p = np.cumsum(flips) / np.arange(1, trials + 1)
    checkpoints = [c for c in (10, 100, 1000, 5000, 10_000, trials) if c <= trials]
    convergence = {int(c): float(running_p[c - 1]) for c in checkpoints}
    return {
        "trials": trials,
        "observed_p_heads": float(flips.mean()),
        "expected_p_heads": 0.5,
        "convergence": convergence,
        "running_p": running_p,
    }


def simulate_dice(trials: int = 10_000, seed: int = 42) -> dict[str, Any]:
    """Simulate fair 6-sided die rolls and compare observed vs 1/6 expected frequency."""
    rng = np.random.default_rng(seed)
    rolls = rng.integers(1, 7, size=trials)
    probs = {face: float(np.mean(rolls == face)) for face in range(1, 7)}
    return {"trials": trials, "observed_probs": probs, "expected_prob": round(1.0 / 6.0, 4)}


def simulate_birthday_paradox(group_size: int = 23, trials: int = 5000, seed: int = 42) -> dict[str, Any]:
    """Estimate probability that >= 2 people in a group share a birthday."""
    rng = np.random.default_rng(seed)
    matches = 0
    for _ in range(trials):
        days = rng.integers(0, 365, size=group_size)
        if len(np.unique(days)) < group_size:
            matches += 1
    p_sim = matches / trials

    # Exact theoretical probability
    no_match = 1.0
    for i in range(group_size):
        no_match *= (365 - i) / 365.0
    p_theory = 1.0 - no_match
    return {"group_size": group_size, "trials": trials, "simulated_p": p_sim, "theoretical_p": p_theory}


def simulate_monty_hall(trials: int = 10_000, seed: int = 42) -> dict[str, Any]:
    """Simulate Monty Hall game show comparing stay vs switch strategies."""
    rng = np.random.default_rng(seed)
    prizes = rng.integers(0, 3, size=trials)
    picks = rng.integers(0, 3, size=trials)
    # Staying wins iff initial pick == prize; switching wins iff initial pick != prize
    stay_wins = int(np.sum(picks == prizes))
    switch_wins = trials - stay_wins
    return {
        "trials": trials,
        "switch_win_rate": switch_wins / trials,
        "stay_win_rate": stay_wins / trials,
        "expected_switch": 2.0 / 3.0,
        "expected_stay": 1.0 / 3.0,
    }


def bayes_medical_test(
    base_rate: float = 0.01,
    sensitivity: float = 0.99,
    false_positive_rate: float = 0.05,
) -> dict[str, float]:
    """Compute posterior P(disease | positive test) via Bayes' theorem."""
    p_pos_given_dis = sensitivity
    p_pos_given_no_dis = false_positive_rate
    p_pos = p_pos_given_dis * base_rate + p_pos_given_no_dis * (1.0 - base_rate)
    posterior = (p_pos_given_dis * base_rate) / p_pos if p_pos > 0 else 0.0
    return {
        "base_rate": base_rate,
        "sensitivity": sensitivity,
        "false_positive_rate": false_positive_rate,
        "p_positive": p_pos,
        "posterior": posterior,
    }


def save_simulation_chart(coin_res: dict[str, Any], monty_res: dict[str, Any], out_path: Path) -> Path:
    """Save a 2-panel probability simulation chart (convergence + Monty Hall)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)

    running_p = coin_res["running_p"]
    ax1.plot(np.arange(1, len(running_p) + 1), running_p, color="#2563EB", linewidth=1.4, label="Observed P(Heads)")
    ax1.axhline(0.5, color="#EF4444", linestyle="--", linewidth=1.3, label="Theory (0.5)")
    ax1.set_xscale("log")
    ax1.set_ylim(0.2, 0.8)
    ax1.set_title("Coin Flip Convergence")
    ax1.set_xlabel("Trials (log scale)")
    ax1.set_ylabel("P(Heads)")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.5)

    strategies = ["Switch", "Stay"]
    rates = [monty_res["switch_win_rate"] * 100.0, monty_res["stay_win_rate"] * 100.0]
    bars = ax2.bar(strategies, rates, color=["#10B981", "#F59E0B"], width=0.5)
    ax2.set_ylim(0, 85)
    ax2.set_title(f"Monty Hall ({monty_res['trials']:,} Trials)")
    ax2.set_ylabel("Win Rate (%)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    for bar, r in zip(bars, rates):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, r + 1.8, f"{r:.1f}%", ha="center", fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_self_test() -> None:
    """Run known-answer tests for Monty Hall, Bayes theorem, Birthday Paradox, and chart export."""
    print("=== probkit Known-Answer Self-Test ===")

    mh = simulate_monty_hall(trials=10_000, seed=42)
    assert abs(mh["switch_win_rate"] - (2.0 / 3.0)) <= 0.02, f"Unexpected switch rate: {mh['switch_win_rate']}"
    assert abs(mh["stay_win_rate"] - (1.0 / 3.0)) <= 0.02, f"Unexpected stay rate: {mh['stay_win_rate']}"
    print(
        f"[PASS] Monty Hall (10,000 trials): switch={mh['switch_win_rate'] * 100:.2f}% (~66.7%), "
        f"stay={mh['stay_win_rate'] * 100:.2f}% (~33.3%)"
    )

    bayes = bayes_medical_test(base_rate=0.01, sensitivity=0.99, false_positive_rate=0.05)
    assert abs(bayes["posterior"] - (1.0 / 6.0)) < 1e-3, f"Unexpected posterior: {bayes['posterior']}"
    print(f"[PASS] Bayes medical test (1% base, 99% sens, 5% FP) -> P(disease|+)={bayes['posterior'] * 100:.2f}% (~16.7%)")

    coin = simulate_coin_convergence(trials=10_000, seed=42)
    assert abs(coin["observed_p_heads"] - 0.5) < 0.02
    print(f"[PASS] Coin convergence (10,000 flips) -> P(H)={coin['observed_p_heads']:.4f}")

    bday = simulate_birthday_paradox(group_size=23, trials=5000, seed=42)
    assert 0.45 <= bday["simulated_p"] <= 0.56
    print(f"[PASS] Birthday paradox (n=23) -> sim={bday['simulated_p'] * 100:.1f}%, theory={bday['theoretical_p'] * 100:.1f}%")

    chart_path = OUTPUT_DIR / "_selftest_probkit.png"
    save_simulation_chart(coin, mh, chart_path)
    assert chart_path.exists() and chart_path.stat().st_size > 0
    chart_path.unlink(missing_ok=True)
    print("[PASS] Simulation PNG chart generated and verified")
    print("ALL PROBKIT TESTS PASSED")


def interactive_menu() -> None:
    """Run interactive CLI menu for probkit."""
    print("=== probkit — Probability Simulator & Bayes Calculator ===")
    while True:
        print("\n[1] Coin & Dice convergence simulation")
        print("[2] Birthday Paradox simulation")
        print("[3] Monty Hall simulation (save chart)")
        print("[4] Bayes Theorem medical-test calculator")
        print("[5] Run known-answer self-test")
        print("[6] Exit")
        choice = input("Choose (1-6): ").strip()

        if choice == "1":
            n = int(input("Trials (Enter for 10000): ").strip() or "10000")
            c = simulate_coin_convergence(n)
            d = simulate_dice(n)
            print(f"Coin P(Heads)={c['observed_p_heads']:.4f} | Convergence={c['convergence']}")
            print(f"Dice observed={ {k: round(v, 4) for k, v in d['observed_probs'].items()} } (expected={d['expected_prob']})")
        elif choice == "2":
            k = int(input("Group size (Enter for 23): ").strip() or "23")
            res = simulate_birthday_paradox(group_size=k)
            print(f"Group {k}: simulated={res['simulated_p'] * 100:.2f}%, theory={res['theoretical_p'] * 100:.2f}%")
        elif choice == "3":
            n = int(input("Trials (Enter for 10000): ").strip() or "10000")
            c = simulate_coin_convergence(n)
            mh = simulate_monty_hall(n)
            out_p = save_simulation_chart(c, mh, OUTPUT_DIR / "simulation_chart.png")
            print(f"Switch={mh['switch_win_rate'] * 100:.2f}% | Stay={mh['stay_win_rate'] * 100:.2f}% -> saved {out_p}")
        elif choice == "4":
            br = float(input("Base rate (e.g. 0.01): ").strip() or "0.01")
            sens = float(input("Sensitivity (e.g. 0.99): ").strip() or "0.99")
            fp = float(input("False positive rate (e.g. 0.05): ").strip() or "0.05")
            b = bayes_medical_test(br, sens, fp)
            print(f"P(disease | positive) = {b['posterior'] * 100:.2f}%")
        elif choice == "5":
            run_self_test()
        elif choice == "6":
            print("Goodbye!")
            break
        else:
            print("Invalid choice.")


def main() -> None:
    parser = argparse.ArgumentParser(description="probkit — Probability Simulator")
    parser.add_argument("--self-test", action="store_true", help="Run known-answer tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
