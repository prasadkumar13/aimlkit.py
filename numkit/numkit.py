"""numkit.py — NumPy Speed Lab, Matrix Toolkit, and Image-as-Array (Day 11).

Demonstrates why NumPy underpins pandas, scikit-learn, and PyTorch: vectorized
C loops, linear algebra operations, and RGB image tensor manipulation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

BENCHMARK_N: int = 10_000_000
CHUNK_SIZE: int = 50_000  # Keeps chunk uint64 sum < 5e18 (below uint64 max 1.84e19)
OUTPUT_DIR: Path = Path(__file__).resolve().parent / "outputs"


def benchmark_sum_of_squares(n: int = BENCHMARK_N) -> dict[str, Any]:
    """Compare Python loop vs vectorized NumPy for sum(1^2 .. n^2) with exact integer sum."""
    t0 = time.perf_counter()
    py_total = 0
    for i in range(1, n + 1):
        py_total += i * i
    py_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    arr = np.arange(1, n + 1, dtype=np.uint64)
    sq = arr * arr
    # Sum in chunks to prevent uint64 overflow (total ~3.33e20 > 2^64 - 1)
    np_total = sum(int(sq[start : start + CHUNK_SIZE].sum()) for start in range(0, n, CHUNK_SIZE))
    np_sec = time.perf_counter() - t1

    speedup = py_sec / np_sec if np_sec > 0 else float("inf")
    return {
        "n": n,
        "python_sum": py_total,
        "numpy_sum": np_total,
        "python_sec": py_sec,
        "numpy_sec": np_sec,
        "speedup": speedup,
    }


def load_matrix_csv(path: Path) -> np.ndarray:
    """Load a numeric 2D matrix from a CSV file."""
    return np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)


def analyze_matrices(mat_a: np.ndarray, mat_b: np.ndarray) -> dict[str, Any]:
    """Compute addition, matrix multiplication, transpose, determinant, inverse, eigenvalues."""
    result: dict[str, Any] = {
        "a_shape": mat_a.shape,
        "b_shape": mat_b.shape,
        "a_transpose": mat_a.T,
    }

    if mat_a.shape == mat_b.shape:
        result["add"] = mat_a + mat_b
    else:
        result["add"] = f"Shape mismatch: {mat_a.shape} vs {mat_b.shape}"

    if mat_a.shape[1] == mat_b.shape[0]:
        result["matmul"] = mat_a @ mat_b
    else:
        result["matmul"] = f"Incompatible shapes for A @ B: {mat_a.shape} vs {mat_b.shape}"

    if mat_a.shape[0] == mat_a.shape[1]:
        det_a = float(np.linalg.det(mat_a))
        result["det_a"] = det_a
        result["eigvals_a"] = np.linalg.eigvals(mat_a)
        if abs(det_a) > 1e-10:
            result["inv_a"] = np.linalg.inv(mat_a)
        else:
            result["inv_a"] = "Matrix A is singular (det ~ 0); inverse undefined."
    else:
        result["det_a"] = "Matrix A is not square."
        result["eigvals_a"] = "Matrix A is not square."
        result["inv_a"] = "Matrix A is not square."

    return result


def generate_gradient_image(width: int = 100, height: int = 80, out_path: Path | None = None) -> np.ndarray:
    """Generate a smooth RGB gradient array of shape (height, width, 3) and optionally save PNG."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)
    bv = np.full((height, width), 128, dtype=np.uint8)
    rgb = np.stack([xv, yv, bv], axis=-1)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb, mode="RGB").save(out_path)
    return rgb


def image_to_array_report(image_path: Path, gray_out_path: Path | None = None) -> dict[str, Any]:
    """Load an image as an RGB NumPy array, report channel stats, and save a grayscale PNG."""
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)

    channel_stats = {}
    for idx, name in enumerate(("R", "G", "B")):
        ch = arr[:, :, idx]
        channel_stats[name] = {
            "min": int(ch.min()),
            "max": int(ch.max()),
            "mean": float(ch.mean()),
            "std": float(ch.std()),
        }

    # Standard ITU-R BT.601 luma weights convert RGB tensor to 2D grayscale array
    gray_arr = (
        0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    ).clip(0, 255).astype(np.uint8)

    if gray_out_path is not None:
        gray_out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(gray_arr, mode="L").save(gray_out_path)

    return {
        "shape": arr.shape,
        "dtype": str(arr.dtype),
        "channel_stats": channel_stats,
        "gray_shape": gray_arr.shape,
        "gray_saved": str(gray_out_path) if gray_out_path else None,
    }


def run_self_test() -> None:
    """Run all known-answer tests for numkit."""
    print("=== numkit Known-Answer Self-Test ===")

    # 1. Sum of squares 1..10,000,000
    bench = benchmark_sum_of_squares(BENCHMARK_N)
    expected_sum = 333_333_383_333_335_000_000
    assert bench["python_sum"] == expected_sum, f"Python sum mismatch: {bench['python_sum']}"
    assert bench["numpy_sum"] == expected_sum, f"NumPy sum mismatch: {bench['numpy_sum']}"
    assert bench["numpy_sec"] < bench["python_sec"], "Expected NumPy to be faster than Python loop"
    print(
        f"[PASS] Sum of squares 1..{BENCHMARK_N:,} = {bench['numpy_sum']}\n"
        f"       Python: {bench['python_sec']:.4f}s | NumPy: {bench['numpy_sec']:.4f}s | "
        f"Speedup: {bench['speedup']:.1f}x"
    )

    # 2. Known-answer matrix math
    mat_a = np.array([[2.0, 1.0], [1.0, 3.0]])
    mat_b = np.array([[1.0, 2.0], [3.0, 4.0]])
    res = analyze_matrices(mat_a, mat_b)
    assert np.allclose(res["matmul"], [[5.0, 8.0], [10.0, 14.0]])
    assert np.isclose(res["det_a"], 5.0)
    assert np.allclose(res["inv_a"], [[0.6, -0.2], [-0.2, 0.4]])
    eig_sorted = np.sort(np.real(res["eigvals_a"]))[::-1]
    assert np.allclose(eig_sorted, [3.61803399, 1.38196601], atol=1e-3)
    print(
        f"[PASS] Matrix ops: A@B={res['matmul'].tolist()}, det(A)={res['det_a']:.1f}, "
        f"inv(A)={np.round(res['inv_a'], 3).tolist()}, eig={np.round(eig_sorted, 3).tolist()}"
    )

    # 3. Gradient image 100x80 -> shape (80, 100, 3) + grayscale save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    grad_path = OUTPUT_DIR / "selftest_gradient.png"
    gray_path = OUTPUT_DIR / "selftest_gradient_gray.png"
    generate_gradient_image(100, 80, out_path=grad_path)
    img_rep = image_to_array_report(grad_path, gray_out_path=gray_path)
    assert img_rep["shape"] == (80, 100, 3), f"Unexpected image shape: {img_rep['shape']}"
    assert img_rep["gray_shape"] == (80, 100)
    assert gray_path.exists()
    print(f"[PASS] Gradient 100x80 -> array shape {img_rep['shape']}, RGB means: "
          f"R={img_rep['channel_stats']['R']['mean']:.1f}, "
          f"G={img_rep['channel_stats']['G']['mean']:.1f}, "
          f"B={img_rep['channel_stats']['B']['mean']:.1f}, gray saved={gray_path.name}")

    # Clean up self-test temp files
    grad_path.unlink(missing_ok=True)
    gray_path.unlink(missing_ok=True)
    print("ALL NUMKIT TESTS PASSED")


def interactive_menu() -> None:
    """Run interactive CLI menu for numkit."""
    print("=== numkit — NumPy Speed Lab & Matrix Toolkit ===")
    while True:
        print("\n[1] Benchmark sum of squares (1..10M: Python vs NumPy)")
        print("[2] Matrix toolkit (load two CSV matrices or use demo)")
        print("[3] Image-as-array (load PNG or generate 100x80 gradient)")
        print("[4] Run known-answer self-test")
        print("[5] Exit")
        choice = input("Choose (1-5): ").strip()

        if choice == "1":
            bench = benchmark_sum_of_squares()
            print(f"Python sum : {bench['python_sum']} ({bench['python_sec']:.4f}s)")
            print(f"NumPy sum  : {bench['numpy_sum']} ({bench['numpy_sec']:.4f}s)")
            print(f"Speedup    : {bench['speedup']:.1f}x faster")
        elif choice == "2":
            p_a = input("CSV path for Matrix A (Enter for demo [[2,1],[1,3]]): ").strip().strip('"')
            p_b = input("CSV path for Matrix B (Enter for demo [[1,2],[3,4]]): ").strip().strip('"')
            try:
                mat_a = load_matrix_csv(Path(p_a)) if p_a else np.array([[2.0, 1.0], [1.0, 3.0]])
                mat_b = load_matrix_csv(Path(p_b)) if p_b else np.array([[1.0, 2.0], [3.0, 4.0]])
            except Exception as exc:
                print(f"Error loading CSV matrix: {exc}")
                continue
            res = analyze_matrices(mat_a, mat_b)
            for k, v in res.items():
                print(f"  {k}: {v.tolist() if isinstance(v, np.ndarray) else v}")
        elif choice == "3":
            img_in = input("PNG path (Enter to generate 100x80 gradient): ").strip().strip('"')
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            if not img_in:
                src = OUTPUT_DIR / "gradient_100x80.png"
                generate_gradient_image(100, 80, out_path=src)
            else:
                src = Path(img_in)
                if not src.is_file():
                    print(f"Error: File not found: {src}")
                    continue
            gray_out = OUTPUT_DIR / f"{src.stem}_gray.png"
            rep = image_to_array_report(src, gray_out_path=gray_out)
            print(f"Shape: {rep['shape']} ({rep['dtype']})")
            for ch, st in rep["channel_stats"].items():
                print(f"  {ch}: min={st['min']}, max={st['max']}, mean={st['mean']:.2f}, std={st['std']:.2f}")
            print(f"Saved grayscale -> {gray_out}")
        elif choice == "4":
            run_self_test()
        elif choice == "5":
            print("Goodbye!")
            break
        else:
            print("Invalid choice.")


def main() -> None:
    parser = argparse.ArgumentParser(description="numkit — NumPy Speed Lab & Matrix Toolkit")
    parser.add_argument("--self-test", action="store_true", help="Run known-answer tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
