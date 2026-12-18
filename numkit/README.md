# numkit (Day 11) — NumPy Speed Lab, Matrix Toolkit & Image-as-Array

Demonstrates NumPy vectorization speedups, linear algebra on matrices, and RGB image tensor inspection.

## Features

1. **Speed Benchmark:** Computes sum of squares $1..10{,}000{,}000$ (`333333383333335000000`) via Python loop vs chunk-safe vectorized `uint64` NumPy and reports speedup.
2. **Matrix Toolkit:** Loads two CSV matrices (or built-in demo) and computes addition, matrix multiplication, transpose, determinant, inverse, and eigenvalues.
3. **Image-as-Array:** Loads any PNG or generates a `100x80` RGB gradient (`(80, 100, 3)`), prints per-channel min/max/mean/std, and exports a grayscale version.

## How to Run

```bash
python numkit.py
python numkit.py --self-test
```
