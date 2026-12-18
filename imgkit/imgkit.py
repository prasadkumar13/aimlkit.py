"""imgkit.py — Image Processing & Batch CV Pipeline with Pillow + NumPy (Day 16).

Provides image info, resizing, grayscale conversion, rotate/flip, brightness/
contrast, blur/sharpen, binary thresholding, NumPy 2D edge convolution, and
batch folder processing with before/after statistics.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

BASE_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = BASE_DIR / "outputs"
SUPPORTED_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})


def image_info(img: Image.Image) -> dict[str, Any]:
    """Return size, mode, and per-pixel min/max/mean summary."""
    arr = np.asarray(img)
    return {
        "size": img.size,
        "mode": img.mode,
        "shape": arr.shape,
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": round(float(arr.mean()), 2),
    }


def resize_image(img: Image.Image, scale: float | None = None, size: tuple[int, int] | None = None) -> Image.Image:
    """Resize by scale factor (e.g. 0.5) or explicit (width, height)."""
    if size is not None:
        target = size
    elif scale is not None:
        target = (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale))))
    else:
        raise ValueError("Provide either scale or size")
    return img.resize(target, Image.Resampling.LANCZOS)


def to_grayscale(img: Image.Image) -> Image.Image:
    """Convert image to single-channel mode 'L'."""
    return img.convert("L")


def threshold_image(img: Image.Image, cutoff: int = 128) -> Image.Image:
    """Convert image to pure binary black-and-white (pixel values strictly 0 or 255)."""
    gray = np.asarray(to_grayscale(img), dtype=np.uint8)
    binary = np.where(gray >= cutoff, 255, 0).astype(np.uint8)
    return Image.fromarray(binary, mode="L")


def adjust_brightness_contrast(img: Image.Image, brightness: float = 1.0, contrast: float = 1.0) -> Image.Image:
    """Adjust brightness and contrast factors (1.0 = unchanged)."""
    out = ImageEnhance.Brightness(img).enhance(brightness)
    return ImageEnhance.Contrast(out).enhance(contrast)


def apply_filter(img: Image.Image, kind: str = "blur") -> Image.Image:
    """Apply blur or sharpen filter via Pillow ImageFilter."""
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=1.5))
    if kind == "sharpen":
        return img.filter(ImageFilter.SHARPEN)
    raise ValueError(f"Unknown filter kind: {kind}")


def edge_detect_numpy(img: Image.Image) -> Image.Image:
    """Detect edges via vectorized 2D Sobel convolution in pure NumPy."""
    gray = np.asarray(to_grayscale(img), dtype=np.float32)
    padded = np.pad(gray, pad_width=1, mode="edge")
    # Vectorized 3x3 Sobel Gx and Gy convolutions without nested pixel loops
    gx = (
        -padded[:-2, :-2] + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2] + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2] + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
        + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    if mag.max() > 0:
        mag = (mag / mag.max()) * 255.0
    return Image.fromarray(mag.clip(0, 255).astype(np.uint8), mode="L")


def transform_image(img: Image.Image, rotate_deg: float = 0.0, flip_h: bool = False, flip_v: bool = False) -> Image.Image:
    """Rotate and/or flip an image."""
    out = img
    if flip_h:
        out = out.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if flip_v:
        out = out.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if rotate_deg:
        out = out.rotate(rotate_deg, expand=True)
    return out


def batch_process(
    in_dir: Path,
    out_dir: Path,
    scale: float = 0.5,
    grayscale: bool = True,
) -> list[dict[str, Any]]:
    """Process all images in in_dir and save outputs with before/after stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    for path in sorted(in_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        with Image.open(path) as img:
            before = image_info(img)
            proc = resize_image(img, scale=scale)
            if grayscale:
                proc = to_grayscale(proc)
            out_path = out_dir / f"{path.stem}_proc.png"
            proc.save(out_path)
            after = image_info(proc)
            reports.append({"file": path.name, "before": before, "after": after, "saved": str(out_path)})
    return reports


def make_gradient_rgb(width: int = 100, height: int = 80) -> Image.Image:
    """Create a synthetic (width x height) RGB gradient Image."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)
    bv = np.full((height, width), 128, dtype=np.uint8)
    return Image.fromarray(np.stack([xv, yv, bv], axis=-1), mode="RGB")


def run_self_test() -> None:
    """Run known-answer tests for grayscale, binary threshold, 50% resize, and edge detection."""
    print("=== imgkit Known-Answer Self-Test ===")
    src = make_gradient_rgb(100, 80)
    assert src.size == (100, 80) and src.mode == "RGB"

    gray = to_grayscale(src)
    assert gray.mode == "L" and gray.size == (100, 80)
    print(f"[PASS] Grayscale -> mode='{gray.mode}', size={gray.size}")

    bw = threshold_image(src, cutoff=128)
    unique_vals = set(np.unique(np.asarray(bw)).tolist())
    assert unique_vals.issubset({0, 255}) and len(unique_vals) == 2, f"Unexpected values: {unique_vals}"
    print(f"[PASS] Threshold -> unique pixel values={sorted(unique_vals)}")

    half = resize_image(src, scale=0.5)
    assert half.size == (50, 40), f"Expected (50, 40), got {half.size}"
    print(f"[PASS] Resize 50% -> size={half.size}")

    edges = edge_detect_numpy(src)
    assert edges.mode == "L" and edges.size == (100, 80)
    print(f"[PASS] NumPy Sobel edge detect -> mode='{edges.mode}', size={edges.size}, max={np.asarray(edges).max()}")
    print("ALL IMGKIT TESTS PASSED")


def interactive_menu() -> None:
    """Run interactive CLI menu for imgkit."""
    print("=== imgkit — Image Processing & Batch CV Pipeline ===")
    while True:
        print("\n[1] Inspect & process single image (grayscale, resize, threshold, edges)")
        print("[2] Batch process folder (resize + grayscale)")
        print("[3] Run known-answer self-test")
        print("[4] Exit")
        choice = input("Choose (1-4): ").strip()

        if choice == "1":
            p = Path(input("Image path (Enter for demo 100x80 gradient): ").strip().strip('"'))
            img = Image.open(p) if str(p) and p.is_file() else make_gradient_rgb(100, 80)
            before = image_info(img)
            print("Before:", before)
            op = input("Op [gray/resize50/thresh/edges/bright/blur/sharpen]: ").strip().lower()
            if op == "gray":
                out = to_grayscale(img)
            elif op == "resize50":
                out = resize_image(img, scale=0.5)
            elif op == "thresh":
                out = threshold_image(img)
            elif op == "edges":
                out = edge_detect_numpy(img)
            elif op == "bright":
                out = adjust_brightness_contrast(img, brightness=1.25, contrast=1.15)
            elif op == "blur":
                out = apply_filter(img, "blur")
            elif op == "sharpen":
                out = apply_filter(img, "sharpen")
            else:
                print("Unknown operation.")
                continue
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            out_path = OUTPUT_DIR / f"processed_{op}.png"
            out.save(out_path)
            print("After :", image_info(out), "->", out_path)
        elif choice == "2":
            in_dir = Path(input("Input folder: ").strip().strip('"'))
            out_dir = Path(input("Output folder: ").strip().strip('"'))
            if not in_dir.is_dir():
                print(f"Error: Folder not found: {in_dir}")
                continue
            reps = batch_process(in_dir, out_dir)
            print(f"Processed {len(reps)} image(s).")
            for r in reps:
                print(f"  {r['file']}: {r['before']['size']} -> {r['after']['size']} ({r['after']['mode']})")
        elif choice == "3":
            run_self_test()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice.")


def main() -> None:
    parser = argparse.ArgumentParser(description="imgkit — Image Processing with Pillow + NumPy")
    parser.add_argument("--self-test", action="store_true", help="Run known-answer tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
