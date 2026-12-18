"""vectorkit.py — Vector Operations, TF-IDF Mini Semantic Search & PCA Plot (Day 19).

Implements core vector arithmetic, cosine similarity, scikit-learn TF-IDF
sentence embeddings, ranked semantic search, and 2D PCA visualization.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

BASE_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = BASE_DIR / "outputs"


def vector_add(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> np.ndarray:
    """Element-wise addition of two equal-length vectors."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape:
        raise ValueError(f"Vector shape mismatch: {va.shape} vs {vb.shape}")
    return va + vb


def vector_dot(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """Dot product of two vectors."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape:
        raise ValueError(f"Vector shape mismatch: {va.shape} vs {vb.shape}")
    return float(np.dot(va, vb))


def vector_magnitude(a: list[float] | np.ndarray) -> float:
    """Euclidean L2 norm of a vector."""
    va = np.asarray(a, dtype=np.float64)
    return float(np.linalg.norm(va))


def cosine_similarity(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    """Cosine similarity between two vectors in [-1, 1]."""
    mag_a = vector_magnitude(a)
    mag_b = vector_magnitude(b)
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return vector_dot(a, b) / (mag_a * mag_b)


def semantic_search(
    corpus: list[str],
    query: str,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Vectorize corpus + query with TF-IDF and rank sentences by cosine similarity."""
    if not corpus:
        raise ValueError("Corpus must not be empty.")
    vectorizer = TfidfVectorizer()
    doc_matrix = vectorizer.fit_transform(corpus)
    query_vec = vectorizer.transform([query])
    scores = sk_cosine_similarity(query_vec, doc_matrix).ravel()

    ranked_indices = np.argsort(scores)[::-1]
    if top_k is not None:
        ranked_indices = ranked_indices[:top_k]

    results = [
        {"rank": rank, "index": int(idx), "score": float(scores[idx]), "sentence": corpus[int(idx)]}
        for rank, idx in enumerate(ranked_indices, start=1)
    ]
    return {
        "query": query,
        "vocab_size": len(vectorizer.vocabulary_),
        "doc_matrix": doc_matrix.toarray(),
        "results": results,
    }


def save_pca_plot(doc_matrix: np.ndarray, labels: list[str], out_path: Path) -> Path:
    """Project sentence vectors to 2D via PCA and save a labeled scatter PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(doc_matrix)

    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150)
    ax.scatter(coords[:, 0], coords[:, 1], color="#2563EB", s=70, alpha=0.85, edgecolors="white")
    for idx, label in enumerate(labels):
        short = label if len(label) <= 34 else label[:31] + "..."
        ax.annotate(short, (coords[idx, 0], coords[idx, 1]), xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    ax.set_title("TF-IDF Sentence Embeddings (2D PCA Projection)", fontweight="bold")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_self_test() -> None:
    """Run known-answer tests for cosine similarity, TF-IDF search, and 2D PCA plot."""
    print("=== vectorkit Known-Answer Self-Test ===")

    sim_ortho = cosine_similarity([1, 0], [0, 1])
    sim_same = cosine_similarity([1, 1], [1, 1])
    assert abs(sim_ortho - 0.0) < 1e-9, f"Expected 0.0, got {sim_ortho}"
    assert abs(sim_same - 1.0) < 1e-9, f"Expected 1.0, got {sim_same}"
    print(f"[PASS] Cosine similarity: [1,0] vs [0,1] = {sim_ortho:.4f} | [1,1] vs [1,1] = {sim_same:.4f}")

    corpus = [
        "the cat sits on the mat",
        "dogs bark loudly",
        "a kitten sleeps on the rug",
    ]
    search = semantic_search(corpus, "cat on mat")
    top = search["results"][0]
    assert top["sentence"] == "the cat sits on the mat", f"Unexpected top match: {top}"
    assert top["score"] > search["results"][1]["score"]
    print(f"[PASS] Semantic search 'cat on mat' -> top='{top['sentence']}' (score={top['score']:.4f})")

    pca_png = OUTPUT_DIR / "_selftest_pca.png"
    save_pca_plot(search["doc_matrix"], corpus, pca_png)
    assert pca_png.exists() and pca_png.stat().st_size > 0
    pca_png.unlink(missing_ok=True)
    print("[PASS] 2D PCA scatter plot rendered and verified")
    print("ALL VECTORKIT TESTS PASSED")


def interactive_menu() -> None:
    """Run interactive CLI menu for vectorkit."""
    print("=== vectorkit — Vectors, TF-IDF Semantic Search & PCA ===")
    default_corpus = [
        "the cat sits on the mat",
        "dogs bark loudly",
        "a kitten sleeps on the rug",
        "machine learning models learn from data",
        "neural networks compute with matrices",
    ]
    corpus = list(default_corpus)

    while True:
        print("\n[1] Vector math (add, dot, magnitude, cosine similarity)")
        print("[2] Semantic search over sentences (TF-IDF + PCA plot)")
        print("[3] Set custom corpus sentences")
        print("[4] Run known-answer self-test")
        print("[5] Exit")
        choice = input("Choose (1-5): ").strip()

        if choice == "1":
            try:
                a = [float(x) for x in input("Vector A (comma-separated): ").split(",")]
                b = [float(x) for x in input("Vector B (comma-separated): ").split(",")]
                print("  A + B     :", vector_add(a, b).tolist())
                print("  A . B     :", vector_dot(a, b))
                print("  |A|, |B|  :", round(vector_magnitude(a), 4), round(vector_magnitude(b), 4))
                print("  cos(A, B) :", round(cosine_similarity(a, b), 4))
            except Exception as exc:
                print(f"Error: {exc}")
        elif choice == "2":
            q = input("Query sentence: ").strip()
            if not q:
                continue
            res = semantic_search(corpus, q)
            for item in res["results"]:
                print(f"  {item['rank']}. [{item['score']:.4f}] {item['sentence']}")
            out_p = save_pca_plot(res["doc_matrix"], corpus, OUTPUT_DIR / "pca_sentences.png")
            print(f"Saved 2D PCA scatter plot -> {out_p}")
        elif choice == "3":
            lines = input("Enter sentences separated by '|': ").strip()
            parts = [s.strip() for s in lines.split("|") if s.strip()]
            if len(parts) >= 2:
                corpus = parts
                print(f"Updated corpus ({len(corpus)} sentences).")
            else:
                print("Need at least 2 sentences for PCA.")
        elif choice == "4":
            run_self_test()
        elif choice == "5":
            print("Goodbye!")
            break
        else:
            print("Invalid choice.")


def main() -> None:
    parser = argparse.ArgumentParser(description="vectorkit — Vectors & Mini Semantic Search")
    parser.add_argument("--self-test", action="store_true", help="Run known-answer tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
