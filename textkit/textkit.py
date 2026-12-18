"""textkit.py — NLP Text Cleaning, Readability & Sentiment Pipeline (Day 15).

Built-in stopword removal, punctuation/number cleaning, top-N word frequency,
Flesch readability estimate, lexicon sentiment scoring, and CSV export.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
from typing import Any

import pandas as pd

BASE_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = BASE_DIR / "outputs"

STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "here", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "just", "me", "more", "my", "no", "not", "of", "on", "or", "our",
    "out", "over", "she", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "too", "under",
    "up", "very", "was", "we", "were", "what", "when", "where", "which", "who",
    "will", "with", "would", "you", "your",
})

POSITIVE_WORDS: frozenset[str] = frozenset({
    "amazing", "awesome", "best", "brilliant", "clean", "cool", "enjoy",
    "excellent", "fantastic", "fast", "good", "great", "happy", "helpful",
    "impressive", "love", "loved", "nice", "outstanding", "perfect", "positive",
    "smart", "smooth", "strong", "super", "win", "winner", "wonderful",
})

NEGATIVE_WORDS: frozenset[str] = frozenset({
    "angry", "awful", "bad", "boring", "broken", "crash", "crashed", "dirty",
    "fail", "failed", "failure", "hate", "hated", "horrible", "lame", "mess",
    "negative", "poor", "problem", "sad", "slow", "terrible", "ugly", "useless",
    "waste", "weak", "worse", "worst", "wrong",
})


def clean_text(text: str, remove_numbers: bool = False) -> str:
    """Lowercase text and strip punctuation (optionally removing digits)."""
    lowered = text.lower()
    pattern = r"[^a-z\s]" if remove_numbers else r"[^a-z0-9\s]"
    cleaned = re.sub(pattern, " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: str, remove_stopwords: bool = True, remove_numbers: bool = False) -> list[str]:
    """Clean, split into tokens, and optionally remove English stopwords."""
    cleaned = clean_text(text, remove_numbers=remove_numbers)
    tokens = cleaned.split()
    if remove_stopwords:
        return [tok for tok in tokens if tok not in STOPWORDS]
    return tokens


def _count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def analyze_sentiment(text: str) -> dict[str, Any]:
    """Compute lexicon-based sentiment label and normalized score in [-1, 1]."""
    all_tokens = tokenize(text, remove_stopwords=False)
    pos_hits = [w for w in all_tokens if w in POSITIVE_WORDS]
    neg_hits = [w for w in all_tokens if w in NEGATIVE_WORDS]
    pos_count = len(pos_hits)
    neg_count = len(neg_hits)
    total_hits = pos_count + neg_count
    score = (pos_count - neg_count) / total_hits if total_hits > 0 else 0.0
    if score > 0.1:
        label = "positive"
    elif score < -0.1:
        label = "negative"
    else:
        label = "neutral"
    return {
        "label": label,
        "score": round(score, 4),
        "positive_hits": pos_hits,
        "negative_hits": neg_hits,
    }


def analyze_text(text: str, remove_numbers: bool = False) -> dict[str, Any]:
    """Run full cleaning, frequency, readability, and sentiment analysis on text."""
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    raw_words = re.findall(r"[a-zA-Z0-9']+", text)
    tokens = tokenize(text, remove_stopwords=True, remove_numbers=remove_numbers)
    freq = Counter(tokens)
    top_20 = freq.most_common(20)

    n_sentences = max(1, len(sentences))
    n_words = max(1, len(raw_words))
    n_syllables = sum(_count_syllables(w) for w in raw_words)
    flesch_ease = 206.835 - 1.015 * (n_words / n_sentences) - 84.6 * (n_syllables / n_words)

    return {
        "char_count": len(text),
        "sentence_count": len(sentences),
        "raw_word_count": len(raw_words),
        "filtered_tokens": tokens,
        "unique_token_count": len(freq),
        "top_20": top_20,
        "flesch_reading_ease": round(flesch_ease, 2),
        "sentiment": analyze_sentiment(text),
        "cleaned_text": " ".join(tokens),
    }


def export_analysis(report: dict[str, Any], stem: str, out_dir: Path = OUTPUT_DIR) -> tuple[Path, Path]:
    """Export cleaned token stream (.txt) and top word frequencies (.csv)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_path = out_dir / f"{stem}_cleaned.txt"
    freq_path = out_dir / f"{stem}_freq.csv"
    clean_path.write_text(report["cleaned_text"], encoding="utf-8")
    pd.DataFrame(report["top_20"], columns=["word", "count"]).to_csv(freq_path, index=False)
    return clean_path, freq_path


def run_self_test() -> None:
    """Run known-answer tokenization, frequency, and sentiment tests."""
    print("=== textkit Known-Answer Self-Test ===")

    sample = "The cat sat. The cat ran fast! Dogs bark."
    rep = analyze_text(sample)
    tokens = rep["filtered_tokens"]
    counts = dict(rep["top_20"])
    expected_tokens = ["cat", "sat", "cat", "ran", "fast", "dogs", "bark"]
    assert tokens == expected_tokens, f"Unexpected tokens: {tokens}"
    assert rep["top_20"][0] == ("cat", 2), f"Unexpected top word: {rep['top_20'][0]}"
    assert counts["sat"] == 1 and counts["dogs"] == 1
    print(f"[PASS] Tokenization + stopwords: {tokens} | top='{rep['top_20'][0][0]}' ({rep['top_20'][0][1]})")

    pos_sent = analyze_sentiment("I love this great amazing product")
    neg_sent = analyze_sentiment("bad terrible awful")
    assert pos_sent["label"] == "positive" and pos_sent["score"] > 0
    assert neg_sent["label"] == "negative" and neg_sent["score"] < 0
    print(f"[PASS] Sentiment: positive={pos_sent['label']} ({pos_sent['score']}), negative={neg_sent['label']} ({neg_sent['score']})")
    print("ALL TEXTKIT TESTS PASSED")


def interactive_menu() -> None:
    """Run interactive CLI menu for textkit."""
    print("=== textkit — Text Cleaning & NLP Pipeline ===")
    while True:
        print("\n[1] Analyze a .txt file (clean, stats, top 20, readability, sentiment)")
        print("[2] Analyze raw text from prompt")
        print("[3] Run known-answer self-test")
        print("[4] Exit")
        choice = input("Choose (1-4): ").strip()

        if choice in ("1", "2"):
            if choice == "1":
                p = Path(input("Path to .txt file: ").strip().strip('"'))
                if not p.is_file():
                    print(f"Error: File not found: {p}")
                    continue
                raw = p.read_text(encoding="utf-8")
                stem = p.stem
            else:
                raw = input("Enter text: ")
                stem = "prompt_text"
            rm_nums = input("Remove numbers? (y/n): ").strip().lower() == "y"
            rep = analyze_text(raw, remove_numbers=rm_nums)
            print(
                f"Chars: {rep['char_count']} | Sentences: {rep['sentence_count']} | "
                f"Words: {rep['raw_word_count']} | Unique filtered: {rep['unique_token_count']} | "
                f"Readability (Flesch): {rep['flesch_reading_ease']}"
            )
            print(f"Sentiment: {rep['sentiment']['label']} (score={rep['sentiment']['score']})")
            print("Top words:", rep["top_20"][:10])
            clean_p, freq_p = export_analysis(rep, stem)
            print(f"Exported -> {clean_p}, {freq_p}")
        elif choice == "3":
            run_self_test()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice.")


def main() -> None:
    parser = argparse.ArgumentParser(description="textkit — Text Cleaning & Analysis")
    parser.add_argument("--self-test", action="store_true", help="Run known-answer tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
