# textkit (Day 15) — Text Cleaning & Analysis

Full NLP preprocessing pipeline with built-in English stopword removal, top-20 word frequencies, Flesch readability estimation, lexicon sentiment scoring, and CSV export.

## Features

- Loads `.txt` files or prompt input, cleans punctuation/digits, removes built-in stopwords
- Sentence/word/character counts + Flesch Reading Ease score
- Built-in positive/negative lexicon sentiment scorer
- Exports cleaned text and frequency table CSV (`outputs/`)

## How to Run

```bash
python textkit.py
python textkit.py --self-test
```
