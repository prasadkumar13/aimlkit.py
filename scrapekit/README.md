# scrapekit (Day 12) — Respectful Web Scraper to CSV

Reusable HTML scraper with built-in politeness (`robots.txt` check, custom `User-Agent`, 1s delay, exponential backoff retries).

## Features

- Checks `robots.txt` before fetching a URL
- Fetches HTML with timeout and retry/backoff via `requests`
- Extracts `<title>`, headings (`h1`–`h3`), links (`*_links.csv`), and HTML `<table>` elements (`*_table_N.csv`)
- Saves a raw HTML snapshot for reproducibility

## How to Run

```bash
python scrapekit.py
python scrapekit.py --self-test
```
