"""scrapekit.py — Respectful Web Scraper to CSV (Day 12).

Polite HTTP scraping toolkit with custom User-Agent, robots.txt checking,
rate-limited delays, exponential backoff retries, link/heading extraction,
HTML snapshots, and table-to-CSV export.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup
import pandas as pd
import requests

USER_AGENT: str = "aimlkit-scrapekit/1.0 (+https://github.com/prasadkumar13/aimlkit.py)"
REQUEST_DELAY_SEC: float = 1.0
REQUEST_TIMEOUT_SEC: float = 10.0
MAX_RETRIES: int = 3
OUTPUT_DIR: Path = Path(__file__).resolve().parent / "outputs"


def check_robots_txt(url: str, user_agent: str = USER_AGENT, timeout: float = 5.0) -> tuple[bool, str]:
    """Fetch and evaluate robots.txt for the given URL."""
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        return False, "Invalid URL (missing scheme or host)"
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    try:
        resp = requests.get(robots_url, headers={"User-Agent": user_agent}, timeout=timeout)
        if resp.status_code == 404:
            return True, f"No robots.txt at {robots_url} (404 — crawling allowed by default)"
        if resp.status_code >= 400:
            return False, f"robots.txt returned HTTP {resp.status_code}"
        rp.parse(resp.text.splitlines())
        allowed = rp.can_fetch(user_agent, url)
        status = "ALLOWED" if allowed else "DISALLOWED"
        return allowed, f"{robots_url} -> {status}"
    except requests.RequestException as exc:
        return True, f"Could not reach {robots_url} ({exc}); proceeding cautiously"


def fetch_html(
    url: str,
    delay_sec: float = REQUEST_DELAY_SEC,
    retries: int = MAX_RETRIES,
    timeout: float = REQUEST_TIMEOUT_SEC,
) -> tuple[str, int]:
    """Fetch HTML with polite delay and exponential backoff retries."""
    headers = {"User-Agent": USER_AGENT}
    last_exc: Exception | None = None
    for attempt in range(retries):
        if attempt > 0 or delay_sec > 0:
            time.sleep(delay_sec if attempt == 0 else delay_sec * (2 ** attempt))
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                continue
            resp.raise_for_status()
            return resp.text, resp.status_code
        except requests.RequestException as exc:
            last_exc = exc
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_exc}")


def extract_tables(soup: BeautifulSoup) -> list[pd.DataFrame]:
    """Extract all HTML <table> elements into pandas DataFrames without requiring lxml."""
    tables: list[pd.DataFrame] = []
    for table in soup.find_all("table"):
        rows_data: list[list[str]] = []
        headers: list[str] | None = None

        thead = table.find("thead")
        if thead:
            header_cells = thead.find_all(["th", "td"])
            if header_cells:
                headers = [c.get_text(strip=True) for c in header_cells]

        for tr in table.find_all("tr"):
            if thead and tr.find_parent("thead") is not None:
                continue
            ths = tr.find_all("th")
            tds = tr.find_all("td")
            if headers is None and ths and not tds:
                headers = [th.get_text(strip=True) for th in ths]
                continue
            cells = tr.find_all(["td", "th"])
            if cells:
                rows_data.append([c.get_text(strip=True) for c in cells])

        if rows_data:
            if headers and len(headers) == len(rows_data[0]):
                tables.append(pd.DataFrame(rows_data, columns=headers))
            else:
                tables.append(pd.DataFrame(rows_data))
    return tables


def parse_html_report(html: str, base_url: str = "") -> dict[str, Any]:
    """Parse HTML for title, headings, links, and tables."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else "(no title)"
    headings = [
        (tag.name, tag.get_text(strip=True))
        for tag in soup.find_all(["h1", "h2", "h3"])
    ]
    links = [
        {
            "text": a.get_text(strip=True),
            "href": urljoin(base_url, a["href"]) if base_url else a["href"],
        }
        for a in soup.find_all("a", href=True)
    ]
    tables = extract_tables(soup)
    return {
        "title": title,
        "headings": headings,
        "links": links,
        "tables": tables,
    }


def scrape_url(url: str, out_dir: Path = OUTPUT_DIR, respect_robots: bool = True) -> dict[str, Any]:
    """Respectful end-to-end scrape: robots check, fetch, snapshot, tables & links export."""
    allowed, robots_msg = check_robots_txt(url)
    if respect_robots and not allowed:
        raise PermissionError(f"Blocked by robots.txt: {robots_msg}")

    html, status_code = fetch_html(url)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = urlparse(url).netloc.replace(":", "_") or "page"
    html_path = out_dir / f"{stem}_snapshot.html"
    html_path.write_text(html, encoding="utf-8")

    parsed = parse_html_report(html, base_url=url)
    table_paths: list[Path] = []
    for idx, df in enumerate(parsed["tables"], start=1):
        csv_path = out_dir / f"{stem}_table_{idx}.csv"
        df.to_csv(csv_path, index=False)
        table_paths.append(csv_path)

    links_path = out_dir / f"{stem}_links.csv"
    pd.DataFrame(parsed["links"]).to_csv(links_path, index=False)

    return {
        "url": url,
        "status_code": status_code,
        "robots_check": robots_msg,
        "title": parsed["title"],
        "headings": parsed["headings"],
        "link_count": len(parsed["links"]),
        "table_count": len(parsed["tables"]),
        "html_snapshot": str(html_path),
        "table_paths": [str(p) for p in table_paths],
        "links_path": str(links_path),
    }


def run_self_test() -> None:
    """Run known-answer tests on local 3x3 HTML table and https://example.com."""
    print("=== scrapekit Known-Answer Self-Test ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Local 3x3 HTML table extraction + heading/link check
    local_html = Path(__file__).resolve().parent.parent / "tests" / "sample_table.html"
    html_text = local_html.read_text(encoding="utf-8")
    parsed = parse_html_report(html_text)
    assert parsed["title"] == "Sample Table Test"
    assert len(parsed["headings"]) == 1
    assert len(parsed["links"]) >= 1
    assert len(parsed["tables"]) == 1
    df = parsed["tables"][0]
    assert df.shape == (3, 3), f"Expected 3x3 table, got {df.shape}"
    out_csv = OUTPUT_DIR / "selftest_table.csv"
    df.to_csv(out_csv, index=False)
    df_reloaded = pd.read_csv(out_csv)
    assert list(df_reloaded.columns) == ["Name", "Subject", "Score"]
    assert df_reloaded.iloc[0].to_dict() == {"Name": "Aarav", "Subject": "Math", "Score": 92}
    assert df_reloaded.iloc[2].to_dict() == {"Name": "Kabir", "Subject": "AI", "Score": 95}
    out_csv.unlink(missing_ok=True)
    print(
        f"[PASS] Local HTML (3x3 table + 1 heading + 1 link) -> CSV exact match "
        f"({df.shape}, rows={df.to_dict('records')})"
    )

    # 2. Live fetch of https://example.com
    try:
        rep = scrape_url("https://example.com", out_dir=OUTPUT_DIR)
        assert rep["title"] == "Example Domain", f"Unexpected title: {rep['title']}"
        print(
            f"[PASS] https://example.com -> title='{rep['title']}', "
            f"headings={len(rep['headings'])}, links={rep['link_count']}, "
            f"robots='{rep['robots_check']}'"
        )
        for p in [rep["html_snapshot"], rep["links_path"], *rep["table_paths"]]:
            Path(p).unlink(missing_ok=True)
    except requests.RequestException as exc:
        print(f"[WARN] Network unavailable for https://example.com ({exc})")

    print("ALL SCRAPEKIT TESTS PASSED")


def interactive_menu() -> None:
    """Run interactive CLI menu for scrapekit."""
    print("=== scrapekit — Respectful Web Scraper to CSV ===")
    while True:
        print("\n[1] Scrape a URL (robots check, snapshot, links + tables CSV)")
        print("[2] Parse tables from a local HTML file")
        print("[3] Run known-answer self-test")
        print("[4] Exit")
        choice = input("Choose (1-4): ").strip()

        if choice == "1":
            url = input("Enter URL (e.g. https://example.com): ").strip()
            if not url:
                continue
            try:
                rep = scrape_url(url)
                print(f"Title    : {rep['title']}")
                print(f"Robots   : {rep['robots_check']}")
                print(f"Headings : {len(rep['headings'])}")
                print(f"Links    : {rep['link_count']} -> {rep['links_path']}")
                print(f"Tables   : {rep['table_count']} -> {rep['table_paths']}")
                print(f"Snapshot : {rep['html_snapshot']}")
            except Exception as exc:
                print(f"Scrape error: {exc}")
        elif choice == "2":
            html_in = input("Enter local HTML file path: ").strip().strip('"')
            p = Path(html_in)
            if not p.is_file():
                print(f"Error: File not found: {p}")
                continue
            parsed = parse_html_report(p.read_text(encoding="utf-8"))
            print(f"Title: {parsed['title']} | Headings: {len(parsed['headings'])} | Tables: {len(parsed['tables'])}")
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            for idx, df in enumerate(parsed["tables"], start=1):
                out_csv = OUTPUT_DIR / f"{p.stem}_table_{idx}.csv"
                df.to_csv(out_csv, index=False)
                print(f"  Saved table {idx} ({df.shape}) -> {out_csv}")
        elif choice == "3":
            run_self_test()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice.")


def main() -> None:
    parser = argparse.ArgumentParser(description="scrapekit — Respectful Web Scraper to CSV")
    parser.add_argument("--self-test", action="store_true", help="Run known-answer tests")
    parser.add_argument("--url", type=str, help="Scrape a URL directly")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    elif args.url:
        rep = scrape_url(args.url)
        print(rep)
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
