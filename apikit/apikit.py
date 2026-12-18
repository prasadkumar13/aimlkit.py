"""apikit.py — Reusable HTTP API Client with Caching, Retries & Env-Var Auth (Day 13).

Supports GET requests with params/headers, disk response caching, 429/5xx
exponential backoff retries, env-var API keys, and GitHub + Open-Meteo demos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import requests

USER_AGENT: str = "aimlkit-apikit/1.0"
DEFAULT_TIMEOUT_SEC: float = 10.0
MAX_RETRIES: int = 3
RETRY_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
BHUBANESWAR_LAT: float = 20.2961
BHUBANESWAR_LON: float = 85.8245

BASE_DIR: Path = Path(__file__).resolve().parent
CACHE_DIR: Path = BASE_DIR / "cache"
OUTPUT_DIR: Path = BASE_DIR / "outputs"


def _cache_key(url: str, params: dict[str, Any] | None) -> str:
    payload = json.dumps({"url": url, "params": params or {}}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def api_get(
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    api_key_env: str | None = None,
    use_cache: bool = True,
    cache_dir: Path = CACHE_DIR,
    retries: int = MAX_RETRIES,
) -> dict[str, Any]:
    """Perform a GET request with disk caching, backoff retries, and optional env-var bearer key."""
    key = _cache_key(url, params)
    cache_file = cache_dir / f"{key}.json"

    if use_cache and cache_file.exists():
        t0 = time.perf_counter()
        cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
        return {
            "url": url,
            "status_code": cached_payload.get("status_code", 200),
            "cached": True,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "data": cached_payload["data"],
        }

    req_headers: dict[str, str] = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    if api_key_env:
        token = os.environ.get(api_key_env, "").strip()
        if token:
            req_headers["Authorization"] = f"Bearer {token}"

    t0 = time.perf_counter()
    last_exc: Exception | None = None
    for attempt in range(retries):
        if attempt > 0:
            time.sleep(0.5 * (2 ** (attempt - 1)))
        try:
            resp = requests.get(
                url, params=params, headers=req_headers, timeout=DEFAULT_TIMEOUT_SEC
            )
            if resp.status_code in RETRY_STATUS_CODES and attempt < retries - 1:
                continue
            resp.raise_for_status()
            data = resp.json()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if use_cache:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(
                    json.dumps({"status_code": resp.status_code, "data": data}, indent=2),
                    encoding="utf-8",
                )
            return {
                "url": resp.url,
                "status_code": resp.status_code,
                "cached": False,
                "elapsed_ms": elapsed_ms,
                "data": data,
            }
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
    raise RuntimeError(f"API GET failed for {url} after {retries} attempts: {last_exc}")


def fetch_github_user(username: str = "prasadkumar13", cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Fetch public GitHub profile JSON for username."""
    return api_get(f"https://api.github.com/users/{username}", cache_dir=cache_dir)


def fetch_github_repo(repo_slug: str = "prasadkumar13/aimlkit.py", cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Fetch public GitHub repository JSON for owner/repo."""
    return api_get(f"https://api.github.com/repos/{repo_slug}", cache_dir=cache_dir)


def fetch_bhubaneswar_weather(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """Fetch current weather for Bhubaneswar via Open-Meteo (no API key required)."""
    return api_get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": BHUBANESWAR_LAT,
            "longitude": BHUBANESWAR_LON,
            "current_weather": "true",
        },
        cache_dir=cache_dir,
    )


def save_json_pretty(data: Any, out_path: Path) -> Path:
    """Save JSON payload cleanly formatted with 2-space indentation."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out_path


def run_self_test() -> None:
    """Run known-answer tests for apikit (GitHub user, cache hit, Open-Meteo weather)."""
    print("=== apikit Known-Answer Self-Test ===")
    test_cache = CACHE_DIR / "_selftest"
    if test_cache.exists():
        for f in test_cache.glob("*.json"):
            f.unlink()

    # 1. GitHub API live + cache hit
    r1 = fetch_github_user("prasadkumar13", cache_dir=test_cache)
    assert r1["data"]["login"] == "prasadkumar13", f"Unexpected login: {r1['data'].get('login')}"
    assert r1["cached"] is False
    r2 = fetch_github_user("prasadkumar13", cache_dir=test_cache)
    assert r2["cached"] is True, "Second call was not served from cache!"
    assert r2["data"]["login"] == "prasadkumar13"
    print(
        f"[PASS] GitHub user 'prasadkumar13' -> login='{r1['data']['login']}' "
        f"(live={r1['elapsed_ms']:.1f}ms, cached={r2['elapsed_ms']:.2f}ms, cached_flag={r2['cached']})"
    )

    # 2. Open-Meteo Bhubaneswar weather
    w1 = fetch_bhubaneswar_weather(cache_dir=test_cache)
    temp = w1["data"]["current_weather"]["temperature"]
    assert isinstance(temp, (int, float)), f"Temperature not numeric: {temp!r}"
    print(f"[PASS] Open-Meteo Bhubaneswar weather -> temperature={temp} C (numeric)")

    # Clean up self-test cache
    if test_cache.exists():
        for f in test_cache.glob("*.json"):
            f.unlink()
        test_cache.rmdir()
    print("ALL APIKIT TESTS PASSED")


def interactive_menu() -> None:
    """Run interactive CLI menu for apikit."""
    print("=== apikit — Reusable API Client Toolkit ===")
    while True:
        print("\n[1] Demo: GitHub User / Repo lookup")
        print("[2] Demo: Open-Meteo Weather (Bhubaneswar)")
        print("[3] Custom GET request (optional env-var Bearer key)")
        print("[4] Clear cache")
        print("[5] Run known-answer self-test")
        print("[6] Exit")
        choice = input("Choose (1-6): ").strip()

        if choice == "1":
            target = input("Enter GitHub user or owner/repo (Enter for prasadkumar13): ").strip()
            target = target or "prasadkumar13"
            try:
                res = fetch_github_repo(target) if "/" in target else fetch_github_user(target)
                print(f"Status: {res['status_code']} | Cached: {res['cached']} | {res['elapsed_ms']:.1f}ms")
                print(json.dumps(res["data"], indent=2)[:1200])
                save_json_pretty(res["data"], OUTPUT_DIR / f"github_{target.replace('/', '_')}.json")
            except Exception as exc:
                print(f"Error: {exc}")
        elif choice == "2":
            try:
                res = fetch_bhubaneswar_weather()
                print(f"Status: {res['status_code']} | Cached: {res['cached']} | {res['elapsed_ms']:.1f}ms")
                print(json.dumps(res["data"], indent=2))
            except Exception as exc:
                print(f"Error: {exc}")
        elif choice == "3":
            url = input("URL: ").strip()
            env_name = input("Env var name for Bearer API key (Enter to skip): ").strip() or None
            if not url:
                continue
            try:
                res = api_get(url, api_key_env=env_name)
                print(f"Status: {res['status_code']} | Cached: {res['cached']} | {res['elapsed_ms']:.1f}ms")
                print(json.dumps(res["data"], indent=2)[:1200])
            except Exception as exc:
                print(f"Error: {exc}")
        elif choice == "4":
            if CACHE_DIR.exists():
                for f in CACHE_DIR.glob("*.json"):
                    f.unlink()
            print("Cache cleared.")
        elif choice == "5":
            run_self_test()
        elif choice == "6":
            print("Goodbye!")
            break
        else:
            print("Invalid choice.")


def main() -> None:
    parser = argparse.ArgumentParser(description="apikit — Reusable API Client Toolkit")
    parser.add_argument("--self-test", action="store_true", help="Run known-answer tests")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()
