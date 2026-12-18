# apikit (Day 13) — API Client Toolkit

Reusable HTTP JSON client with disk caching, 429/5xx exponential backoff retries, and environment-variable API key safety.

## Features

- `GET` requests with custom params, headers, and env-var Bearer tokens (never hardcoded)
- SHA-256 disk response cache (`cache/`) for instant repeat calls
- Built-in demos: GitHub public API (`prasadkumar13`) and Open-Meteo weather (Bhubaneswar)

## How to Run

```bash
python apikit.py
python apikit.py --self-test
```
