"""
Alpha Vantage news/sentiment fetch (crypto + macro). Optional: if no API
key is configured, this module returns an empty result set and the rest of
the pipeline just runs on technicals + Groq's own reasoning.
"""
import logging
import time
from typing import List, Optional

import httpx

from . import config

log = logging.getLogger("news")

_cache = {"crypto": {"ts": 0, "articles": []}, "macro": {"ts": 0, "articles": []}}
NEWS_URL = "https://www.alphavantage.co/query"

# Tracks live online/offline status for the dashboard's API status panel.
_status = {"online": None, "detail": "not yet checked", "ts": 0}


def get_status() -> dict:
    return dict(_status)


async def _fetch(params: dict) -> List[dict]:
    if not config.ALPHA_VANTAGE_API_KEY:
        return []
    params = {**params, "apikey": config.ALPHA_VANTAGE_API_KEY}
    now = time.time()
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            resp = await client.get(NEWS_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:  # noqa: BLE001
        log.warning("Alpha Vantage request failed: %s", exc)
        _status.update(online=False, detail=str(exc), ts=now)
        return []

    if "feed" not in data:
        # Rate limited, bad key, or no matching articles -- degrade gracefully.
        log.info("Alpha Vantage response had no 'feed': %s", str(data)[:200])
        _status.update(online=False, detail=str(data)[:200], ts=now)
        return []
    _status.update(online=True, detail="ok", ts=now)
    return data["feed"][:10]


async def get_crypto_news(force: bool = False) -> List[dict]:
    entry = _cache["crypto"]
    if not force and time.time() - entry["ts"] < config.NEWS_REFRESH_SECONDS:
        return entry["articles"]
    articles = await _fetch({"function": "NEWS_SENTIMENT", "tickers": "CRYPTO:BTC", "limit": 20})
    if articles:
        entry.update(ts=time.time(), articles=articles)
    return entry["articles"]


async def get_macro_news(force: bool = False) -> List[dict]:
    entry = _cache["macro"]
    if not force and time.time() - entry["ts"] < config.NEWS_REFRESH_SECONDS:
        return entry["articles"]
    articles = await _fetch({
        "function": "NEWS_SENTIMENT",
        "topics": "economy_macro,economy_monetary,financial_markets",
        "limit": 20,
    })
    if articles:
        entry.update(ts=time.time(), articles=articles)
    return entry["articles"]


def articles_to_text(articles: List[dict], limit: int = 8) -> str:
    if not articles:
        return "(no recent articles available)"
    chunks = []
    for a in articles[:limit]:
        chunks.append(
            f"Title: {a.get('title')}\n"
            f"Source: {a.get('source')}\n"
            f"Time: {a.get('time_published')}\n"
            f"Summary: {a.get('summary', '')[:400]}\n---"
        )
    return "\n".join(chunks)
