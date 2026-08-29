"""
Hybrid prediction engine: technical indicators produce the quantitative
core signal; Groq (LLM) adds a news/context-aware read and its own
per-horizon call, and the two are merged into one final decision.

If GROQ_API_KEY is not set, this degrades to technicals-only (Groq fields
come back NEUTRAL/0 confidence with a note), so the bot still runs.
"""
import json
import logging
import time
from typing import Dict, Optional

from . import config
from .indicators import TFReading

log = logging.getLogger("groq_engine")

_client = None
if config.GROQ_API_KEY:
    try:
        from groq import Groq
        _client = Groq(api_key=config.GROQ_API_KEY)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not init Groq client: %s", exc)
        _client = None

# Caches the last real Groq result so calls within
# GROQ_MIN_CALL_INTERVAL_SECONDS reuse it instead of hitting the API again.
_last_result = {"result": None, "ts": 0}

# Tracks live online/offline status for the dashboard's API status panel.
# Distinct from "is a key configured" -- this reflects whether the last
# actual call to Groq succeeded or failed.
_status = {"online": None, "detail": "not yet checked", "ts": 0}


def get_status() -> dict:
    return dict(_status)


SCHEMA_HINT = """
Return ONLY valid JSON (no markdown fences, no extra text) matching exactly this schema:
{
  "overall_bias": "UP" | "DOWN" | "NEUTRAL",
  "overall_confidence": <integer 0-100>,
  "horizon_predictions": [
    {"candles_ahead": 4, "approx_time_ahead": "1h", "bias": "UP"|"DOWN"|"NEUTRAL", "confidence": <0-100>, "rationale": "<one sentence>"},
    {"candles_ahead": 8, "approx_time_ahead": "2h", "bias": "UP"|"DOWN"|"NEUTRAL", "confidence": <0-100>, "rationale": "<one sentence>"},
    {"candles_ahead": 12, "approx_time_ahead": "3h", "bias": "UP"|"DOWN"|"NEUTRAL", "confidence": <0-100>, "rationale": "<one sentence>"}
  ],
  "major_reasons": ["<reason 1>", "<reason 2>", "<reason 3>"],
  "key_risks": ["<risk 1>", "<risk 2>"]
}
"""


def _build_prompt(symbol: str, tech_readings: Dict[str, TFReading], crypto_news_text: str,
                   macro_news_text: str) -> str:
    tech_summary = "\n".join(
        f"- {tf}: close={r.close:.2f}, RSI={r.rsi:.1f}, EMA9={r.ema_fast:.2f}, EMA21={r.ema_slow:.2f}, "
        f"MACD_hist={r.macd_hist:.4f}, ATR={r.atr:.2f}, indicator_bias={r.bias} (score {r.score:.2f})"
        for tf, r in tech_readings.items()
    )
    return f"""
You are a financial news and market-structure analysis component for {symbol}.
You are given ALREADY-COMPUTED technical indicators (do not recompute them,
just use them as ground truth) plus recent news. Blend them into a forward
view. This is NOT a trading order and NOT financial advice.

IMPORTANT:
- Do NOT invent news or price data not shown below.
- Do NOT claim certainty about future price.
- Base horizon predictions on the 15m timeframe (each step = one 15m candle),
  using 1H/4H as broader trend context.
- The horizon_predictions array must contain exactly three entries: 4 candles
  ahead (~1h), 8 candles ahead (~2h), 12 candles ahead (~3h). Do NOT predict
  only the next single candle.

TECHNICAL INDICATORS (already computed):
{tech_summary}

RECENT BTC/CRYPTO NEWS:
{crypto_news_text}

RECENT ECONOMIC/FINANCIAL NEWS:
{macro_news_text}

{SCHEMA_HINT}
"""


def _fallback_result(tech_bias: str, tech_score: float, reason: str) -> dict:
    conf = int(min(100, abs(tech_score) * 100))
    horizons = []
    for candles, label in zip(config.HORIZONS_CANDLES, ["1h", "2h", "3h"]):
        horizons.append({
            "candles_ahead": candles, "approx_time_ahead": label,
            "bias": tech_bias, "confidence": conf,
            "rationale": "Technical-only fallback (Groq unavailable/no key).",
        })
    return {
        "overall_bias": tech_bias,
        "overall_confidence": conf,
        "horizon_predictions": horizons,
        "major_reasons": [reason],
        "key_risks": ["Groq context layer not active — decision is technicals-only."],
        "source": "technical_fallback",
    }


async def get_hybrid_prediction(symbol: str, tech_readings: Dict[str, TFReading],
                                 combined_tech_bias: str, combined_tech_score: float,
                                 crypto_news_text: str, macro_news_text: str) -> dict:
    if _client is None:
        return _fallback_result(combined_tech_bias, combined_tech_score,
                                 "GROQ_API_KEY not configured.")

    now = time.time()
    if now - _last_result["ts"] < config.GROQ_MIN_CALL_INTERVAL_SECONDS:
        if _last_result["result"] is not None:
            cached = dict(_last_result["result"])
            cached["source"] = "groq_hybrid_cached"
            return cached
        return _fallback_result(combined_tech_bias, combined_tech_score,
                                 "Groq rate-limited; waiting out backoff interval.")

    prompt = _build_prompt(symbol, tech_readings, crypto_news_text, macro_news_text)
    try:
        response = _client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        raw_text = (response.choices[0].message.content or "").strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            if raw_text.lower().startswith("json"):
                raw_text = raw_text[4:].strip()
        parsed = json.loads(raw_text)
        parsed["source"] = "groq_hybrid"
        _last_result["result"] = parsed
        _last_result["ts"] = now
        _status.update(online=True, detail="ok", ts=now)
        return parsed
    except Exception as exc:  # noqa: BLE001
        log.warning("Groq call/parse failed (%s); falling back to technicals", exc)
        _status.update(online=False, detail=str(exc), ts=now)
        if "429" in str(exc) or "rate_limit" in str(exc).lower():
            # Don't hammer the API again next cycle during backoff -- wait
            # the same interval before trying again either way.
            _last_result["ts"] = now
        return _fallback_result(combined_tech_bias, combined_tech_score, f"Groq error: {exc}")


def merge_technical_and_groq(tech_bias: str, tech_score: float, groq_result: dict) -> dict:
    """
    Final decision = agreement check between technicals and Groq's
    overall_bias. When they agree, confidence is boosted; when they
    disagree, we fall back to NEUTRAL/low confidence (i.e. don't trade)
    rather than picking a side arbitrarily.
    """
    g_bias = groq_result.get("overall_bias", "NEUTRAL")
    g_conf = int(groq_result.get("overall_confidence", 0))
    tech_conf = int(min(100, abs(tech_score) * 100))

    if tech_bias == g_bias and tech_bias != "NEUTRAL":
        final_bias = tech_bias
        final_conf = int(min(100, 0.5 * tech_conf + 0.5 * g_conf + 10))  # small agreement bonus
        agreement = True
    elif tech_bias == "NEUTRAL" or g_bias == "NEUTRAL":
        final_bias = g_bias if tech_bias == "NEUTRAL" else tech_bias
        final_conf = int(0.5 * tech_conf + 0.5 * g_conf * 0.7)
        agreement = False
    else:
        final_bias = "NEUTRAL"
        final_conf = 0
        agreement = False

    return {
        "final_bias": final_bias,
        "final_confidence": final_conf,
        "technical_bias": tech_bias,
        "technical_confidence": tech_conf,
        "groq_bias": g_bias,
        "groq_confidence": g_conf,
        "agreement": agreement,
        "horizon_predictions": groq_result.get("horizon_predictions", []),
        "major_reasons": groq_result.get("major_reasons", []),
        "key_risks": groq_result.get("key_risks", []),
        "source": groq_result.get("source", "unknown"),
    }
