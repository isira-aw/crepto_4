"""
Hybrid prediction engine: technical indicators produce the quantitative
core signal; Gemini adds a news/context-aware read and its own per-horizon
call, and the two are merged into one final decision.

If GEMINI_API_KEY is not set, this degrades to technicals-only (Gemini
fields come back NEUTRAL/0 confidence with a note), so the bot still runs.
"""
import json
import logging
from typing import Dict, Optional

from . import config
from .indicators import TFReading

log = logging.getLogger("gemini_engine")

_client = None
if config.GEMINI_API_KEY:
    try:
        from google import genai
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not init Gemini client: %s", exc)
        _client = None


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
            "rationale": "Technical-only fallback (Gemini unavailable/no key).",
        })
    return {
        "overall_bias": tech_bias,
        "overall_confidence": conf,
        "horizon_predictions": horizons,
        "major_reasons": [reason],
        "key_risks": ["Gemini context layer not active — decision is technicals-only."],
        "source": "technical_fallback",
    }


async def get_hybrid_prediction(symbol: str, tech_readings: Dict[str, TFReading],
                                 combined_tech_bias: str, combined_tech_score: float,
                                 crypto_news_text: str, macro_news_text: str) -> dict:
    if _client is None:
        return _fallback_result(combined_tech_bias, combined_tech_score,
                                 "GEMINI_API_KEY not configured.")

    prompt = _build_prompt(symbol, tech_readings, crypto_news_text, macro_news_text)
    try:
        response = _client.models.generate_content(model=config.GEMINI_MODEL, contents=prompt)
        raw_text = (response.text or "").strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            if raw_text.lower().startswith("json"):
                raw_text = raw_text[4:].strip()
        parsed = json.loads(raw_text)
        parsed["source"] = "gemini_hybrid"
        return parsed
    except Exception as exc:  # noqa: BLE001
        log.warning("Gemini call/parse failed (%s); falling back to technicals", exc)
        return _fallback_result(combined_tech_bias, combined_tech_score, f"Gemini error: {exc}")


def merge_technical_and_gemini(tech_bias: str, tech_score: float, gemini_result: dict) -> dict:
    """
    Final decision = agreement check between technicals and Gemini's
    overall_bias. When they agree, confidence is boosted; when they
    disagree, we fall back to NEUTRAL/low confidence (i.e. don't trade)
    rather than picking a side arbitrarily.
    """
    g_bias = gemini_result.get("overall_bias", "NEUTRAL")
    g_conf = int(gemini_result.get("overall_confidence", 0))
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
        "gemini_bias": g_bias,
        "gemini_confidence": g_conf,
        "agreement": agreement,
        "horizon_predictions": gemini_result.get("horizon_predictions", []),
        "major_reasons": gemini_result.get("major_reasons", []),
        "key_risks": gemini_result.get("key_risks", []),
        "source": gemini_result.get("source", "unknown"),
    }
