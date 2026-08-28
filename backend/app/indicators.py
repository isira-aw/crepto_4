"""
Technical indicator engine: turns raw OHLCV candles into a directional
signal + confidence per timeframe, and provides ATR for risk sizing.
"""
from dataclasses import dataclass
from typing import Dict

import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import AverageTrueRange


@dataclass
class TFReading:
    timeframe: str
    close: float
    rsi: float
    ema_fast: float
    ema_slow: float
    macd: float
    macd_signal: float
    macd_hist: float
    atr: float
    bias: str  # UP / DOWN / NEUTRAL
    score: float  # -1..1, how strongly indicators lean in `bias` direction


def _bias_from_signals(ema_fast, ema_slow, rsi, macd_hist) -> tuple[str, float]:
    votes = 0.0
    total = 3.0

    # EMA crossover / trend
    if ema_fast > ema_slow:
        votes += 1
    elif ema_fast < ema_slow:
        votes -= 1

    # RSI momentum (avoid over-weighting extreme overbought/oversold as pure reversal)
    if rsi >= 55:
        votes += 1
    elif rsi <= 45:
        votes -= 1

    # MACD histogram direction
    if macd_hist > 0:
        votes += 1
    elif macd_hist < 0:
        votes -= 1

    score = votes / total  # -1..1
    if score > 0.15:
        bias = "UP"
    elif score < -0.15:
        bias = "DOWN"
    else:
        bias = "NEUTRAL"
    return bias, score


def analyze_timeframe(df: pd.DataFrame, label: str) -> TFReading:
    """df must have columns open/high/low/close/volume, sorted ascending by time."""
    if len(df) < 30:
        raise ValueError(f"Not enough candles for {label} analysis (need >=30, got {len(df)})")

    close = df["close"]
    high = df["high"]
    low = df["low"]

    rsi = RSIIndicator(close=close, window=14).rsi().iloc[-1]
    ema_fast = EMAIndicator(close=close, window=9).ema_indicator().iloc[-1]
    ema_slow = EMAIndicator(close=close, window=21).ema_indicator().iloc[-1]
    macd_ind = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    macd = macd_ind.macd().iloc[-1]
    macd_signal = macd_ind.macd_signal().iloc[-1]
    macd_hist = macd_ind.macd_diff().iloc[-1]
    atr = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range().iloc[-1]

    bias, score = _bias_from_signals(ema_fast, ema_slow, rsi, macd_hist)

    return TFReading(
        timeframe=label,
        close=float(close.iloc[-1]),
        rsi=float(rsi),
        ema_fast=float(ema_fast),
        ema_slow=float(ema_slow),
        macd=float(macd),
        macd_signal=float(macd_signal),
        macd_hist=float(macd_hist),
        atr=float(atr),
        bias=bias,
        score=float(score),
    )


def combine_timeframes(readings: Dict[str, TFReading], weights: Dict[str, float]) -> tuple[str, float]:
    """
    Weighted combination of per-timeframe scores into one technical bias.
    Default intent: the fastest timeframe (15m) drives entries/exits, while
    1H/4H act as trend confirmation/filter (weighted but not dominant).
    """
    total_weight = sum(weights.get(tf, 0) for tf in readings)
    if total_weight == 0:
        weights = {tf: 1.0 for tf in readings}
        total_weight = len(readings)

    weighted_score = sum(readings[tf].score * weights.get(tf, 0) for tf in readings) / total_weight

    if weighted_score > 0.15:
        bias = "UP"
    elif weighted_score < -0.15:
        bias = "DOWN"
    else:
        bias = "NEUTRAL"
    return bias, weighted_score


def readings_to_dict(readings: Dict[str, TFReading]) -> dict:
    return {
        tf: {
            "close": r.close, "rsi": round(r.rsi, 2),
            "ema_fast": round(r.ema_fast, 2), "ema_slow": round(r.ema_slow, 2),
            "macd_hist": round(r.macd_hist, 4), "atr": round(r.atr, 2),
            "bias": r.bias, "score": round(r.score, 3),
        }
        for tf, r in readings.items()
    }
