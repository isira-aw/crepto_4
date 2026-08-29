"""
4th signal: an adaptive, auto-retrained pattern-analysis model. Unlike the
rule-based indicators.py (fixed EMA/RSI/MACD votes) and Groq (an LLM call),
this is an actual trained classifier -- a gradient-boosted tree fit on
higher-frequency candles (5m by default, vs. the 15m/60m/240m indicator
timeframes) that learns its own UP/DOWN/NEUTRAL vote from historical
patterns instead of following a fixed rule.

Champion/challenger auto-retrain, every PATTERN_ML_TRAIN_INTERVAL_HOURS (default 4h):
  1. Fetch fresh history, build features + forward-looking labels.
  2. Chronological split: train on the older slice, hold out the newest
     slice as an evaluation set (so it also naturally catches market drift).
  3. Train a new "candidate" model, write it to disk.
  4. Evaluate the candidate AND the current "base" (live) model on the
     exact same held-out slice.
  5. Candidate beats base (or there's no base yet) -> promote it: it
     replaces the base file. Otherwise -> delete the candidate ("remove
     the fail build") and keep the existing base.
Every run is logged to the pattern_model_runs table regardless of outcome.

Degrades gracefully (NEUTRAL / 0 confidence) if scikit-learn isn't
installed, PATTERN_ML_ENABLED=false, or no base model has been trained
yet -- same philosophy as groq_engine.py / news.py.
"""
import datetime as dt
import logging
import os
import time
from typing import Optional

import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import AverageTrueRange

from . import config
from .binance_feed import fetch_klines
from .models import PatternModelRun, SessionLocal

log = logging.getLogger("pattern_ml")

FEATURE_COLUMNS = ["rsi14", "ema_ratio", "macd_hist", "atr_pct", "ret_1", "ret_3", "ret_6", "vol_z"]

_SKLEARN_AVAILABLE = True
try:
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score
except Exception as exc:  # noqa: BLE001
    log.warning("scikit-learn/joblib not available (%s); pattern-ML stays disabled.", exc)
    _SKLEARN_AVAILABLE = False

# In-memory cache of the loaded base model, invalidated when the file on disk changes.
_loaded = {"model": None, "feature_columns": None, "mtime": None}

# Tracks status for the dashboard's API status panel, mirroring groq_engine/news.
_status = {
    "available": False,
    "last_trained_at": None,
    "last_candidate_accuracy": None,
    "last_base_accuracy": None,
    "last_promoted": None,
    "detail": "not yet trained",
}


def get_status() -> dict:
    return dict(_status)


if _SKLEARN_AVAILABLE and os.path.exists(config.PATTERN_BASE_MODEL_PATH):
    # A base model survived from a previous process run -- usable immediately,
    # before today's retrain job (if any) has had a chance to run.
    _status.update(available=True, detail="loaded existing base model from a previous run")


def _build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    ema9 = EMAIndicator(close=close, window=9).ema_indicator()
    ema21 = EMAIndicator(close=close, window=21).ema_indicator()
    atr = AverageTrueRange(high=out["high"], low=out["low"], close=close, window=14).average_true_range()
    vol_mean = out["volume"].rolling(20).mean()
    vol_std = out["volume"].rolling(20).std()

    out["rsi14"] = RSIIndicator(close=close, window=14).rsi()
    out["ema_ratio"] = (ema9 - ema21) / close
    out["macd_hist"] = MACD(close=close, window_slow=26, window_fast=12, window_sign=9).macd_diff()
    out["atr_pct"] = atr / close
    out["ret_1"] = close.pct_change(1)
    out["ret_3"] = close.pct_change(3)
    out["ret_6"] = close.pct_change(6)
    out["vol_z"] = (out["volume"] - vol_mean) / vol_std
    return out


def _label_frame(df: pd.DataFrame, horizon: int, neutral_band_pct: float) -> pd.DataFrame:
    out = df.copy()
    future_close = out["close"].shift(-horizon)
    fwd_ret_pct = (future_close - out["close"]) / out["close"] * 100
    out["label"] = "NEUTRAL"
    out.loc[fwd_ret_pct > neutral_band_pct, "label"] = "UP"
    out.loc[fwd_ret_pct < -neutral_band_pct, "label"] = "DOWN"
    out.loc[future_close.isna(), "label"] = None
    return out


def _load_base_model():
    if not os.path.exists(config.PATTERN_BASE_MODEL_PATH):
        return None
    mtime = os.path.getmtime(config.PATTERN_BASE_MODEL_PATH)
    if _loaded["model"] is not None and _loaded["mtime"] == mtime:
        return _loaded["model"]
    bundle = joblib.load(config.PATTERN_BASE_MODEL_PATH)
    _loaded.update(model=bundle["model"], feature_columns=bundle["feature_columns"], mtime=mtime)
    return _loaded["model"]


async def train_and_maybe_promote(symbol: str) -> Optional[dict]:
    """Run one full auto-retrain cycle. Safe to call even if disabled/unavailable (no-op)."""
    if not config.PATTERN_ML_ENABLED or not _SKLEARN_AVAILABLE:
        return None

    now = dt.datetime.utcnow()
    try:
        raw = await fetch_klines(symbol, config.PATTERN_ML_CANDLE_INTERVAL_MINUTES,
                                  limit=config.PATTERN_ML_TRAIN_HISTORY_CANDLES)
        featured = _build_feature_frame(raw)
        labeled = _label_frame(featured, config.PATTERN_ML_LABEL_HORIZON_CANDLES,
                                config.PATTERN_ML_NEUTRAL_BAND_PCT)
        dataset = labeled.dropna(subset=FEATURE_COLUMNS + ["label"])

        min_rows = 60
        if len(dataset) < min_rows:
            _status.update(detail=f"Not enough candles to train ({len(dataset)} < {min_rows})", last_trained_at=now.isoformat())
            return None

        split_idx = int(len(dataset) * (1 - config.PATTERN_ML_TEST_FRACTION))
        split_idx = max(min(split_idx, len(dataset) - 5), 5)  # keep both slices non-trivial
        train_df, test_df = dataset.iloc[:split_idx], dataset.iloc[split_idx:]
        X_train, y_train = train_df[FEATURE_COLUMNS], train_df["label"]
        X_test, y_test = test_df[FEATURE_COLUMNS], test_df["label"]

        candidate = HistGradientBoostingClassifier(max_depth=4, max_iter=150, random_state=42)
        candidate.fit(X_train, y_train)
        candidate_accuracy = float(accuracy_score(y_test, candidate.predict(X_test)))

        base_model = _load_base_model()
        base_accuracy = float(accuracy_score(y_test, base_model.predict(X_test))) if base_model is not None else None

        os.makedirs(config.PATTERN_MODEL_DIR, exist_ok=True)
        joblib.dump({"model": candidate, "feature_columns": FEATURE_COLUMNS}, config.PATTERN_CANDIDATE_MODEL_PATH)

        promote = base_accuracy is None or candidate_accuracy > base_accuracy
        if promote:
            os.replace(config.PATTERN_CANDIDATE_MODEL_PATH, config.PATTERN_BASE_MODEL_PATH)
            _loaded.update(model=None, feature_columns=None, mtime=None)  # force reload next inference
        else:
            os.remove(config.PATTERN_CANDIDATE_MODEL_PATH)  # remove the failed build

        note = (f"candidate={candidate_accuracy:.3f} base={base_accuracy:.3f} -> "
                f"{'promoted' if promote else 'kept existing base'}") if base_accuracy is not None else \
               f"candidate={candidate_accuracy:.3f} (cold start) -> promoted"

        session = SessionLocal()
        try:
            session.add(PatternModelRun(
                trained_at=now, train_rows=len(train_df), test_rows=len(test_df),
                candidate_accuracy=candidate_accuracy, base_accuracy_before=base_accuracy,
                promoted=promote, note=note,
            ))
            session.commit()
        finally:
            session.close()

        _status.update(
            available=True, last_trained_at=now.isoformat(),
            last_candidate_accuracy=round(candidate_accuracy, 3),
            last_base_accuracy=round(base_accuracy, 3) if base_accuracy is not None else None,
            last_promoted=promote, detail=note,
        )
        log.info("Pattern-ML retrain: %s", note)
        return {"promoted": promote, "candidate_accuracy": candidate_accuracy, "base_accuracy": base_accuracy}
    except Exception as exc:  # noqa: BLE001
        log.warning("Pattern-ML retrain failed: %s", exc)
        _status.update(detail=f"Retrain error: {exc}", last_trained_at=now.isoformat())
        return None


async def get_live_vote(symbol: str) -> dict:
    """Returns {"bias": UP|DOWN|NEUTRAL, "confidence": 0-100} from the current base model."""
    if not config.PATTERN_ML_ENABLED or not _SKLEARN_AVAILABLE:
        return {"bias": "NEUTRAL", "confidence": 0, "detail": "pattern-ML disabled/unavailable"}

    model = _load_base_model()
    if model is None:
        return {"bias": "NEUTRAL", "confidence": 0, "detail": "no base model trained yet"}

    try:
        raw = await fetch_klines(symbol, config.PATTERN_ML_CANDLE_INTERVAL_MINUTES,
                                  limit=config.PATTERN_ML_INFERENCE_CANDLES)
        featured = _build_feature_frame(raw).dropna(subset=FEATURE_COLUMNS)
        if featured.empty:
            return {"bias": "NEUTRAL", "confidence": 0, "detail": "not enough candles for features"}

        latest = featured[FEATURE_COLUMNS].iloc[[-1]]
        proba = model.predict_proba(latest)[0]
        classes = model.classes_
        best_idx = proba.argmax()
        bias, confidence = str(classes[best_idx]), int(round(float(proba[best_idx]) * 100))
        return {"bias": bias, "confidence": confidence, "detail": "ok"}
    except Exception as exc:  # noqa: BLE001
        log.warning("Pattern-ML inference failed: %s", exc)
        return {"bias": "NEUTRAL", "confidence": 0, "detail": f"inference error: {exc}"}
