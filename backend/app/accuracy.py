"""
Prediction accuracy monitor: every horizon prediction the engine makes is
stored with its target resolution time. A background sweep later compares
the predicted bias to what price actually did and marks it correct/wrong,
so the dashboard can show a real, evolving accuracy % per horizon instead
of a stat you'd have to trust blindly.
"""
import datetime as dt
import logging
from typing import List

from . import config
from .models import Prediction, SessionLocal

log = logging.getLogger("accuracy")

NEUTRAL_BAND_PCT = 0.05  # price move smaller than this % counts as "flat" -> NEUTRAL was correct


def record_predictions(symbol: str, price_now: float, horizon_predictions: List[dict], source: str):
    session = SessionLocal()
    try:
        now = dt.datetime.utcnow()
        for hp in horizon_predictions:
            candles = int(hp.get("candles_ahead", 0))
            if candles <= 0:
                continue
            minutes_ahead = candles * config.DECISION_TIMEFRAME_MINUTES
            target_time = now + dt.timedelta(minutes=minutes_ahead)
            session.add(Prediction(
                symbol=symbol, made_at=now, price_at_prediction=price_now,
                candles_ahead=candles, target_time=target_time,
                predicted_bias=hp.get("bias", "NEUTRAL"),
                confidence=int(hp.get("confidence", 0)),
                rationale=hp.get("rationale", ""), source=source,
            ))
        session.commit()
    finally:
        session.close()


def resolve_due_predictions(current_price: float) -> int:
    """Check predictions whose target_time has passed; mark correct/incorrect. Returns count resolved."""
    session = SessionLocal()
    try:
        now = dt.datetime.utcnow()
        due = session.query(Prediction).filter(
            Prediction.resolved == False,  # noqa: E712
            Prediction.target_time <= now,
        ).all()
        for p in due:
            change_pct = (current_price - p.price_at_prediction) / p.price_at_prediction * 100
            if change_pct > NEUTRAL_BAND_PCT:
                actual_bias = "UP"
            elif change_pct < -NEUTRAL_BAND_PCT:
                actual_bias = "DOWN"
            else:
                actual_bias = "NEUTRAL"

            p.actual_price = current_price
            p.actual_bias = actual_bias
            p.correct = (actual_bias == p.predicted_bias)
            p.resolved = True
        session.commit()
        return len(due)
    finally:
        session.close()


def accuracy_stats() -> dict:
    session = SessionLocal()
    try:
        rows = session.query(Prediction).filter(Prediction.resolved == True).all()  # noqa: E712
        by_horizon: dict = {}
        overall_correct = 0
        for p in rows:
            bucket = by_horizon.setdefault(p.candles_ahead, {"total": 0, "correct": 0})
            bucket["total"] += 1
            if p.correct:
                bucket["correct"] += 1
                overall_correct += 1

        out = {"overall": {"total": len(rows), "correct": overall_correct,
                            "accuracy_pct": round(100 * overall_correct / len(rows), 1) if rows else None},
               "by_horizon": {}}
        for candles, bucket in sorted(by_horizon.items()):
            acc = round(100 * bucket["correct"] / bucket["total"], 1) if bucket["total"] else None
            out["by_horizon"][candles] = {**bucket, "accuracy_pct": acc}
        return out
    finally:
        session.close()


def recent_predictions(limit: int = 30) -> List[dict]:
    session = SessionLocal()
    try:
        rows = session.query(Prediction).order_by(Prediction.made_at.desc()).limit(limit).all()
        return [
            {
                "id": p.id, "made_at": p.made_at.isoformat(), "candles_ahead": p.candles_ahead,
                "target_time": p.target_time.isoformat(), "predicted_bias": p.predicted_bias,
                "confidence": p.confidence, "resolved": p.resolved, "actual_bias": p.actual_bias,
                "correct": p.correct, "source": p.source,
            }
            for p in rows
        ]
    finally:
        session.close()
