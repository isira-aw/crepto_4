"""SQLAlchemy models for the paper-trading ledger, predictions, and accuracy tracking."""
import datetime as dt

from sqlalchemy import (Column, DateTime, Float, Integer, String, Boolean, create_engine)
from sqlalchemy.orm import declarative_base, sessionmaker

from . import config

Base = declarative_base()


class AccountState(Base):
    __tablename__ = "account_state"
    id = Column(Integer, primary_key=True)
    mode = Column(String, nullable=False, default="paper")  # "paper" | "live"
    usdt_balance = Column(Float, nullable=False)
    base_asset_qty = Column(Float, nullable=False, default=0.0)  # e.g. BTC held
    updated_at = Column(DateTime, default=dt.datetime.utcnow, onupdate=dt.datetime.utcnow)


class Position(Base):
    __tablename__ = "positions"
    id = Column(Integer, primary_key=True)
    mode = Column(String, nullable=False, default="paper")
    symbol = Column(String, nullable=False)
    side = Column(String, nullable=False, default="LONG")
    qty = Column(Float, nullable=False)
    entry_price = Column(Float, nullable=False)
    stop_loss = Column(Float, nullable=True)
    take_profit = Column(Float, nullable=True)
    opened_at = Column(DateTime, default=dt.datetime.utcnow)
    open = Column(Boolean, default=True)
    entry_confidence = Column(Integer, default=0)
    entry_reason = Column(String, default="")
    entry_order_id = Column(String, nullable=True)  # real Binance orderId, live mode only


class Trade(Base):
    __tablename__ = "trades"
    id = Column(Integer, primary_key=True)
    mode = Column(String, nullable=False, default="paper")
    symbol = Column(String, nullable=False)
    side = Column(String, nullable=False)  # BUY / SELL
    qty = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    usdt_value = Column(Float, nullable=False)
    fee_usdt = Column(Float, default=0.0)
    realized_pnl_usdt = Column(Float, default=0.0)
    reason = Column(String, default="")  # e.g. "signal_entry", "stop_loss", "take_profit"
    confidence = Column(Integer, default=0)
    order_id = Column(String, nullable=True)  # real Binance orderId, live mode only
    executed_at = Column(DateTime, default=dt.datetime.utcnow)


class EquitySnapshot(Base):
    __tablename__ = "equity_snapshots"
    id = Column(Integer, primary_key=True)
    mode = Column(String, nullable=False, default="paper")
    equity_usdt = Column(Float, nullable=False)
    price = Column(Float, nullable=False)
    ts = Column(DateTime, default=dt.datetime.utcnow)


class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True)
    symbol = Column(String, nullable=False)
    made_at = Column(DateTime, default=dt.datetime.utcnow)
    price_at_prediction = Column(Float, nullable=False)
    candles_ahead = Column(Integer, nullable=False)
    target_time = Column(DateTime, nullable=False)
    predicted_bias = Column(String, nullable=False)
    confidence = Column(Integer, nullable=False)
    rationale = Column(String, default="")
    source = Column(String, default="")
    resolved = Column(Boolean, default=False)
    actual_price = Column(Float, nullable=True)
    actual_bias = Column(String, nullable=True)
    correct = Column(Boolean, nullable=True)


class PatternModelRun(Base):
    """One row per daily auto-retrain attempt of the pattern-ML (4th signal) model."""
    __tablename__ = "pattern_model_runs"
    id = Column(Integer, primary_key=True)
    trained_at = Column(DateTime, default=dt.datetime.utcnow)
    train_rows = Column(Integer, nullable=False)
    test_rows = Column(Integer, nullable=False)
    candidate_accuracy = Column(Float, nullable=False)
    base_accuracy_before = Column(Float, nullable=True)  # null on the very first (cold-start) run
    promoted = Column(Boolean, nullable=False)
    note = Column(String, default="")


_engine = create_engine(f"sqlite:///{config.DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)


def init_db():
    import os
    os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
    Base.metadata.create_all(_engine)
    session = SessionLocal()
    try:
        if session.query(AccountState).filter_by(mode="paper").count() == 0:
            session.add(AccountState(mode="paper", usdt_balance=config.STARTING_BALANCE_USDT, base_asset_qty=0.0))
            session.commit()
        # The live sub-ledger (bot's own allocated capital, not your whole
        # Binance account) is only created if live trading is actually armed.
        if config.LIVE_TRADING_ENABLED and session.query(AccountState).filter_by(mode="live").count() == 0:
            session.add(AccountState(mode="live", usdt_balance=config.MAX_LIVE_CAPITAL_USDT, base_asset_qty=0.0))
            session.commit()
    finally:
        session.close()
