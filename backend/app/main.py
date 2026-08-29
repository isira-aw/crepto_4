import asyncio
import logging
import os

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from . import accuracy, config, ledger, pattern_ml
from .broadcast import hub
from .engine import TradingEngine
from .models import init_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")

app = FastAPI(title="Spot Paper Trading Bot")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

engine = TradingEngine()
_scheduler = AsyncIOScheduler(timezone="UTC")


@app.on_event("startup")
async def startup():
    init_db()
    asyncio.create_task(_run_engine_forever())

    if config.PATTERN_ML_ENABLED:
        _scheduler.add_job(
            pattern_ml.train_and_maybe_promote, args=[config.SYMBOL],
            trigger=CronTrigger(hour=f"*/{config.PATTERN_ML_TRAIN_INTERVAL_HOURS}",
                                 minute=config.PATTERN_ML_TRAIN_MINUTE_UTC),
            id="pattern_ml_retrain", max_instances=1, coalesce=True,
        )
        _scheduler.start()
        if not os.path.exists(config.PATTERN_BASE_MODEL_PATH):
            # Cold start: don't leave pattern-ML idle until the next midnight UTC.
            asyncio.create_task(pattern_ml.train_and_maybe_promote(config.SYMBOL))


async def _run_engine_forever():
    # If the engine crashes (e.g. transient Binance/network issue), restart it
    # rather than silently leaving the "automated" bot dead.
    backoff = 5
    while True:
        try:
            await engine.start()
        except Exception:  # noqa: BLE001
            log.exception("Engine crashed, restarting in %ss", backoff)
            engine.status = "restarting"
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)


@app.get("/api/health")
async def health():
    return {"status": engine.status, "symbol": config.SYMBOL}


@app.get("/api/state")
async def state():
    """Full snapshot for a freshly-loaded frontend before the websocket starts streaming deltas."""
    return engine.snapshot()


@app.get("/api/trades")
async def trades(limit: int = 50, mode: str = "paper"):
    return ledger.recent_trades(limit, mode=mode)


@app.get("/api/accuracy")
async def accuracy_endpoint():
    return {"stats": accuracy.accuracy_stats(), "recent": accuracy.recent_predictions(30)}


@app.get("/api/config")
async def config_endpoint():
    return {
        "symbol": config.SYMBOL,
        "starting_balance_usdt": config.STARTING_BALANCE_USDT,
        "max_risk_per_trade_pct": config.MAX_RISK_PER_TRADE_PCT,
        "max_trades_per_day": config.MAX_TRADES_PER_DAY,
        "decision_timeframe_minutes": config.DECISION_TIMEFRAME_MINUTES,
        "horizons_candles": config.HORIZONS_CANDLES,
        "min_confidence_to_trade": config.MIN_CONFIDENCE_TO_TRADE,
        "groq_enabled": bool(config.GROQ_API_KEY),
        "news_enabled": bool(config.ALPHA_VANTAGE_API_KEY),
        "trading_mode": config.TRADING_MODE,
        "live_trading_enabled": config.LIVE_TRADING_ENABLED,
        "max_live_capital_usdt": config.MAX_LIVE_CAPITAL_USDT if config.LIVE_TRADING_ENABLED else None,
        "live_max_trades_per_day": config.LIVE_MAX_TRADES_PER_DAY if config.LIVE_TRADING_ENABLED else None,
    }


@app.get("/api/live/status")
async def live_status():
    if not config.LIVE_TRADING_ENABLED:
        return {"enabled": False}
    from . import live_broker
    return {
        "enabled": True,
        "kill_switch_engaged": live_broker.kill_switch_engaged(),
        "max_live_capital_usdt": config.MAX_LIVE_CAPITAL_USDT,
        "live_max_trades_per_day": config.LIVE_MAX_TRADES_PER_DAY,
        "open_positions": ledger.get_open_positions(config.SYMBOL, mode="live"),
    }


@app.post("/api/live/kill-switch")
async def engage_kill_switch():
    """Immediately blocks any NEW live entries. Existing positions can still be closed/stopped out."""
    if not config.LIVE_TRADING_ENABLED:
        return {"ok": False, "reason": "Live trading was never armed"}
    from . import live_broker
    live_broker.engage_kill_switch(reason="api_request")
    return {"ok": True, "kill_switch_engaged": True}


@app.delete("/api/live/kill-switch")
async def disengage_kill_switch():
    if not config.LIVE_TRADING_ENABLED:
        return {"ok": False, "reason": "Live trading was never armed"}
    from . import live_broker
    live_broker.disengage_kill_switch()
    return {"ok": True, "kill_switch_engaged": False}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await hub.connect(ws)
    try:
        # Send a full snapshot immediately on connect so the UI has something
        # to render before the next live event arrives.
        await ws.send_json({"type": "snapshot", "data": engine.snapshot()})
        while True:
            # We don't expect inbound messages, but keep the connection alive
            # and detect disconnects promptly.
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        await hub.disconnect(ws)
