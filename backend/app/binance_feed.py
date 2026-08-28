"""
Real-time + historical market data from Binance's PUBLIC endpoints only.

Nothing here ever authenticates with an API key/secret — klines and the
trade/ticker websocket streams are public. This keeps the whole project
incapable of touching your real account, on purpose, even by accident.
"""
import asyncio
import json
import logging
import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional

import httpx
import pandas as pd
import websockets

from . import config

log = logging.getLogger("binance_feed")

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]

_INTERVAL_MAP = {1: "1m", 3: "3m", 5: "5m", 15: "15m", 30: "30m",
                  60: "1h", 120: "2h", 240: "4h", 360: "6h", 480: "8h",
                  720: "12h", 1440: "1d"}


def _interval_str(minutes: int) -> str:
    if minutes not in _INTERVAL_MAP:
        raise ValueError(f"Unsupported interval: {minutes} minutes")
    return _INTERVAL_MAP[minutes]


async def fetch_klines(symbol: str, interval_minutes: int, limit: int = 200) -> pd.DataFrame:
    """Fetch historical candles from Binance REST (public, no key needed)."""
    interval = _interval_str(interval_minutes)
    url = f"{config.BINANCE_REST_BASE}/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        raw = resp.json()

    df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")
    return df[["open_time", "open", "high", "low", "close", "volume", "close_time"]].reset_index(drop=True)


class MultiTimeframeStore:
    """Keeps rolling candle history for several timeframes in memory."""

    def __init__(self, symbol: str, timeframes_minutes: List[int], keep: int = 200):
        self.symbol = symbol
        self.timeframes_minutes = timeframes_minutes
        self.keep = keep
        self.frames: Dict[int, pd.DataFrame] = {}
        self.last_price: Optional[float] = None
        self.last_update_ts: Optional[float] = None

    async def bootstrap(self):
        for tf in self.timeframes_minutes:
            self.frames[tf] = await fetch_klines(self.symbol, tf, limit=self.keep)
            await asyncio.sleep(0.3)  # be gentle with Binance's rate limits
        if self.timeframes_minutes:
            fastest = min(self.timeframes_minutes)
            self.last_price = float(self.frames[fastest]["close"].iloc[-1])
            self.last_update_ts = time.time()

    async def refresh(self, tf: int):
        self.frames[tf] = await fetch_klines(self.symbol, tf, limit=self.keep)

    def update_last_price(self, price: float):
        self.last_price = price
        self.last_update_ts = time.time()

    def snapshot(self) -> Dict[str, list]:
        out = {}
        for tf, df in self.frames.items():
            recent = df.tail(50)
            out[f"{tf}m"] = [
                {
                    "t": row.open_time.isoformat(),
                    "o": row.open, "h": row.high, "l": row.low,
                    "c": row.close, "v": row.volume,
                }
                for row in recent.itertuples()
            ]
        return out


async def stream_trade_price(symbol: str, on_price: Callable[[float], None], stop_event: asyncio.Event):
    """
    Subscribe to Binance's public aggTrade stream for near-instant price
    ticks (this is what makes the frontend feel "no delay" — we don't wait
    for a candle to close to know the current price).
    Reconnects automatically with backoff if the connection drops.
    """
    stream = f"{symbol.lower()}@aggTrade"
    url = f"{config.BINANCE_WS_BASE}/{stream}"
    backoff = 1
    while not stop_event.is_set():
        try:
            async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                log.info("Connected to Binance trade stream: %s", stream)
                backoff = 1
                while not stop_event.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=30)
                    msg = json.loads(raw)
                    price = float(msg["p"])
                    on_price(price)
        except asyncio.TimeoutError:
            log.warning("Binance stream idle timeout, reconnecting")
        except Exception as exc:  # noqa: BLE001
            log.warning("Binance stream error (%s), reconnecting in %ss", exc, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 30)
