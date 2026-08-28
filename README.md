# BTC/USDT Spot Trading Bot (Paper + optional Live)

Fully automated trading bot: real Binance market data, a hybrid technical +
Gemini prediction engine, a real-time web dashboard over WebSocket, and an
accuracy tracker. Runs in **paper mode** by default (simulated $50 USDT
balance, no real orders). An optional, separately-armed **live mode** can
additionally place small, capped real orders on your real Binance account
— see "Going live" below before ever turning that on.

## What this is (and isn't)

- **Paper by default.** Out of the box, the bot reads real, live prices
  from Binance's public market-data endpoints, but every "trade" is a row
  in a local SQLite ledger. Your real Binance balance is never touched
  unless you explicitly arm live mode (two separate `.env` settings, see
  below) — no authenticated/trading Binance endpoint is ever called
  otherwise.
- **Not financial advice.** Predictions and trades — in both paper and
  live mode — are experimental model output for you to evaluate, not
  investment guidance. Live mode can lose real money.
- This is a first step for *evaluating* a strategy's accuracy, not a
  finished production trading system.

## Architecture

```
backend/   FastAPI app: Binance data feed, indicators, Gemini hybrid
           prediction engine, risk/sizing, simulated ledger, accuracy
           tracker, REST API, and a WebSocket that pushes every event
           (price ticks, decisions, trades, equity, accuracy) instantly.
frontend/  Single-page dashboard (plain HTML/JS/Chart.js) served by nginx,
           connects to the backend WebSocket for live updates.
```

Trading frequency target: **1-10 trades/day**. Predictions are made for
**4, 8, and 12 candles ahead** (default candle = 15 minutes → ~1h/2h/3h),
never for just the next single candle, per your spec.

## Setup

1. **Copy the env file and fill in your keys:**

   ```bash
   cp .env.example .env
   ```

   Edit `.env`:
   - `GEMINI_API_KEY` — required for the Gemini half of the hybrid engine.
     Without it, the bot still runs and trades on technical indicators
     alone (it degrades gracefully — see `backend/app/gemini_engine.py`).
   - `ALPHA_VANTAGE_API_KEY` — optional, adds news/sentiment context to
     Gemini's reasoning. Without it, news sections are just empty.
   - `BINANCE_API_KEY` / `BINANCE_API_SECRET` — **not required for paper
     trading.** Market data is public. These are only read if you
     deliberately arm live mode (see "Going live" below). Leave them
     blank to stay in paper mode.

   > **Security:** whatever keys you do fill in, treat `.env` as a secret
   > file. Don't commit it, don't paste it into a chat. If any key was
   > ever pasted somewhere it could leak (including into an AI chat),
   > rotate/regenerate it in that provider's dashboard before using it here.

2. **Run it:**

   ```bash
   docker compose up --build
   ```

3. **Open the dashboard:** http://localhost:8080

   The backend API/WebSocket is on http://localhost:8000 (REST docs at
   `/docs`, e.g. http://localhost:8000/docs).

That's it — the bot starts trading automatically as soon as the backend
boots: it bootstraps 15m/1H/4H candle history, connects to Binance's live
trade stream for instant price updates, and runs a decision cycle on every
closed 15m candle.

## How the decision engine works

1. **Technical layer** (`backend/app/indicators.py`): RSI(14), EMA(9/21),
   MACD, and ATR(14) computed on 15m/1H/4H candles, combined into a
   weighted bias (15m weighted highest, 1H/4H as trend filters).
2. **Gemini layer** (`backend/app/gemini_engine.py`): given the already-
   computed technical readings plus recent BTC and macro news, Gemini
   returns a structured JSON prediction with its own overall bias and
   three horizon predictions (4/8/12 candles ahead), each with a
   confidence score and one-sentence rationale.
3. **Merge**: the final bias only fires when technicals and Gemini
   **agree** (confidence gets a small boost); on disagreement the bot
   backs off toward NEUTRAL rather than guessing a direction.
4. **Risk & sizing** (`backend/app/risk.py`): position size = a fixed
   % of current simulated balance (`MAX_RISK_PER_TRADE_PCT`, default
   25%), with an ATR-based stop-loss and take-profit. A trade only opens
   if final confidence clears `MIN_CONFIDENCE_TO_TRADE` (default 55%) and
   daily/concurrent-position limits aren't exceeded.
5. **Exit**: existing positions close automatically on stop-loss,
   take-profit, or a confident bearish signal flip (this is spot-only —
   no shorting, so a bearish signal just means "get out," not "go short").

## Accuracy monitoring

Every horizon prediction is stored with its target resolution time. A
background sweep compares the predicted bias to what price actually did
(> ±0.05% = directional, else "flat"/NEUTRAL) and marks each prediction
correct/incorrect. The dashboard's "Accuracy" panel shows a live,
continuously-updating hit-rate, both overall and broken out by horizon
(4 / 8 / 12 candles) — so you can actually judge whether the 1h, 2h, or
3h horizon is the trustworthy one, rather than taking any of it on faith.

## Tuning

All the knobs that matter are environment variables in `.env` — no code
changes needed to adjust risk, cadence, or thresholds:

| Variable | Meaning |
|---|---|
| `STARTING_BALANCE_USDT` | Simulated starting cash (default 50) |
| `MAX_RISK_PER_TRADE_PCT` | % of balance risked per position |
| `MAX_CONCURRENT_POSITIONS` | How many open positions at once |
| `MAX_TRADES_PER_DAY` | Hard daily cap (keeps you in the 1-10/day band) |
| `MIN_CONFIDENCE_TO_TRADE` | Minimum merged confidence (0-100) to enter |
| `STOP_LOSS_ATR_MULT` / `TAKE_PROFIT_ATR_MULT` | Risk/reward multiples of ATR |
| `DECISION_TIMEFRAME_MINUTES` | Candle size driving the decision loop (default 15) |
| `NEWS_REFRESH_SECONDS` | How often Alpha Vantage news is re-fetched |

Live-mode-only knobs (see "Going live" below): `TRADING_MODE`,
`CONFIRM_LIVE_TRADING`, `MAX_LIVE_CAPITAL_USDT`, `MAX_LIVE_RISK_PER_TRADE_PCT`,
`LIVE_MAX_TRADES_PER_DAY`, `LIVE_MAX_CONCURRENT_POSITIONS`,
`LIVE_MIN_ORDER_NOTIONAL_USDT`.

## Going live (REAL MONEY — read this whole section first)

By default this bot only ever touches the paper ledger. It can *also*
place small, capped real orders on your actual Binance account, but only
once you deliberately arm that — there is no button, toggle, or password
in the dashboard for this, on purpose. A web-UI switch (even a
password-protected one) is one leaked screenshot or one exposed port away
from someone else spending your real money; a `.env` setting only you
control on your own machine is not.

**How arming works** — both of these must be true in `.env`, *and*
`BINANCE_API_KEY`/`BINANCE_API_SECRET` must both be filled in, or the bot
silently stays in paper mode:

```bash
TRADING_MODE=live
CONFIRM_LIVE_TRADING=YES_I_UNDERSTAND_THE_RISK   # must match exactly
```

When armed, the paper ledger keeps running exactly as before (so you keep
building an accuracy track record), and the *same* signal additionally
drives a second, independent live sub-account inside the bot:

- Starts with `MAX_LIVE_CAPITAL_USDT` (default **20**) of your real USDT
  allocated to the bot. This is a bookkeeping cap enforced in code — the
  bot will never deploy more than this across open live positions, no
  matter how much your real account actually holds.
- Each live trade risks `MAX_LIVE_RISK_PER_TRADE_PCT` (default 25%) of
  that live sub-balance, sized with the same ATR stop-loss/take-profit
  logic as paper mode — but the entry is a real Binance **MARKET** order
  (spot, no leverage, no shorting), and the recorded price/qty/fee come
  back from the actual fill, not an estimate.
- Capped at `LIVE_MAX_TRADES_PER_DAY` (default 5) and
  `LIVE_MAX_CONCURRENT_POSITIONS` (default 1) — separate, smaller limits
  than paper mode.
- Before every live order, the bot re-checks your *real* Binance USDT
  balance and refuses the order if it isn't actually there — it never
  assumes.

**Kill switch.** At any time, either create an empty file at
`backend/data/LIVE_KILL_SWITCH`, or call:

```bash
curl -X POST http://localhost:8000/api/live/kill-switch     # engage: block new live entries
curl -X DELETE http://localhost:8000/api/live/kill-switch   # disengage: re-arm entries
```

Engaging it blocks all *new* live positions immediately. It never blocks
closing an existing position — stop-loss and take-profit exits still fire
for anything already open, so the kill switch can't trap you in a live
position. The dashboard shows a red "LIVE TRADING ARMED" banner with a
kill-switch button whenever live mode is on, and a live positions/trades
panel showing every real fill and order ID.

**Before you actually flip this on:**

- Start with an amount you are genuinely fine losing entirely — `$10-20`
  is the suggested default, not a floor. Nothing about this strategy has
  a track record yet; that's what paper mode is for.
- Run paper mode first and actually look at the accuracy panel over
  enough days/trades to mean something, per horizon, before trusting any
  of this with money.
- Never expose ports 8000/8080 to the public internet. Run this on your
  own machine or a private network only — the live kill-switch endpoint
  has no authentication of its own, by design (it's meant to be reachable
  by you, fast, in a panic), which means anyone else who could reach it
  could also toggle it.
- This bot only ever places spot MARKET orders — no margin, no futures,
  no leverage, no shorting. A "DOWN" signal while holding a position just
  means "sell and go flat," never "open a short."

## What was verified before delivery

This was built and tested in a sandboxed environment without general
internet access to Binance, so I could verify (and did verify, with
throwaway data) every piece except the live network calls:

- Indicator math, position sizing, and the full simulated buy → close
  ledger flow (balance, fees, realized PnL) — ran end-to-end correctly.
- The Gemini-unavailable fallback path (returns technicals-only
  predictions instead of crashing) — verified.
- Prediction storage and the accuracy-resolution logic — verified.
- The FastAPI app, all REST endpoints, and the WebSocket snapshot/connect
  flow — verified with a test client, including that the app survives a
  Binance connection failure without crashing (auto-retries with backoff).
- `docker-compose.yml` and both Dockerfiles parse and are structurally
  valid (`docker compose config`), but the images could not be built in
  this sandbox (no Docker daemon available here) — build them with
  `docker compose up --build` on your own machine as the first real test,
  and watch the backend logs for the first few decision cycles.
- The live-trading arming gate: confirmed it stays OFF with only
  `TRADING_MODE=live` set (no confirmation string), stays OFF with the
  confirmation string but no API keys, and only arms when all three are
  present together.
- The live broker's full lifecycle against **mocked** Binance responses
  (no real order was ever placed, since I have no real keys and no
  general internet access in this sandbox): position sizing capped
  against `MAX_LIVE_CAPITAL_USDT`, opening a position from a simulated
  order fill, the concurrent-position cap correctly refusing a 2nd
  position, the kill switch engaging/disengaging, and closing the
  position from a simulated fill with correct realized PnL. All of this
  reuses the same ledger accounting code the paper mode tests above
  exercised, so the arithmetic is the same tested path in both modes —
  what's untested is the real Binance HTTP calls themselves, which is
  exactly why the caps, kill switch, and small suggested starting amount
  matter as your first real-world check.
