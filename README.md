# APEX Breakout Scanner

APEX combines V1's 100-point pre-breakout quality score and historical event-study backtest with V2's seven strict pre-breakout gates, 5-minute approach trigger, detailed Telegram alerts, chart images, headline caution flags, and position exit monitoring.

**Signal-only:** APEX does not submit, modify, or cancel orders. Use Alpaca paper credentials. Alerts are not buy/sell instructions and scores are not probabilities.

## Files

- `apex_bot.py` — live scanner, Telegram alerts, chart generation, position monitoring, and backtest command.
- `apex_strategy.py` — V1 feature scoring and event-study backtest functions.
- `requirements.txt` — Python dependencies.
- `.env.example` — configuration template.

## Setup (Windows)

1. Install Python 3.10 or newer.
2. Create an Alpaca account and generate **paper** API keys.
3. Create a Telegram bot with `@BotFather`, open it, send `/start`, and get your chat ID (for example via `@userinfobot`).
4. Copy `.env.example` to `.env` and fill in your credentials. Never share `.env`.
5. In this folder, open Command Prompt / PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py apex_bot.py
```

Keep the process running on an always-on computer or server. The scanner checks Alpaca's market clock and scans during regular US market hours, every 5 minutes by default.

## APEX alert requirements

A watch alert requires BOTH:

- V1 weighted score at or above `MIN_SETUP_SCORE` (default 75/100); and
- All seven V2 daily setup gates: Bollinger squeeze, ATR contraction, higher lows, near-but-below resistance, volume drying up, OBV/CMF accumulation, and relative strength versus SPY with EMA alignment; and
- A 5-minute trigger: EMA9 above EMA20 while price is within 2.5% below resistance.

The score breakdown is displayed in Telegram. It is a ranking heuristic, not a probability of success. The strict all-seven rule intentionally means fewer alerts and can miss otherwise valid setups.

## Historical backtest

Run:

```powershell
py apex_bot.py --backtest
```

This uses Alpaca daily bars for the configured symbols and writes `apex_backtest_trades.csv`. The event-study enters at the next session's open, uses a 2-ATR stop and 2R target, assumes the stop first if stop and target occur on the same daily bar, holds up to 20 sessions, and deducts estimated round-trip costs. This is a simplified backtest, not a portfolio-grade or point-in-time test; it may be affected by survivorship, data revisions, gaps, and execution assumptions.

## Telegram and exit monitoring

Alerts include APEX score, gate results, price/resistance distance, volume/relative strength, ATR reference levels, headline flags, and a chart. Position monitoring reads the linked Alpaca account and sends exit-review alerts based on ATR, trailing stop, target, EMA20/MACD, and EMA50 rules. These are alerts only, not guaranteed fills. The first-seen ATR is only an estimate if a position existed before APEX began tracking it.

## Configuration notes

- `ALPACA_DATA_FEED=iex` is the default. Use `sip` only if your Alpaca plan permits it.
- Default watchlist is 25 liquid names, not every listed stock. Edit `SYMBOLS` in `.env`.
- `MIN_SETUP_SCORE` defaults to 75. Raising it makes the ranking filter stricter; lowering it does not bypass the seven mandatory gates.
- News is a simple keyword-based caution filter, not contextual AI sentiment analysis.
- `apex_state.json` stores duplicate-alert and position-monitor state. Keep it persistent on your host.

Paper-test and validate the strategy out of sample before making any real-money decisions. No scanner can guarantee accurate or profitable breakouts.
