"""
Breakout Bot V2 — pre-breakout scanner + Telegram alerts + sell monitor.
Signals only: it NEVER submits orders. Start with Alpaca paper credentials.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from apex_strategy import build_features as build_v1_features, score_features as score_v1_features, run_backtest, performance_summary

from alpaca.data.enums import DataFeed, Adjustment
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient

load_dotenv()
ET = ZoneInfo("America/New_York")
UTC = timezone.utc
STATE_FILE = Path(os.getenv("STATE_FILE", "bot_state.json"))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("apex-breakout")

API_KEY = os.getenv("ALPACA_API_KEY", "").strip()
API_SECRET = os.getenv("ALPACA_SECRET_KEY", "").strip()
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT = os.getenv("TELEGRAM_CHAT_ID", "").strip()
FEED_NAME = os.getenv("ALPACA_DATA_FEED", "iex").lower()
FEED = DataFeed.SIP if FEED_NAME == "sip" else DataFeed.IEX
SCAN_INTERVAL = int(os.getenv("SCAN_INTERVAL_SECONDS", "300"))
MIN_DOLLAR_VOLUME = float(os.getenv("MIN_AVG_DOLLAR_VOLUME", "10000000"))
NEWS_ENABLED = os.getenv("NEWS_ENABLED", "true").lower() == "true"
PAPER = os.getenv("ALPACA_PAPER", "true").lower() == "true"
SYMBOLS = [
    s.strip().upper() for s in os.getenv(
        "SYMBOLS",
        "NVDA,AMD,PLTR,META,AMZN,MSFT,AVGO,MU,TSLA,GOOGL,AMAT,ANET,"
        "CRWD,APP,HOOD,COIN,ORCL,UBER,LLY,COST, JPM, NFLX, PANW, ARM, TSM"
    ).split(",") if s.strip()
]
BENCHMARK = os.getenv("BENCHMARK", "SPY").upper()
WATCH_NEWS_HOURS = int(os.getenv("NEWS_LOOKBACK_HOURS", "24"))
MIN_SETUP_SCORE = int(os.getenv("MIN_SETUP_SCORE", "75"))

if not API_KEY or not API_SECRET:
    raise RuntimeError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in your .env file.")
if not TG_TOKEN or not TG_CHAT:
    raise RuntimeError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in your .env file.")

data_client = StockHistoricalDataClient(API_KEY, API_SECRET)
# Used only to read paper-account positions. This bot never places/cancels orders.
trading_client = TradingClient(API_KEY, API_SECRET, paper=PAPER)

NEGATIVE_NEWS = (
    "public offering", "share offering", "dilution", "secondary offering",
    "investigation", "sec probe", "fraud", "bankruptcy", "chapter 11",
    "cuts guidance", "withdraws guidance", "misses estimates", "weak guidance",
    "accounting issue", "recall", "class action", "downgrade",
)
POSITIVE_NEWS = (
    "raises guidance", "beats estimates", "record revenue", "fda approval",
    "contract win", "new partnership", "buyback", "raises outlook",
)


def telegram_send(message: str, photo: bytes | None = None, filename: str = "chart.png") -> None:
    """Send a full Telegram message and, when supplied, its chart as a separate photo."""
    if photo:
        photo_url = f"https://api.telegram.org/bot{TG_TOKEN}/sendPhoto"
        response = requests.post(
            photo_url,
            data={"chat_id": TG_CHAT, "caption": f"📊 APEX chart attached: {filename}"},
            files={"photo": (filename, photo, "image/png")},
            timeout=25,
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("ok"):
            raise RuntimeError(f"Telegram rejected chart: {payload}")

    # Send the complete alert as text so long messages/news links are never cut off
    # by Telegram's much shorter photo-caption limit.
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    response = requests.post(
        url,
        json={"chat_id": TG_CHAT, "text": message, "disable_web_page_preview": True},
        timeout=25,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram rejected message: {payload}")


def load_state() -> dict:
    if not STATE_FILE.exists():
        return {"sent": {}, "positions": {}}
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:
        log.exception("Could not read state file; starting fresh.")
        return {"sent": {}, "positions": {}}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str))


def get_bars(symbols: list[str], timeframe: TimeFrame, start: datetime,
             end: datetime | None = None) -> pd.DataFrame:
    """Fetch bars in chunks to stay under Alpaca's total response page limits."""
    frames = []
    for i in range(0, len(symbols), 20):
        batch = symbols[i:i + 20]
        req = StockBarsRequest(
            symbol_or_symbols=batch,
            timeframe=timeframe,
            start=start,
            end=end,
            adjustment=Adjustment.ALL,
            feed=FEED,
            limit=10000,
        )
        result = data_client.get_stock_bars(req).df
        if result is not None and not result.empty:
            frames.append(result)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames).sort_index()


def symbol_frame(all_bars: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if all_bars.empty:
        return pd.DataFrame()
    try:
        if isinstance(all_bars.index, pd.MultiIndex):
            return all_bars.xs(symbol, level=0).copy().sort_index()
        return all_bars.copy().sort_index()
    except KeyError:
        return pd.DataFrame()


def safe_float(value, default=np.nan) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def calculate_features(daily: pd.DataFrame, benchmark: pd.DataFrame) -> dict | None:
    """
    Seven independent pre-breakout gates.
    Uses the latest COMPLETED daily candle; today's partial daily candle is excluded.
    """
    if daily.empty or len(daily) < 220 or benchmark.empty:
        return None

    d = daily.copy()
    d.index = pd.to_datetime(d.index, utc=True)
    today_et = datetime.now(ET).date()
    # Exclude the current ET session's daily candle if it has started forming.
    d = d[d.index.tz_convert(ET).date < today_et]
    if len(d) < 220:
        return None

    c, h, l, v = d["close"], d["high"], d["low"], d["volume"]
    prev_c = c.shift(1)
    tr = pd.concat([(h-l), (h-prev_c).abs(), (l-prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr_pct = atr14 / c

    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    bb_width = (4 * sd) / mid.replace(0, np.nan)
    bb_pctile = bb_width.rolling(120).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    # Gate 1 — Bollinger squeeze: bandwidth is in its lowest 20% of the last 120 sessions.
    squeeze = bool(bb_pctile.iloc[-1] <= 0.20)

    # Gate 2 — ATR contraction: recent true range is materially tighter than the base.
    atr10 = tr.shift(1).rolling(10).mean().iloc[-1]
    atr20 = tr.shift(1).rolling(20).mean().iloc[-1]
    atr_contract = bool(pd.notna(atr10) and pd.notna(atr20) and atr10 <= 0.85 * atr20)

    # Resistance is the highest high of the previous 20 completed sessions.
    resistance = float(h.shift(1).rolling(20).max().iloc[-1])
    close = float(c.iloc[-1])
    if not np.isfinite(resistance) or resistance <= 0:
        return None

    # Gate 3 — higher-low base: three successive 10-session low clusters rise.
    low_a = float(l.iloc[-30:-20].min())
    low_b = float(l.iloc[-20:-10].min())
    low_c = float(l.iloc[-10:].min())
    higher_lows = bool(low_a < low_b < low_c)

    # Gate 4 — price is still below resistance, near enough to be actionable.
    distance = (resistance - close) / resistance
    near_resistance = bool(0.005 <= distance <= 0.05 and close < resistance)

    # Gate 5 — volume dries up during the base (not a high-volume breakout candle).
    recent_vol = float(v.iloc[-10:].mean())
    older_vol = float(v.iloc[-50:-10].mean())
    volume_dry = bool(older_vol > 0 and recent_vol <= 0.80 * older_vol)

    # Gate 6 — accumulation: OBV trend positive and Chaikin money flow positive.
    direction = np.sign(c.diff()).fillna(0)
    obv = (direction * v).cumsum()
    obv_slope = float(obv.iloc[-1] - obv.iloc[-21])
    mf_mult = ((2*c - h - l) / (h-l).replace(0, np.nan)).fillna(0)
    cmf20 = float((mf_mult * v).rolling(20).sum().iloc[-1] /
                  v.rolling(20).sum().iloc[-1])
    accumulation = bool(obv_slope > 0 and cmf20 > 0)

    # Gate 7 — relative-strength leader: outperform SPY on 20/60 sessions and rising EMA50.
    b = benchmark.copy()
    b.index = pd.to_datetime(b.index, utc=True)
    aligned = pd.concat([c.rename("stock"), b["close"].rename("bench")], axis=1).dropna()
    if len(aligned) < 65:
        return None
    rs20 = (aligned.stock.iloc[-1] / aligned.stock.iloc[-21] - 1) - (
        aligned.bench.iloc[-1] / aligned.bench.iloc[-21] - 1
    )
    rs60 = (aligned.stock.iloc[-1] / aligned.stock.iloc[-61] - 1) - (
        aligned.bench.iloc[-1] / aligned.bench.iloc[-61] - 1
    )
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    relative_leader = bool(rs20 > 0 and rs60 > 0 and ema20.iloc[-1] > ema50.iloc[-1]
                           and ema50.iloc[-1] > ema50.iloc[-6])

    gates = {
        "Bollinger squeeze": squeeze,
        "ATR contraction": atr_contract,
        "Higher-low base": higher_lows,
        "Near resistance, not through it": near_resistance,
        "Volume drying up": volume_dry,
        "Accumulation (OBV + CMF)": accumulation,
        "Relative strength vs SPY": relative_leader,
    }
    # V1's 100-point weighted score ranks setup quality. It is a heuristic,
    # not a probability. V2's seven gates remain mandatory for alerts.
    v1_daily = d.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    bench_close = b["close"].rename("SPY")
    v1_features = score_v1_features(build_v1_features(v1_daily, bench_close))
    latest_v1 = v1_features.iloc[-1]
    score_parts = {
        "Contraction": int(latest_v1.get("Contraction_pts", 0)),
        "Relative strength": int(latest_v1.get("Relative_strength_pts", 0)),
        "Price structure": int(latest_v1.get("Structure_pts", 0)),
        "Volume": int(latest_v1.get("Volume_pts", 0)),
        "Trend": int(latest_v1.get("Trend_pts", 0)),
        "Momentum": int(latest_v1.get("Momentum_pts", 0)),
        "Liquidity": int(latest_v1.get("Liquidity_pts", 0)),
    }
    strategy_score = int(latest_v1.get("Score", 0))

    return {
        "gates": gates,
        "all_pass": all(gates.values()),
        "strategy_score": strategy_score,
        "score_parts": score_parts,
        "resistance": resistance,
        "daily_close": close,
        "distance_pct": distance * 100,
        "atr": float(atr14.iloc[-1]),
        "atr_pct": float(atr_pct.iloc[-1] * 100),
        "bb_percentile": float(bb_pctile.iloc[-1] * 100),
        "atr_contraction_ratio": float(atr10 / atr20) if atr20 else np.nan,
        "cmf20": cmf20,
        "volume_ratio": float(recent_vol / older_vol) if older_vol else np.nan,
        "rs20": float(rs20 * 100),
        "rs60": float(rs60 * 100),
        "daily": d,
    }


def intraday_trigger(intraday: pd.DataFrame, resistance: float) -> tuple[bool, float, str]:
    """Confirm price is approaching resistance on 5-minute bars, without crossing it."""
    if intraday.empty or len(intraday) < 25:
        return False, np.nan, "Not enough 5-minute bars"
    x = intraday.copy().sort_index()
    close = x["close"].astype(float)
    # Use the latest available 5-minute close as a live-ish proxy; feed can be delayed.
    px = float(close.iloc[-1])
    ema9 = close.ewm(span=9, adjust=False).mean().iloc[-1]
    ema20 = close.ewm(span=20, adjust=False).mean().iloc[-1]
    dist = (resistance - px) / resistance
    ok = bool(px < resistance and 0 <= dist <= 0.025 and ema9 > ema20)
    return ok, px, f"5m EMA9 {'>' if ema9 > ema20 else '<='} EMA20; {dist*100:.2f}% below resistance"


def get_news(symbol: str) -> list[dict]:
    if not NEWS_ENABLED:
        return []
    start = (datetime.now(UTC) - timedelta(hours=WATCH_NEWS_HOURS)).isoformat()
    url = "https://data.alpaca.markets/v1beta1/news"
    response = requests.get(
        url,
        params={"symbols": symbol, "start": start, "limit": 20, "sort": "desc"},
        headers={"APCA-API-KEY-ID": API_KEY, "APCA-API-SECRET-KEY": API_SECRET},
        timeout=20,
    )
    response.raise_for_status()
    return response.json().get("news", [])


def news_summary(symbol: str) -> tuple[str, list[dict]]:
    try:
        articles = get_news(symbol)
    except Exception as exc:
        log.warning("News unavailable for %s: %s", symbol, exc)
        return "News unavailable", []
    flagged = []
    positives = []
    for article in articles:
        headline = (article.get("headline") or "").strip()
        low = headline.lower()
        if any(term in low for term in NEGATIVE_NEWS):
            flagged.append(article)
        elif any(term in low for term in POSITIVE_NEWS):
            positives.append(article)
    if flagged:
        return "NEGATIVE HEADLINE — review before considering", flagged[:3]
    if positives:
        return "Positive catalyst headline found (not a buy signal)", positives[:2]
    return "No obvious headline flag", articles[:2]


def make_chart(symbol: str, daily: pd.DataFrame, resistance: float, price: float) -> bytes:
    plot = daily.tail(70)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(plot.index, plot["close"], label="Daily close")
    ax.axhline(resistance, linestyle="--", label=f"20-day resistance ${resistance:.2f}")
    ax.axhline(price, linestyle=":", label=f"Current 5m price ${price:.2f}")
    ax.set_title(f"APEX | {symbol} — pre-breakout setup")
    ax.set_ylabel("Price ($)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    output = io.BytesIO()
    fig.savefig(output, format="png", dpi=130)
    plt.close(fig)
    return output.getvalue()


def is_market_open() -> bool:
    # Alpaca clock is the authoritative market-hours check.
    try:
        return bool(trading_client.get_clock().is_open)
    except Exception as exc:
        log.warning("Could not read Alpaca market clock: %s", exc)
        return False


def scan_once(state: dict) -> None:
    if not is_market_open():
        log.info("Market closed; scan skipped.")
        return

    now = datetime.now(UTC)
    daily_bars = get_bars(SYMBOLS + [BENCHMARK], TimeFrame.Day,
                          now - timedelta(days=420), now)
    intraday_bars = get_bars(SYMBOLS, TimeFrame(5, TimeFrameUnit.Minute),
                             now - timedelta(days=3), now)

    bench = symbol_frame(daily_bars, BENCHMARK)
    if bench.empty:
        log.error("No benchmark bars returned; scan aborted.")
        return

    for symbol in SYMBOLS:
        try:
            daily = symbol_frame(daily_bars, symbol)
            intra = symbol_frame(intraday_bars, symbol)
            features = calculate_features(daily, bench)
            if not features:
                continue
            if not features["all_pass"] or features["strategy_score"] < MIN_SETUP_SCORE:
                continue

            trigger, price, trigger_text = intraday_trigger(intra, features["resistance"])
            if not trigger:
                continue

            # Avoid repeated alerts for the same ticker/session/setup.
            session = datetime.now(ET).date().isoformat()
            alert_key = f"{symbol}:{session}"
            if state["sent"].get(alert_key):
                continue

            news_text, articles = news_summary(symbol)
            if "NEGATIVE HEADLINE" in news_text:
                log.info("%s passed technical gates but news risk flag blocks alert.", symbol)
                # Still send a caution watch, never a BUY signal.
            passed = [name for name, ok in features["gates"].items() if ok]
            failed = [name for name, ok in features["gates"].items() if not ok]
            estimated_stop = price - 2.0 * features["atr"]
            estimated_2r = price + 4.0 * features["atr"]
            lines = [
                f"🟡 APEX PRE-BREAKOUT WATCH | {symbol}",
                "━━━━━━━━━━━━━━━━━━",
                f"APEX QUALITY SCORE: {features['strategy_score']} / 100  |  DAILY GATES: 7 / 7",
                "V1 weighted ranking + V2 strict pre-breakout filters.",
                "Not a breakout confirmation or buy instruction.",
                "",
                "📍 PRICE LEVELS",
                f"Latest 5-min price: ${price:.2f}",
                f"20-session resistance: ${features['resistance']:.2f}",
                f"Room to resistance: {features['distance_pct']:.2f}%",
                f"5-min trend: {trigger_text}",
                "",
                "🧭 WHY IT PASSED",
            ]
            lines.extend(f"✅ {name}" for name in passed)
            lines.extend(["", "🏅 APEX SCORE BREAKDOWN"])
            lines.extend(f"• {name}: {points}" for name, points in features["score_parts"].items())
            if failed:
                lines.extend(f"❌ {name}" for name in failed)
            lines.extend([
                "",
                "📊 MOMENTUM & RISK CONTEXT",
                f"ATR(14): ${features['atr']:.2f} ({features['atr_pct']:.2f}% of price)",
                f"Recent/base volume: {features['volume_ratio']:.2f}x",
                f"Relative strength vs SPY: 20d {features['rs20']:+.2f}% | 60d {features['rs60']:+.2f}%",
                f"Chaikin money flow (20d): {features['cmf20']:+.3f}",
                f"Illustrative 2-ATR stop: ${estimated_stop:.2f}",
                f"Illustrative 2R level: ${estimated_2r:.2f}",
                "These are volatility reference levels, not personalized trade instructions.",
                "",
                f"📰 NEWS: {news_text}",
            ])
            for article in articles[:2]:
                headline = article.get("headline", "").strip()
                link = article.get("url", "").strip()
                if headline:
                    lines.append(f"• {headline}" + (f"\n{link}" if link else ""))
            lines.extend([
                "",
                "⚠️ PLAN: Wait for a separately tested breakout/entry confirmation. Avoid chasing gaps. Bot places NO orders.",
            ])
            chart = make_chart(symbol, features["daily"], features["resistance"], price)
            telegram_send("\n".join(lines), chart, f"APEX_{symbol}_prebreakout.png")
            state["sent"][alert_key] = datetime.now(UTC).isoformat()
            save_state(state)
            log.info("Sent pre-breakout alert for %s", symbol)
        except Exception:
            log.exception("Scan failed for %s", symbol)


def monitor_positions(state: dict) -> None:
    """Read paper-account holdings and send SELL alerts; no orders are submitted."""
    try:
        positions = trading_client.get_all_positions()
    except Exception:
        log.exception("Could not read Alpaca positions.")
        return

    if not positions:
        return

    symbols = [p.symbol for p in positions]
    bars = get_bars(symbols, TimeFrame.Day, datetime.now(UTC) - timedelta(days=120), datetime.now(UTC))
    for position in positions:
        try:
            symbol = position.symbol
            daily = symbol_frame(bars, symbol)
            if daily.empty or len(daily) < 30:
                continue
            close, high, low = daily["close"], daily["high"], daily["low"]
            prev = close.shift(1)
            tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
            atr = float(tr.rolling(14).mean().iloc[-1])
            price = float(close.iloc[-1])
            entry = float(position.avg_entry_price)
            qty = float(position.qty)
            key = symbol
            pstate = state["positions"].setdefault(key, {})
            if "entry_atr" not in pstate:
                pstate["entry_atr"] = atr
                pstate["highest_close"] = max(entry, price)
                pstate["last_alert"] = ""
            pstate["highest_close"] = max(float(pstate["highest_close"]), price)
            entry_atr = float(pstate["entry_atr"])
            initial_stop = entry - 2.0 * entry_atr
            breakeven_active = price >= entry + 2.0 * entry_atr
            trailing_stop = float(pstate["highest_close"]) - 3.0 * atr
            active_stop = max(initial_stop, entry if breakeven_active else initial_stop, trailing_stop)
            target = entry + 4.0 * entry_atr
            ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
            ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
            macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
            signal = macd.ewm(span=9, adjust=False).mean()
            momentum_break = price < ema20 and float(macd.iloc[-1]) < float(signal.iloc[-1])
            stop_hit = price <= active_stop
            target_hit = price >= target

            action = None
            if stop_hit:
                action = "SELL ALERT — active stop reached"
            elif target_hit:
                action = "SELL / TAKE-PROFIT ALERT — 2R target reached"
            elif momentum_break:
                action = "EXIT REVIEW — close below EMA20 with bearish MACD"
            elif price < ema50:
                action = "CAUTION — price below EMA50; review position"
            if action and pstate.get("last_alert") != action:
                pnl = (price - entry) * qty
                pnl_pct = ((price / entry) - 1.0) * 100 if entry else 0.0
                msg = (
                    f"🔴 APEX POSITION ALERT | {symbol}\n"
                    "━━━━━━━━━━━━━━━━━━\n"
                    f"{action}\n\n"
                    "💼 POSITION\n"
                    f"Quantity: {qty:g} shares\n"
                    f"Entry average: ${entry:.2f}\n"
                    f"Latest daily close: ${price:.2f}\n"
                    f"Unrealized P/L: ${pnl:+.2f} ({pnl_pct:+.2f}%)\n\n"
                    "🎯 LEVELS TO REVIEW\n"
                    f"Estimated active stop: ${active_stop:.2f}\n"
                    f"2R reference target: ${target:.2f}\n"
                    f"Distance to stop: {((price-active_stop)/price*100):.2f}%\n"
                    f"Distance to target: {((target-price)/price*100):.2f}%\n"
                    f"Current ATR(14): ${atr:.2f}\n\n"
                    "⚠️ Advisory only. Based on daily bars; prices may have moved. Bot did NOT submit a sell order."
                )
                telegram_send(msg)
                pstate["last_alert"] = action
            elif not action:
                pstate["last_alert"] = ""
            save_state(state)
        except Exception:
            log.exception("Position monitor failed for %s", getattr(position, "symbol", "?"))

    # Remove state for positions no longer held.
    current = set(symbols)
    for symbol in list(state["positions"]):
        if symbol not in current:
            del state["positions"][symbol]
    save_state(state)


def run_historical_backtest() -> None:
    """Run V1's event-study backtest over the configured Alpaca symbol universe."""
    now = datetime.now(UTC)
    bars = get_bars(SYMBOLS + [BENCHMARK], TimeFrame.Day, now - timedelta(days=1200), now)
    benchmark = symbol_frame(bars, BENCHMARK)
    if benchmark.empty:
        raise RuntimeError("No benchmark history returned; backtest cannot run.")
    all_trades = []
    for symbol in SYMBOLS:
        hist = symbol_frame(bars, symbol)
        if hist.empty:
            continue
        # V1 strategy module expects title-case OHLCV columns.
        hist = hist.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
        bench_close = benchmark["close"].rename("SPY")
        try:
            all_trades.extend(run_backtest(symbol, hist, bench_close, threshold=MIN_SETUP_SCORE,
                                           hold_days=20, stop_atr=2.0, target_r=2.0, cost_bps=10))
        except Exception:
            log.exception("Backtest failed for %s", symbol)
    trades, stats = performance_summary(all_trades)
    if trades.empty:
        print("APEX backtest completed: no trades met the selected setup rules.")
        return
    out = Path("apex_backtest_trades.csv")
    trades.to_csv(out, index=False)
    print("\nAPEX BREAKOUT HISTORICAL EVENT STUDY")
    for key, value in stats.items():
        print(f"{key}: {value:.2f}" if isinstance(value, (int, float)) else f"{key}: {value}")
    print(f"Trade log saved to: {out.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="APEX Breakout Scanner")
    parser.add_argument("--backtest", action="store_true", help="Run the historical event-study backtest and exit")
    args = parser.parse_args()
    if args.backtest:
        run_historical_backtest()
        return

    telegram_send(
        "🟢 APEX BREAKOUT SCANNER ONLINE\n"
        "━━━━━━━━━━━━━━━━━━\n"
        f"Watchlist: {len(SYMBOLS)} symbols\n"
        f"Scan interval: {SCAN_INTERVAL // 60} minutes\n"
        f"Alert rule: score >= {MIN_SETUP_SCORE}/100 + all 7 daily gates + 5-minute trigger\n"
        f"Account mode: {'PAPER' if PAPER else 'LIVE DATA / READ-ONLY'}\n"
        "Telegram alerts include setup score, levels, indicator checks, news and chart.\n"
        "Signal-only: this bot never places orders."
    )
    while True:
        started = time.time()
        try:
            state = load_state()
            scan_once(state)
            monitor_positions(state)
        except Exception:
            log.exception("Main loop error.")
        elapsed = time.time() - started
        time.sleep(max(15, SCAN_INTERVAL - elapsed))


if __name__ == "__main__":
    main()
