import numpy as np
import pandas as pd

# ----------------------------- Indicators -----------------------------
def rsi_calc(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def build_features(hist, benchmark):
    d = hist.copy().sort_index()
    close, high, low, open_, volume = d.Close, d.High, d.Low, d.Open, d.Volume
    prev = close.shift(1)
    tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_pct = atr / close
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    rsi = rsi_calc(close)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal

    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    bb_width = (4 * std) / mid.replace(0, np.nan)
    bb_percentile = bb_width.rolling(120, min_periods=60).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )
    atr_ratio = atr_pct / atr_pct.rolling(20).mean()

    prior_high20 = high.shift(1).rolling(20).max()
    prior_high55 = high.shift(1).rolling(55).max()
    low10 = low.rolling(10).min()
    low10_prev = low10.shift(5)
    higher_lows = low10 > low10_prev
    dist_resistance = (prior_high20 - close) / close

    vol20 = volume.shift(1).rolling(20).mean()
    vol5 = volume.shift(1).rolling(5).mean()
    volume_dry = vol5 / vol20.replace(0, np.nan)
    signed_vol = np.sign(close.diff()).fillna(0) * volume
    obv = signed_vol.cumsum()
    obv_slope = obv.diff(5) / obv.rolling(20).std().replace(0, np.nan)
    up_vol = volume.where(close > prev, 0).rolling(10).sum()
    down_vol = volume.where(close < prev, 0).rolling(10).sum()
    up_down_ratio = up_vol / down_vol.replace(0, np.nan)
    avg_dollar_vol = (close * volume).rolling(20).mean()

    # Relative strength is calculated from price returns aligned to SPY dates.
    b = benchmark.rename("SPY") if isinstance(benchmark, pd.Series) else pd.Series(dtype=float)
    aligned = pd.concat([close.rename("stock"), b], axis=1).dropna()
    rs20 = pd.Series(index=d.index, dtype=float)
    rs60 = pd.Series(index=d.index, dtype=float)
    if len(aligned) >= 61:
        s20 = aligned.stock.pct_change(20) - aligned.SPY.pct_change(20)
        s60 = aligned.stock.pct_change(60) - aligned.SPY.pct_change(60)
        rs20.loc[s20.index] = s20
        rs60.loc[s60.index] = s60

    # DMI / ADX (Wilder-style smoothing).
    up_move, down_move = high.diff(), -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr_w = tr.ewm(alpha=1/14, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_w
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_w
    dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/14, adjust=False).mean()

    f = pd.DataFrame({
        "Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume,
        "ATR": atr, "ATR_pct": atr_pct, "EMA9": ema9, "EMA20": ema20, "EMA21": ema21,
        "SMA50": sma50, "SMA200": sma200, "RSI": rsi, "MACD_hist": macd_hist,
        "BB_width": bb_width, "BB_percentile": bb_percentile, "ATR_ratio": atr_ratio,
        "Prior_high20": prior_high20, "Prior_high55": prior_high55,
        "Dist_resistance": dist_resistance, "Higher_lows": higher_lows,
        "Vol20": vol20, "Vol5": vol5, "Volume_dry": volume_dry,
        "OBV_slope": obv_slope, "Up_down_vol": up_down_ratio,
        "Avg_dollar_vol": avg_dollar_vol, "RS20": rs20, "RS60": rs60,
        "ADX": adx, "Plus_DI": plus_di, "Minus_DI": minus_di,
    })
    return f

def score_features(f):
    """Create a 0-100 pre-breakout score from information available at each close."""
    x = f.copy()
    # 25: contraction (BB width percentile + ATR contraction)
    bb_pts = np.select([x.BB_percentile <= .15, x.BB_percentile <= .25, x.BB_percentile <= .40], [20, 15, 8], default=0)
    atr_pts = np.select([x.ATR_ratio <= .80, x.ATR_ratio <= .90, x.ATR_ratio <= 1.0], [5, 3, 1], default=0)
    x["Contraction_pts"] = bb_pts + atr_pts
    # 20: leadership versus benchmark
    rs20_pts = np.select([x.RS20 >= .05, x.RS20 > .02, x.RS20 > 0], [10, 8, 5], default=0)
    rs60_pts = np.select([x.RS60 >= .10, x.RS60 > .04, x.RS60 > 0], [10, 8, 5], default=0)
    x["Relative_strength_pts"] = rs20_pts + rs60_pts
    # 15: price close to resistance, with a higher-low structure
    proximity_pts = np.select([
        (x.Dist_resistance >= 0) & (x.Dist_resistance <= .015),
        (x.Dist_resistance > .015) & (x.Dist_resistance <= .03),
        (x.Dist_resistance > .03) & (x.Dist_resistance <= .05),
        x.Close > x.Prior_high20,
    ], [10, 8, 4, 5], default=0)
    x["Structure_pts"] = proximity_pts + np.where(x.Higher_lows.fillna(False), 5, 0)
    # 15: volume dries up in base, while up-day volume / OBV support accumulation
    dry_pts = np.select([x.Volume_dry <= .70, x.Volume_dry <= .85, x.Volume_dry <= 1.0], [5, 4, 2], default=0)
    ud_pts = np.select([x.Up_down_vol >= 1.5, x.Up_down_vol >= 1.15, x.Up_down_vol > 1], [5, 4, 2], default=0)
    obv_pts = np.where(x.OBV_slope > 0, 5, 0)
    x["Volume_pts"] = dry_pts + ud_pts + obv_pts
    # 10: trend alignment
    trend_pts = (
        np.where(x.Close > x.SMA50, 4, 0)
        + np.where(x.SMA50 > x.SMA50.shift(10), 3, 0)
        + np.where(x.EMA20 > x.EMA21, 3, 0)
    )
    x["Trend_pts"] = trend_pts
    # 10: momentum should be constructive but not exhausted
    momentum_pts = (
        np.select([x.RSI.between(52, 67), x.RSI.between(48, 72)], [5, 3], default=0)
        + np.where(x.MACD_hist > x.MACD_hist.shift(3), 3, 0)
        + np.where((x.ADX >= 15) & (x.Plus_DI > x.Minus_DI), 2, 0)
    )
    x["Momentum_pts"] = momentum_pts
    x["Liquidity_pts"] = np.where(x.Avg_dollar_vol >= 20_000_000, 5, np.where(x.Avg_dollar_vol >= 5_000_000, 3, 0))
    parts = ["Contraction_pts", "Relative_strength_pts", "Structure_pts", "Volume_pts", "Trend_pts", "Momentum_pts", "Liquidity_pts"]
    x["Score"] = x[parts].sum(axis=1).clip(0, 100)
    x["Breakout_confirmed"] = (
        (x.Close > x.Prior_high20)
        & (x.Volume >= 1.5 * x.Vol20)
        & (((x.Close-x.Low) / (x.High-x.Low).replace(0, np.nan)) >= .70)
    )
    x["Prebreakout"] = (x.Score >= 75) & (x.Close <= x.Prior_high20) & (x.Dist_resistance.between(0, .05))
    return x

def analyze_symbol(symbol, hist, benchmark):
    f = score_features(build_features(hist, benchmark))
    if f.empty:
        return None
    r = f.iloc[-1]
    required = ["Score", "ATR", "RSI", "Prior_high20", "Dist_resistance", "Avg_dollar_vol", "RS20", "RS60"]
    if any(pd.isna(r[k]) for k in required) or not np.isfinite(float(r.Score)):
        return None
    if r.Close < 5 or r.Avg_dollar_vol < 5_000_000:
        return None
    confirmed = bool(r.Breakout_confirmed)
    pre = bool(r.Prebreakout)
    status = "BREAKOUT CONFIRMED" if confirmed else ("PRE-BREAKOUT WATCH" if pre else "DEVELOPING" if r.Score >= 60 else "LOW PRIORITY")
    entry_ceiling = float(r.Close + r.ATR)
    stop = float(r.Close - 2*r.ATR)
    return {
        "Ticker": symbol, "As of": pd.Timestamp(f.index[-1]).date().isoformat(),
        "Status": status, "Score /100": int(r.Score), "Close ($)": round(float(r.Close), 2),
        "Resistance ($)": round(float(r.Prior_high20), 2),
        "Distance to resistance (%)": round(float(r.Dist_resistance)*100, 2),
        "BB width percentile": round(float(r.BB_percentile)*100, 1),
        "ATR contraction": round(float(r.ATR_ratio), 2),
        "RS vs SPY 20d (%)": round(float(r.RS20)*100, 2),
        "RS vs SPY 60d (%)": round(float(r.RS60)*100, 2),
        "Volume dry-up ratio": round(float(r.Volume_dry), 2),
        "RSI": round(float(r.RSI), 1), "ADX": round(float(r.ADX), 1),
        "Avg $ volume ($M)": round(float(r.Avg_dollar_vol)/1e6, 1),
        "ATR ($)": round(float(r.ATR), 2), "Next-day max entry ($)": round(entry_ceiling, 2),
        "Indicative stop ($)": round(stop, 2),
        "Contraction": int(r.Contraction_pts), "Relative strength": int(r.Relative_strength_pts),
        "Price structure": int(r.Structure_pts), "Volume": int(r.Volume_pts),
        "Trend": int(r.Trend_pts), "Momentum": int(r.Momentum_pts), "Liquidity": int(r.Liquidity_pts),
        "_score": float(r.Score),
    }

# ----------------------------- Backtest -----------------------------
def run_backtest(symbol, hist, benchmark, threshold=75, hold_days=20, stop_atr=2.0, target_r=2.0, cost_bps=10):
    f = score_features(build_features(hist, benchmark))
    trades = []
    i = 0
    while i < len(f)-1:
        row = f.iloc[i]
        if pd.isna(row.Score) or row.Score < threshold or row.Close > row.Prior_high20 or not (0 <= row.Dist_resistance <= .05):
            i += 1
            continue
        entry_i = i + 1
        entry = float(f.iloc[entry_i].Open)
        signal_close, atr = float(row.Close), float(row.ATR)
        if not np.isfinite(entry) or entry <= 0 or entry > signal_close + atr:
            i += 1
            continue
        stop = entry - stop_atr*atr
        risk = entry-stop
        if risk <= 0:
            i += 1
            continue
        target = entry + target_r*risk
        last_i = min(len(f)-1, entry_i + hold_days - 1)
        exit_price, exit_i, reason = float(f.iloc[last_i].Close), last_i, "Time exit"
        for j in range(entry_i, last_i+1):
            day = f.iloc[j]
            # Conservative gap handling: if it opens below stop, assume open fill.
            if float(day.Open) <= stop:
                exit_price, exit_i, reason = float(day.Open), j, "Gap below stop"
                break
            hit_stop = float(day.Low) <= stop
            hit_target = float(day.High) >= target
            if hit_stop and hit_target:
                exit_price, exit_i, reason = stop, j, "Stop and target same day (stop assumed first)"
                break
            if hit_stop:
                exit_price, exit_i, reason = stop, j, "Stop"
                break
            if hit_target:
                exit_price, exit_i, reason = target, j, "Target"
                break
        gross_return = exit_price/entry - 1
        net_return = gross_return - 2*(cost_bps/10000)
        r_multiple = ((exit_price-entry)/risk) - (2*cost_bps/10000)*(entry/risk)
        trades.append({
            "Ticker": symbol, "Signal date": pd.Timestamp(f.index[i]).date().isoformat(),
            "Entry date": pd.Timestamp(f.index[entry_i]).date().isoformat(),
            "Exit date": pd.Timestamp(f.index[exit_i]).date().isoformat(),
            "Score": round(float(row.Score), 1), "Entry": round(entry, 2),
            "Exit": round(exit_price, 2), "Exit reason": reason,
            "Return %": round(net_return*100, 2), "R multiple": round(r_multiple, 2),
            "Days held": int(exit_i-entry_i+1),
        })
        i = exit_i + 1  # one open trade per ticker at a time
    return trades

def performance_summary(trades):
    t = pd.DataFrame(trades)
    if t.empty:
        return t, {}
    wins = t[t["R multiple"] > 0]
    losses = t[t["R multiple"] <= 0]
    gross_win = wins["R multiple"].sum()
    gross_loss = abs(losses["R multiple"].sum())
    t = t.sort_values("Exit date").reset_index(drop=True)
    # Trade-by-trade R equity curve; drawdown is measured on cumulative R, not account dollars.
    equity = t["R multiple"].cumsum()
    peak = equity.cummax()
    max_dd = float((equity-peak).min()) if len(equity) else 0.0
    stats = {
        "Trades": len(t), "Win rate": len(wins)/len(t)*100,
        "Avg return": t["Return %"].mean(), "Median return": t["Return %"].median(),
        "Profit factor": gross_win/gross_loss if gross_loss > 0 else float("inf"),
        "Average R": t["R multiple"].mean(), "Max drawdown (R)": max_dd,
        "Avg holding days": t["Days held"].mean(),
    }
    return t, stats

