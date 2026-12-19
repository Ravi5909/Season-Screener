#!/usr/bin/env python3
"""
Regime-Filtered Stock Screener
==============================
Built from the "3 Institutional Regime Filters / 3 Golden Rules / Volatility Targeting" slides.

FROM THE SLIDES (hard rules)
  F1  ADX(14) < 25 : mean-reversion (Z-score +-2) ON
      ADX(14) > 30 : trend trades ONLY (counter-trend banned)
  F2  ATR ratio < 0.7x avg      : COMPRESSION (prepare breakout)
      ATR ratio 1.8x - 2.2x     : EXPANSION   (cut size 50%)
  F3  200 SMA : long signals only above the line
  R1  Regime-stratified backtest      -> `--backtest` tables by regime
  R2  Causal rolling walk-forward     -> `--backtest` walk-forward (past window only)
  R3  Meta-labeling: core strategy + filter -> TRADE or SIT IDLE
  VT  Volatility targeting: size falls as volatility rises

NOT IN THE SLIDES (my assumptions - all in Config, change freely)
  * Core entries (slides give none): MR = Z-score(20) beyond +-2 ; Trend = close breaks prior 20-day
    high/low with DI confirmation.
  * Stop = 2 x ATR; MR target = 20-day mean; trend target = 2R; time stops 10 / 20 bars.
  * ADX 25-30 = TRANSITION (no new trades); ATR ratio >= 2.2 = EXTREME (no new trades).
  * "avg ATR" = 50-day mean of ATR(14). Risk 1% of capital per trade, scaled by size multiplier.
Educational tool, not investment advice. Backtest before risking money.
"""
import argparse, sys
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd

@dataclass
class Config:
    adx_len: int = 14;  adx_range: float = 25;  adx_trend: float = 30
    atr_len: int = 14;  atr_avg_len: int = 50
    atr_compress: float = 0.7;  atr_expand: float = 1.8;  atr_extreme: float = 2.2
    sma_len: int = 200
    z_len: int = 20;  z_thr: float = 2.0
    don_len: int = 20
    vol_len: int = 20;  target_vol: float = 0.20      # annualised
    expand_cut: float = 0.5
    stop_atr: float = 2.0;  rr: float = 2.0;  min_rr: float = 1.0
    time_stop_mr: int = 10;  time_stop_bo: int = 20
    capital: float = 1_000_000;  risk_pct: float = 0.01;  max_pos_pct: float = 0.20
    cost: float = 0.003                                # round-trip incl. STT, brokerage, slippage (realistic for Indian delivery)
    # --- safety layer (added after audit) ---
    min_turnover: float = 5e7      # skip stocks whose 20-day average traded value is below Rs 5 crore
    max_adv_pct: float = 0.01      # never size above 1% of average daily volume
    event_drop: float = 0.08       # 3-day move of 8%+ against a mean-reversion trade = news event, not a dip
    chase_frac: float = 0.25       # skip entry if next open is more than 0.25R beyond the signal price
    max_ext_atr: float = 4.0       # skip breakouts already stretched more than 4 ATR from the 20-day average
    gap_buf: float = 0.25          # size as if the stop were 25% wider (overnight gaps slip past stops)
    stale_days: int = 3            # flag stocks whose last bar is older than the rest of the list
    max_move: float = 0.20         # 20%+ one-day move in last 3 bars = verify (split, bad tick or news)
    mkt_dd: float = 0.08           # market kill-switch: Nifty 8% below its 20-day high

SECTOR = {}
for _sec, _names in {
    "Banks": "HDFCBANK ICICIBANK SBIN KOTAKBANK AXISBANK INDUSINDBK",
    "Financials": "BAJFINANCE BAJAJFINSV SHRIRAMFIN SBILIFE HDFCLIFE",
    "IT": "TCS INFY WIPRO HCLTECH TECHM",
    "Oil, gas and power": "RELIANCE ONGC BPCL COALINDIA NTPC POWERGRID",
    "Metals": "TATASTEEL JSWSTEEL HINDALCO",
    "Auto": "MARUTI M&M EICHERMOT HEROMOTOCO",
    "FMCG": "HINDUNILVR ITC NESTLEIND BRITANNIA TATACONSUM",
    "Pharma and health": "SUNPHARMA CIPLA DRREDDY DIVISLAB APOLLOHOSP",
    "Infra and cement": "LT ULTRACEMCO GRASIM ADANIPORTS ADANIENT BEL",
    "Consumer and telecom": "TITAN ASIANPAINT TRENT BHARTIARTL"}.items():
    for _n in _names.split(): SECTOR[_n] = _sec

SIGNALS = [("MR_LONG", 1), ("MR_SHORT", -1), ("BO_LONG", 1), ("BO_SHORT", -1)]

NIFTY50 = """RELIANCE TCS HDFCBANK INFY ICICIBANK HINDUNILVR ITC SBIN BHARTIARTL KOTAKBANK LT AXISBANK
ASIANPAINT MARUTI SUNPHARMA TITAN ULTRACEMCO BAJFINANCE NESTLEIND WIPRO HCLTECH M&M NTPC POWERGRID
ONGC TATASTEEL JSWSTEEL TECHM ADANIENT ADANIPORTS COALINDIA BAJAJFINSV GRASIM HINDALCO CIPLA DRREDDY
EICHERMOT BPCL BRITANNIA DIVISLAB HEROMOTOCO APOLLOHOSP TATACONSUM SBILIFE HDFCLIFE INDUSINDBK TRENT
SHRIRAMFIN BEL""".split()

# ---------------------------------------------------------------- indicators
def wilder(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()

def prepare(df, c):
    d = df[["Open", "High", "Low", "Close"]].astype(float).copy()
    v = df["Volume"].astype(float) if "Volume" in df else pd.Series(np.nan, index=df.index)
    if not (v > 0).any(): v = pd.Series(np.nan, index=df.index)      # indices carry no volume
    d["Volume"] = v
    h, l, cl = d.High, d.Low, d.Close
    pc = cl.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    d["atr"] = wilder(tr, c.atr_len)
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    d["pdi"] = 100 * wilder(pdm, c.adx_len) / d.atr
    d["mdi"] = 100 * wilder(mdm, c.adx_len) / d.atr
    dx = 100 * (d.pdi - d.mdi).abs() / (d.pdi + d.mdi)
    d["adx"] = wilder(dx, c.adx_len)
    d["atr_ratio"] = d.atr / d.atr.rolling(c.atr_avg_len).mean()
    d["sma200"] = cl.rolling(c.sma_len).mean()
    d["sma20"] = cl.rolling(c.z_len).mean()
    d["z"] = (cl - d.sma20) / cl.rolling(c.z_len).std()
    d["don_hi"] = h.rolling(c.don_len).max().shift(1)
    d["don_lo"] = l.rolling(c.don_len).min().shift(1)
    d["rvol"] = np.log(cl / pc).rolling(c.vol_len).std() * np.sqrt(252)
    d["turnover"] = (cl * d.Volume).rolling(20, min_periods=10).mean()
    d["advol"] = d.Volume.rolling(20, min_periods=10).mean()
    d["ret1"] = cl / pc - 1
    d["ret3"] = cl.pct_change(3)
    d["maxmove3"] = d.ret1.abs().rolling(3).max()
    d["ext"] = (cl - d.sma20) / d.atr
    d["regime"] = np.select([d.adx < c.adx_range, d.adx > c.adx_trend], ["RANGE", "TREND"], "TRANSITION")
    d["vol_state"] = np.select(
        [d.atr_ratio >= c.atr_extreme, d.atr_ratio >= c.atr_expand, d.atr_ratio < c.atr_compress],
        ["EXTREME", "EXPANSION", "COMPRESSION"], "NORMAL")
    # volatility targeting + expansion cut
    d["size_mult"] = (c.target_vol / d.rvol).clip(upper=1.0) * np.where(d.vol_state == "EXPANSION", c.expand_cut, 1.0)
    # core (raw) signals and meta-label gates
    notx = d.vol_state != "EXTREME"
    rng, trd = d.regime == "RANGE", d.regime == "TREND"
    above, below = cl > d.sma200, cl < d.sma200
    d["raw_MR_LONG"], d["raw_MR_SHORT"] = d.z <= -c.z_thr, d.z >= c.z_thr
    d["raw_BO_LONG"], d["raw_BO_SHORT"] = cl > d.don_hi, cl < d.don_lo
    liquid = d.turnover.isna() | (d.turnover >= c.min_turnover)
    d["ok_MR_LONG"] = rng & above & notx & liquid & (d.ret3 > -c.event_drop)
    d["ok_MR_SHORT"] = rng & below & notx & liquid & (d.ret3 < c.event_drop)
    d["ok_BO_LONG"] = trd & above & (d.pdi > d.mdi) & notx & liquid & (d.ext <= c.max_ext_atr)
    d["ok_BO_SHORT"] = trd & below & (d.mdi > d.pdi) & notx & liquid & (d.ext >= -c.max_ext_atr)
    return d

# ---------------------------------------------------------------- screening
def levels(r, name, dr, c):
    entry, risk = r.Close, c.stop_atr * r.atr
    stop = entry - dr * risk
    tgt = r.sma20 if name.startswith("MR") else entry + dr * c.rr * risk
    return entry, stop, tgt, dr * (tgt - entry) / risk, risk

def block_reasons(r, name, dr, c):
    out = []
    if name.startswith("MR") and r.regime != "RANGE": out.append(f"ADX {r.adx:.0f} not <{c.adx_range:.0f}")
    if name.startswith("BO") and r.regime != "TREND": out.append(f"ADX {r.adx:.0f} not >{c.adx_trend:.0f}")
    if (dr == 1) != (r.Close > r.sma200): out.append("wrong side of 200 SMA")
    if r.vol_state == "EXTREME": out.append(f"ATR ratio {r.atr_ratio:.2f} extreme")
    if name.startswith("BO") and ((dr == 1 and r.pdi <= r.mdi) or (dr == -1 and r.mdi <= r.pdi)): out.append("DI disagrees")
    if not np.isnan(r.turnover) and r.turnover < c.min_turnover: out.append(f"too illiquid (avg turnover Rs {r.turnover/1e7:.1f} cr)")
    if name == "MR_LONG" and r.ret3 <= -c.event_drop: out.append(f"fell {abs(r.ret3):.0%} in 3 days: likely news, not a normal dip")
    if name == "MR_SHORT" and r.ret3 >= c.event_drop: out.append(f"rose {r.ret3:.0%} in 3 days: likely news")
    if name == "BO_LONG" and r.ext > c.max_ext_atr: out.append("already stretched far above its average (late entry)")
    if name == "BO_SHORT" and r.ext < -c.max_ext_atr: out.append("already stretched far below its average (late entry)")
    return out

def screen_one(t, d, c, allow_short, ref_date=None, block_long=None):
    d = d.dropna(subset=["adx", "atr_ratio", "sma200", "z", "rvol", "don_hi"])
    if d.empty: return None
    r = d.iloc[-1]
    last = d.index[-1].date()
    row = dict(ticker=t, date=last, close=round(r.Close, 2), regime=r.regime, adx=round(r.adx, 1),
               z=round(r.z, 2), atr_ratio=round(r.atr_ratio, 2), vol_state=r.vol_state,
               above_200sma=bool(r.Close > r.sma200), size_mult=round(r.size_mult, 2),
               status="IDLE", signal="", entry=np.nan, stop=np.nan, target=np.nan, rr=np.nan, qty=0, risk_amt=np.nan,
               max_entry=np.nan, note="")
    if ref_date is not None and (ref_date - last).days > c.stale_days:
        row["note"] = f"STALE DATA: last bar is {last}, the rest of the list is at {ref_date}. Possible halt or data problem."
        return row
    if r.maxmove3 > c.max_move:
        row["note"] = f"DATA CHECK: a {r.maxmove3:.0%} one-day move in the last 3 days. Could be an unadjusted split/bonus, a bad tick or real news. Verify before trading."
        return row
    blocked = []
    for name, dr in SIGNALS:
        if dr == -1 and not allow_short: continue
        if not r[f"raw_{name}"]: continue
        if dr == 1 and block_long:
            blocked.append(f"{name}: MARKET KILL-SWITCH ({block_long})"); continue
        if r[f"ok_{name}"]:
            e, s, tg, rr, risk = levels(r, name, dr, c)
            if rr < c.min_rr:
                blocked.append(f"{name}: R:R {rr:.2f} < {c.min_rr}"); continue
            risk_amt = c.capital * c.risk_pct * r.size_mult
            qty = int(min(risk_amt / (risk * (1 + c.gap_buf)), c.max_pos_pct * c.capital / e))
            capped = False
            if not np.isnan(r.advol):
                cap = int(c.max_adv_pct * r.advol)
                if qty > cap: qty, capped = cap, True
            if qty < 1: blocked.append(f"{name}: size < 1 share"); continue
            row.update(status="TRADE", signal=name, entry=round(e, 2), stop=round(s, 2), target=round(tg, 2),
                       rr=round(rr, 2), qty=qty, risk_amt=round(qty * risk, 0),
                       max_entry=round(e + dr * c.chase_frac * risk, 2),
                       note=f"{'LONG' if dr == 1 else 'SHORT'} | size x{r.size_mult:.2f}" + (" | capped by liquidity" if capped else ""))
            return row
        blocked.append(f"{name}: " + ", ".join(block_reasons(r, name, dr, c)))
    if blocked:
        row["note"] = "BLOCKED " + " ; ".join(blocked)
    elif r.vol_state == "COMPRESSION":
        row.update(status="WATCH", note=f"Compression - breakout above {r.don_hi:.2f} / below {r.don_lo:.2f}")
    elif r.regime == "TRANSITION":
        row["note"] = "ADX 25-30 transition: sit idle"
    return row

# ---------------------------------------------------------------- backtest
def backtest_ticker(t, d, c):
    d = d.dropna(subset=["adx", "atr_ratio", "sma200", "z", "rvol", "don_hi"])
    O, H, L, C = (d[k].values for k in ["Open", "High", "Low", "Close"])
    n, trades = len(d), []
    for name, dr in SIGNALS:
        busy = -1
        mr = name.startswith("MR")
        for i in np.flatnonzero(d[f"raw_{name}"].values):
            if i <= busy or i + 1 >= n: continue
            entry, risk = O[i + 1], c.stop_atr * d.atr.values[i]
            tgt = d.sma20.values[i] if mr else entry + dr * c.rr * risk
            if risk <= 0 or dr * (tgt - entry) <= 0: continue
            stop, last = entry - dr * risk, min(i + 1 + (c.time_stop_mr if mr else c.time_stop_bo), n - 1)
            ex = C[last]; j_exit = last
            for j in range(i + 1, last + 1):
                if dr == 1:
                    if L[j] <= stop: ex, j_exit = min(stop, O[j]), j; break
                    if H[j] >= tgt:  ex, j_exit = tgt, j; break
                else:
                    if H[j] >= stop: ex, j_exit = max(stop, O[j]), j; break
                    if L[j] <= tgt:  ex, j_exit = tgt, j; break
            busy = j_exit
            r_mult = dr * (ex - entry) / risk - c.cost * entry / risk
            trades.append(dict(ticker=t, date=d.index[i], signal=name, regime=d.regime.values[i],
                               vol_state=d.vol_state.values[i], passes=bool(d[f"ok_{name}"].values[i]), r=r_mult))
    return trades

def stats(g):
    g = g.sort_values("date")
    r = g.r
    cum = r.cumsum()
    return pd.Series(dict(trades=len(r), win_pct=round(100 * (r > 0).mean(), 1), avg_R=round(r.mean(), 3),
                          total_R=round(r.sum(), 1), max_DD_R=round((cum - cum.cummax()).min(), 1)))

def walk_forward(tr, lookback=3, min_n=20):
    """Rule 2: each year, choose which (signal, regime) buckets to trade using ONLY the previous `lookback` years."""
    tr = tr.copy(); tr["year"] = tr.date.dt.year; rows = []
    for y in sorted(tr.year.unique()):
        past = tr[(tr.year < y) & (tr.year >= y - lookback)]
        g = past.groupby(["signal", "regime"]).r.agg(["count", "mean"])
        on = set(g[(g["count"] >= min_n) & (g["mean"] > 0)].index)
        cur = tr[tr.year == y]
        sel = cur[[(s, rg) in on for s, rg in zip(cur.signal, cur.regime)]]
        rows.append(dict(year=y, base_trades=len(cur), base_avgR=round(cur.r.mean(), 3) if len(cur) else np.nan,
                         wf_trades=len(sel), wf_avgR=round(sel.r.mean(), 3) if len(sel) else np.nan,
                         wf_totalR=round(sel.r.sum(), 1)))
    return pd.DataFrame(rows)

def report_backtest(tr):
    pd.set_option("display.width", 200)
    print("\n=== RULE 1: SAME STRATEGY BY REGIME (unfiltered core signals, R-multiples net of costs) ===")
    print(tr.groupby(["signal", "regime"]).apply(stats, include_groups=False).to_string())
    print("\n=== META-LABEL EFFECT: all regime/200SMA/ATR gates passed vs not ===")
    print(tr.groupby(["signal", "passes"]).apply(stats, include_groups=False).to_string())
    print("\n=== BY VOLATILITY STATE ===")
    print(tr.groupby("vol_state").apply(stats, include_groups=False).to_string())
    print("\n=== RULE 2: CAUSAL WALK-FORWARD (buckets enabled using past 3 years only) ===")
    print(walk_forward(tr).to_string(index=False))

# ---------------------------------------------------------------- data
def demo_data(k=8, n=1600, seed=7):
    rng, out = np.random.default_rng(seed), {}
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    for i in range(k):
        vol = np.where((np.arange(n) // 250) % 2 == 0, 0.012, 0.022)
        drift = np.where((np.arange(n) // 400) % 2 == 0, 0.0006, -0.0002)
        ret = rng.normal(drift, vol); c = 100 * np.exp(np.cumsum(ret)); vol_ = rng.uniform(5e5, 2e6, n)
        o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.003, n))
        hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.006, n)))
        lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.006, n)))
        out[f"DEMO{i+1}"] = pd.DataFrame(dict(Open=o, High=hi, Low=lo, Close=c, Volume=vol_), index=idx)
    return out

def drop_partial(df):
    """Drop today's unfinished candle for Indian symbols (market closes 15:30 IST, data settles ~15:45)."""
    try:
        tz = df.index.tz
        if tz is not None and "Kolkata" in str(tz) and len(df):
            now = pd.Timestamp.now(tz)
            if df.index[-1].date() == now.date() and (now.hour, now.minute) < (15, 45): df = df.iloc[:-1]
    except Exception:
        pass
    return df

def clean(df):
    """Remove empty/zero/negative rows and the partial live candle; make the index timezone-naive."""
    if df is None or len(df) == 0: return df
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    df = drop_partial(df)
    if len(df) and df.index.tz is not None: df.index = df.index.tz_localize(None)
    return df[~df.index.duplicated(keep="last")]

def load_yahoo(tickers, period):
    try: import yfinance as yf
    except ImportError: sys.exit("pip install yfinance")
    out = {}
    for t in tickers:
        sym = t if "." in t or t.startswith("^") else t + ".NS"
        try:
            df = clean(yf.Ticker(sym).history(period=period, auto_adjust=True))
            if df is not None and len(df) > 260: out[t] = df
            else: print(f"skip {t}: not enough data", file=sys.stderr)
        except Exception as e: print(f"skip {t}: {e}", file=sys.stderr)
    return out

# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Regime-filtered screener")
    p.add_argument("--tickers", help="comma list or text file (one per line). Default: Nifty 50 (.NS added)")
    p.add_argument("--period", default="5y"); p.add_argument("--demo", action="store_true", help="synthetic data")
    p.add_argument("--allow-short", action="store_true"); p.add_argument("--backtest", action="store_true")
    p.add_argument("--capital", type=float); p.add_argument("--risk-pct", type=float)
    p.add_argument("--out", default="screener_results.csv")
    a = p.parse_args()
    c = Config()
    if a.capital: c.capital = a.capital
    if a.risk_pct: c.risk_pct = a.risk_pct
    if a.demo: data = demo_data()
    else:
        if a.tickers and "," not in a.tickers and a.tickers.endswith(".txt"):
            tk = [x.strip() for x in open(a.tickers) if x.strip()]
        elif a.tickers: tk = [x.strip() for x in a.tickers.split(",")]
        else: tk = NIFTY50
        data = load_yahoo(tk, a.period)
    prepared = {t: prepare(df, c) for t, df in data.items()}
    rows = [r for t, d in prepared.items() if (r := screen_one(t, d, c, a.allow_short))]
    res = pd.DataFrame(rows)
    order = {"TRADE": 0, "WATCH": 1, "IDLE": 2}
    res = res.sort_values("status", key=lambda s: s.map(order)).reset_index(drop=True)
    res.to_csv(a.out, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(f"\nRegime counts: {res.regime.value_counts().to_dict()} | status: {res.status.value_counts().to_dict()}")
    cols = ["ticker", "close", "regime", "adx", "z", "atr_ratio", "vol_state", "signal", "entry", "stop", "target", "rr", "qty", "size_mult"]
    t_ = res[res.status == "TRADE"]
    print("\n=== TRADE (all filters passed) ==="); print(t_[cols].to_string(index=False) if len(t_) else "none - sit idle")
    w_ = res[res.status == "WATCH"]
    print("\n=== WATCH (ATR compression - prepare breakout) ===")
    print(w_[["ticker", "close", "regime", "adx", "atr_ratio", "note"]].to_string(index=False) if len(w_) else "none")
    print(f"\nFull table saved to {a.out}")
    if a.backtest:
        tr = [x for t, d in prepared.items() for x in backtest_ticker(t, d, c)]
        if tr: report_backtest(pd.DataFrame(tr))
        else: print("no historical signals")

if __name__ == "__main__":
    main()
