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
    cost: float = 0.001                                # round-trip, fraction of price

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
    d["ok_MR_LONG"], d["ok_MR_SHORT"] = rng & above & notx, rng & below & notx
    d["ok_BO_LONG"] = trd & above & (d.pdi > d.mdi) & notx
    d["ok_BO_SHORT"] = trd & below & (d.mdi > d.pdi) & notx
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
    return out

def screen_one(t, d, c, allow_short):
    d = d.dropna(subset=["adx", "atr_ratio", "sma200", "z", "rvol", "don_hi"])
    if d.empty: return None
    r = d.iloc[-1]
    row = dict(ticker=t, date=d.index[-1].date(), close=round(r.Close, 2), regime=r.regime, adx=round(r.adx, 1),
               z=round(r.z, 2), atr_ratio=round(r.atr_ratio, 2), vol_state=r.vol_state,
               above_200sma=bool(r.Close > r.sma200), size_mult=round(r.size_mult, 2),
               status="IDLE", signal="", entry=np.nan, stop=np.nan, target=np.nan, rr=np.nan, qty=0, risk_amt=np.nan, note="")
    blocked = []
    for name, dr in SIGNALS:
        if dr == -1 and not allow_short: continue
        if not r[f"raw_{name}"]: continue
        if r[f"ok_{name}"]:
            e, s, tg, rr, risk = levels(r, name, dr, c)
            if rr < c.min_rr:
                blocked.append(f"{name}: R:R {rr:.2f} < {c.min_rr}"); continue
            risk_amt = c.capital * c.risk_pct * r.size_mult
            qty = int(min(risk_amt / risk, c.max_pos_pct * c.capital / e))
            if qty < 1: blocked.append(f"{name}: size < 1 share"); continue
            row.update(status="TRADE", signal=name, entry=round(e, 2), stop=round(s, 2), target=round(tg, 2),
                       rr=round(rr, 2), qty=qty, risk_amt=round(qty * risk, 0),
                       note=f"{'LONG' if dr == 1 else 'SHORT'} | size x{r.size_mult:.2f}")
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
        ret = rng.normal(drift, vol); c = 100 * np.exp(np.cumsum(ret))
        o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.003, n))
        hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.006, n)))
        lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.006, n)))
        out[f"DEMO{i+1}"] = pd.DataFrame(dict(Open=o, High=hi, Low=lo, Close=c), index=idx)
    return out

def load_yahoo(tickers, period):
    try: import yfinance as yf
    except ImportError: sys.exit("pip install yfinance")
    out = {}
    for t in tickers:
        sym = t if "." in t or t.startswith("^") else t + ".NS"
        try:
            df = yf.Ticker(sym).history(period=period, auto_adjust=True)
            if len(df) > 260: df.index = df.index.tz_localize(None); out[t] = df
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
