import re
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
import regime_screener as rs

st.set_page_config(page_title="Regime Screener", layout="wide")

STATUS_C = {"TRADE": "#16a34a", "WATCH": "#f59e0b", "IDLE": "#94a3b8"}
REGIME_C = {"RANGE": "#3b82f6", "TREND": "#16a34a", "TRANSITION": "#94a3b8"}
VOL_C = {"COMPRESSION": "#8b5cf6", "NORMAL": "#94a3b8", "EXPANSION": "#f97316", "EXTREME": "#dc2626"}
ACT_C = {"YES": "#16a34a", "skip (limit)": "#94a3b8", "skip (sector)": "#94a3b8"}

INDEX = {"NIFTY": "^NSEI", "NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "BANK NIFTY": "^NSEBANK", "BANKNIFTY": "^NSEBANK",
         "NIFTY BANK": "^NSEBANK", "NIFTY IT": "^CNXIT", "NIFTY AUTO": "^CNXAUTO", "NIFTY PHARMA": "^CNXPHARMA",
         "NIFTY FMCG": "^CNXFMCG", "NIFTY METAL": "^CNXMETAL", "NIFTY ENERGY": "^CNXENERGY", "NIFTY REALTY": "^CNXREALTY",
         "NIFTY PSU BANK": "^CNXPSUBANK", "NIFTY NEXT 50": "^NSMIDCP", "NIFTY 500": "^CRSLDX", "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
         "NIFTY FIN SERVICE": "NIFTY_FIN_SERVICE.NS", "INDIA VIX": "^INDIAVIX", "S&P 500": "^GSPC", "NASDAQ": "^IXIC", "DOW JONES": "^DJI"}

def _k(x): return re.sub(r"[^A-Z0-9&]", "", x.upper())
INDEX_N = {_k(k): v for k, v in INDEX.items()}

def resolve(text, market):
    s = text.strip().upper()
    if _k(s) in INDEX_N: return INDEX_N[_k(s)]
    if s.startswith("^") or any(ch in s for ch in ".-="): return s
    if market.startswith("NSE"): return s + ".NS"
    if market.startswith("BSE"): return s + ".BO"
    return s

def cfg(capital, risk):
    c = rs.Config(); c.capital, c.risk_pct = capital, risk / 100
    return c

@st.cache_data(ttl=900, show_spinner=False)
def fetch(tickers): return rs.load_yahoo(list(tickers), "5y")

@st.cache_data(ttl=900, show_spinner=False)
def fetch_any(sym):
    import yfinance as yf
    return rs.clean(yf.Ticker(sym).history(period="5y", auto_adjust=True))

def market_block(idx, c):
    """Market kill-switch: no new longs when Nifty volatility is extreme or the index is sharply off its recent high."""
    if "^NSEI" not in idx: return None
    raw = idx["^NSEI"]
    d = rs.prepare(raw, c).dropna(subset=["atr_ratio"])
    if d.empty: return None
    m, hi = d.iloc[-1], raw.Close.iloc[-20:].max()
    if m.atr_ratio >= c.atr_extreme: return f"Nifty volatility extreme, ATR ratio {m.atr_ratio:.2f}"
    if m.Close <= (1 - c.mkt_dd) * hi: return f"Nifty is {100*(1-m.Close/hi):.0f}% below its 20-day high"
    return None

@st.cache_data(ttl=900, show_spinner=False)
def analyze(tk, capital, risk, short):
    c = cfg(capital, risk)
    data = fetch(tk)
    block = market_block(fetch(("^NSEI",)), c)
    prepared = {t: rs.prepare(df, c) for t, df in data.items()}
    ref = max((d.index[-1].date() for d in prepared.values()), default=None)
    rows = [r for t, d in prepared.items() if (r := rs.screen_one(t, d, c, short, ref, block))]
    return pd.DataFrame(rows), prepared, dict(missing=[t for t in tk if t not in data], ref=ref, block=block)

# ------------------------------------------------------------------ visual helpers
st.markdown("""<style>
.hero{background:linear-gradient(90deg,#0f172a,#1e3a5f);padding:18px 24px;border-radius:12px;color:#fff;margin-bottom:14px}
.hero b{font-size:27px}.hero div{opacity:.8;font-size:14px;margin-top:2px}
.card{border:1px solid rgba(128,128,128,.3);border-radius:10px;padding:12px 14px;margin:8px 0}
.row{display:flex;justify-content:space-between;align-items:center;gap:8px}
.bar{display:flex;height:14px;border-radius:7px;overflow:hidden;margin:9px 0 5px}
.sm{font-size:13px;opacity:.85}
.banner{border-left:6px solid;border-radius:8px;padding:12px 16px;margin:10px 0;background:rgba(128,128,128,.08)}
[data-testid="stMetric"]{background:rgba(128,128,128,.08);border:1px solid rgba(128,128,128,.25);border-radius:12px;padding:10px 14px}
.stTabs [data-baseweb="tab"]{font-weight:600;font-size:15px}
.card{box-shadow:0 2px 10px rgba(0,0,0,.18)}
.hero{box-shadow:0 4px 18px rgba(0,0,0,.35);border:1px solid rgba(34,211,238,.25)}
#MainMenu,footer{visibility:hidden}
</style>
<div class="hero"><b>Regime Screener</b><div>Live daily data from Yahoo Finance. Run after 3:30 PM IST so the last candle is complete.</div></div>""", unsafe_allow_html=True)

def chip(text, color):
    return f'<span style="background:{color};color:#fff;padding:2px 10px;border-radius:12px;font-size:12px;font-weight:600;white-space:nowrap">{text}</span>'

def paint(df, maps):
    def f(v, m):
        c = m.get(v)
        return f"background-color:{c};color:white;font-weight:600" if c else ""
    sty = df.style.format(precision=2, na_rep="")
    for col, m in maps.items():
        if col in df.columns: sty = sty.map(lambda v, m=m: f(v, m), subset=[col])
    return sty

def trade_card(r, show_size=True):
    risk, rew = abs(r["entry"] - r["stop"]), abs(r["target"] - r["entry"])
    rp = 100 * risk / (risk + rew)
    act = r.get("action", "")
    size = (f"Buy {int(r['qty'])} shares · Risk ₹{r['risk_amt']:,.0f} · " if show_size else "") + f"Reward/risk {r['rr']:.2f} · Regime {r['regime']}"
    chase = f"<div class='sm' style='margin-top:4px'>⚠️ Skip the trade if the next open is beyond <b>{r['max_entry']:,.2f}</b> (the price has already run away).</div>" if r.get("max_entry") == r.get("max_entry") else ""
    st.markdown(f"""<div class="card"><div class="row"><b style="font-size:17px">{r['ticker']}</b>
    <span>{chip(r['signal'].replace('_', ' '), '#0ea5e9')} {chip(act, ACT_C.get(act, '#94a3b8')) if act else ''}</span></div>
    <div class="bar"><div style="width:{rp:.1f}%;background:#dc2626"></div><div style="width:{100-rp:.1f}%;background:#16a34a"></div></div>
    <div class="row sm"><span style="color:#dc2626"><b>Stop {r['stop']:,.2f}</b></span><span><b>Entry {r['entry']:,.2f}</b></span><span style="color:#16a34a"><b>Target {r['target']:,.2f}</b></span></div>
    <div class="sm" style="margin-top:6px">{size}</div>{chase}</div>""", unsafe_allow_html=True)

def gauge(title, value, rng, steps, fmt=".1f"):
    f = go.Figure(go.Indicator(mode="gauge+number", value=value, title={"text": title}, number={"valueformat": fmt},
        gauge={"axis": {"range": rng}, "bar": {"color": "#22d3ee", "thickness": .3},
               "steps": [{"range": [a, b], "color": c} for a, b, c in steps]}))
    f.update_layout(height=210, margin=dict(t=50, b=10, l=25, r=25))
    return f

def chart(d, r=None):
    d = d.iloc[-250:]
    f = make_subplots(rows=4, cols=1, shared_xaxes=True, row_heights=[.4, .2, .2, .2], vertical_spacing=.03,
                      subplot_titles=("Price, 20 SMA (blue) and 200 SMA (orange)", "ADX(14): range below 25, trend above 30", "ATR ratio: compression below 0.7, expansion above 1.8", "Z-score (20)"))
    f.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price",
                               increasing_line_color="#16a34a", decreasing_line_color="#dc2626"), 1, 1)
    f.add_trace(go.Scatter(x=d.index, y=d.sma200, name="200 SMA", line=dict(color="#f97316", width=2)), 1, 1)
    f.add_trace(go.Scatter(x=d.index, y=d.sma20, name="20 SMA", line=dict(color="#3b82f6", width=1.5)), 1, 1)
    f.add_trace(go.Scatter(x=d.index, y=d.adx, name="ADX", line=dict(color="#0ea5e9")), 2, 1)
    f.add_trace(go.Scatter(x=d.index, y=d.atr_ratio, name="ATR ratio", line=dict(color="#8b5cf6")), 3, 1)
    f.add_trace(go.Scatter(x=d.index, y=d.z, name="Z", line=dict(color="#475569")), 4, 1)
    f.add_hrect(y0=0, y1=25, fillcolor="#3b82f6", opacity=.08, line_width=0, row=2, col=1)
    f.add_hrect(y0=30, y1=80, fillcolor="#16a34a", opacity=.08, line_width=0, row=2, col=1)
    f.add_hrect(y0=0, y1=.7, fillcolor="#8b5cf6", opacity=.10, line_width=0, row=3, col=1)
    f.add_hrect(y0=1.8, y1=5, fillcolor="#f97316", opacity=.10, line_width=0, row=3, col=1)
    f.add_hrect(y0=2, y1=6, fillcolor="#dc2626", opacity=.08, line_width=0, row=4, col=1)
    f.add_hrect(y0=-6, y1=-2, fillcolor="#16a34a", opacity=.08, line_width=0, row=4, col=1)
    if r and r.get("status") == "TRADE":
        for y, c, t in ((r["entry"], "#475569", "Entry"), (r["stop"], "#dc2626", "Stop"), (r["target"], "#16a34a", "Target")):
            f.add_hline(y=y, line_color=c, line_dash="dash", annotation_text=f"{t} {y:,.2f}", annotation_position="top left", row=1, col=1)
    f.update_layout(height=780, xaxis_rangeslider_visible=False, showlegend=False, margin=dict(t=40, b=10))
    return f

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("**Scanner settings**")
    pick = st.selectbox("Stock list", ["Nifty 50", "My own list"])
    universe = st.text_area("NSE symbols (comma or one per line)", ", ".join(rs.NIFTY50 if pick == "Nifty 50" else []), height=160)
    capital = st.number_input("Capital (₹)", min_value=10000, value=1_000_000, step=50_000)
    risk = st.number_input("Risk per trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    max_pos = st.number_input("Max open positions", min_value=1, value=5)
    max_heat = st.number_input("Max total risk (% of capital)", min_value=0.5, value=4.0, step=0.5)
    max_sec = st.number_input("Max positions per sector", min_value=1, value=2)
    short = st.checkbox("Include short signals")
    bt = st.checkbox("Run backtest (slower)")
    if st.button("Refresh data", type="primary"):
        st.cache_data.clear()

idx = fetch(("^NSEI",))
if "^NSEI" in idx:
    m = rs.prepare(idx["^NSEI"], cfg(capital, risk)).dropna(subset=["adx", "sma200", "atr_ratio"]).iloc[-1]
    up = m.Close > m.sma200
    col = "#16a34a" if up and m.vol_state != "EXTREME" else "#f59e0b"
    st.markdown(f"""<div class="banner" style="border-color:{col}"><b>Market check: Nifty 50 {m.Close:,.0f}</b>
    &nbsp;{chip('Above 200 SMA' if up else 'Below 200 SMA', '#16a34a' if up else '#dc2626')}
    {chip('Regime ' + m.regime + ' (ADX ' + format(m.adx, '.0f') + ')', REGIME_C[m.regime])}
    {chip('Volatility ' + m.vol_state + ' (' + format(m.atr_ratio, '.2f') + ')', VOL_C[m.vol_state])}
    <div class="sm" style="margin-top:6px">{'Longs have market support.' if up else 'Market is weak: be selective with longs.'}</div></div>""", unsafe_allow_html=True)

_blk = market_block(idx, cfg(capital, risk))
if _blk:
    st.markdown(f"""<div class="banner" style="border-color:#dc2626;background:#dc262622"><b style="font-size:18px">🛑 MARKET KILL-SWITCH ON: new long trades are blocked</b>
    <div class="sm">{_blk}. Capital protection comes first; wait for the market to calm down.</div></div>""", unsafe_allow_html=True)

tab_scan, tab_look = st.tabs(["Scanner", "Look up any stock or index"])

# ------------------------------------------------------------------ scanner
with tab_scan:
    tk = tuple(x.strip().upper() for x in universe.replace("\n", ",").split(",") if x.strip())
    if not tk:
        st.warning("Add at least one NSE symbol in the sidebar.")
    else:
        with st.spinner(f"Analysing {len(tk)} stocks..."):
            res, prepared, health = analyze(tk, capital, risk, short)
        if res.empty:
            st.error("No data came back. Check the symbols or press Refresh data in a minute.")
        else:
            res = res.copy(); res["action"] = ""
            res["sector"] = res.ticker.map(lambda t: rs.SECTOR.get(t, t))
            heat, n, sec_n = 0.0, 0, {}
            for i in res[res.status == "TRADE"].sort_values("rr", ascending=False).index:
                sec = res.at[i, "sector"]
                if sec_n.get(sec, 0) >= max_sec:
                    res.at[i, "action"] = "skip (sector)"
                elif n < max_pos and heat + res.at[i, "risk_amt"] <= capital * max_heat / 100:
                    res.at[i, "action"] = "YES"; heat += res.at[i, "risk_amt"]; n += 1; sec_n[sec] = sec_n.get(sec, 0) + 1
                else:
                    res.at[i, "action"] = "skip (limit)"
            taken = res[res["action"] == "YES"]
            a, b, w, i_, h = st.columns(5)
            a.metric("Data as of", str(res.date.max()))
            b.metric("🟢 Trade", int((res.status == "TRADE").sum()))
            w.metric("🟡 Watch", int((res.status == "WATCH").sum()))
            i_.metric("⚪ Idle", int((res.status == "IDLE").sum()))
            h.metric("Risk in plan", f"₹{heat:,.0f}", f"{100*heat/capital:.2f}% of capital", delta_color="off")
            flagged = res[res.note.str.startswith(("STALE", "DATA CHECK"))]
            with st.expander(f"Data health: {'all clear' if flagged.empty and not health['missing'] else 'ATTENTION NEEDED'}"):
                st.write(f"Latest trading date in the data: **{health['ref']}**. Received {len(prepared)} of {len(tk)} stocks.")
                if health["missing"]: st.warning("No usable data for: " + ", ".join(health["missing"]))
                for _, fr in flagged.iterrows(): st.warning(f"{fr['ticker']}: {fr['note']}")
            cols = ["ticker", "action", "sector", "signal", "close", "entry", "stop", "target", "max_entry", "rr", "qty", "risk_amt", "regime", "adx", "z", "atr_ratio", "vol_state", "size_mult"]
            maps = {"status": STATUS_C, "regime": REGIME_C, "vol_state": VOL_C, "action": ACT_C}
            t0, t1, t2, t3, t4 = st.tabs(["Overview", "Trade plan", "Watch (compression)", "All stocks", "Chart a stock"])
            with t0:
                c1, c2 = st.columns([3, 2])
                tm = go.Figure(go.Treemap(labels=res.ticker, parents=[""] * len(res), values=[1] * len(res),
                    marker=dict(colors=[STATUS_C[s] for s in res.status]), textinfo="label+text",
                    text=[f"{rg}<br>ADX {a_:.0f}" for rg, a_ in zip(res.regime, res.adx)], textfont=dict(color="white")))
                tm.update_layout(height=380, margin=dict(t=30, b=0, l=0, r=0), title="Every stock at a glance (green = trade, amber = watch, grey = idle)")
                c1.plotly_chart(tm, width="stretch")
                rc = res.regime.value_counts()
                dn = go.Figure(go.Pie(labels=rc.index, values=rc.values, hole=.55, marker=dict(colors=[REGIME_C[k] for k in rc.index])))
                dn.update_layout(height=380, margin=dict(t=40, b=0, l=0, r=0), title="Market regimes in your list")
                c2.plotly_chart(dn, width="stretch")
                mp = go.Figure()
                xmax, ymax = max(45, res.adx.max() + 5), max(2.5, res.atr_ratio.max() + .2)
                mp.add_vrect(x0=0, x1=25, fillcolor="#3b82f6", opacity=.07, line_width=0, annotation_text="RANGE: mean reversion", annotation_position="top left")
                mp.add_vrect(x0=30, x1=xmax, fillcolor="#16a34a", opacity=.07, line_width=0, annotation_text="TREND: breakouts only", annotation_position="top right")
                mp.add_hrect(y0=0, y1=.7, fillcolor="#8b5cf6", opacity=.10, line_width=0, annotation_text="Compression", annotation_position="bottom right")
                mp.add_hrect(y0=1.8, y1=ymax, fillcolor="#f97316", opacity=.10, line_width=0, annotation_text="Expansion", annotation_position="top left")
                for s_ in ("TRADE", "WATCH", "IDLE"):
                    d_ = res[res.status == s_]
                    mp.add_trace(go.Scatter(x=d_.adx, y=d_.atr_ratio, mode="markers+text", text=d_.ticker, textposition="top center",
                        name=s_, marker=dict(size=13 if s_ != "IDLE" else 9, color=STATUS_C[s_], line=dict(width=1, color="white"))))
                mp.update_layout(height=470, title="Regime map: where each stock sits", xaxis_title="ADX (trend strength)", yaxis_title="ATR ratio (volatility vs normal)",
                                 xaxis_range=[0, xmax], yaxis_range=[0, ymax], margin=dict(t=50, b=10))
                st.plotly_chart(mp, width="stretch")
            with t1:
                with st.expander("Before you place ANY order, check these by hand (the app cannot)"):
                    st.markdown("""- **Results or events:** is the company announcing earnings, a dividend, a split or an AGM in the next few days? Skip if yes.
- **News:** read the latest headlines for the stock. A drop with bad news is not a dip to buy.
- **Exchange surveillance:** make sure it is not on the ASM/GSM list or in the trade-to-trade segment, and not stuck near a circuit limit.
- **Shorts:** only possible in F&O stocks through futures, in lot sizes, and not if the stock is in the F&O ban list.
- **Big market events:** budget, RBI policy, elections and global shocks can gap everything. Consider staying out the day before.
- **Orders:** use a stop-loss (or GTT) order the moment you buy. Skip the trade if the next open is beyond the "skip" price shown.""")
                d = res[res.status == "TRADE"].sort_values("rr", ascending=False)
                if len(d):
                    st.write(f"**{len(d)} stock(s) passed every filter.** YES means it fits your position and risk limits.")
                    cc = st.columns(2)
                    for k, (_, r) in enumerate(d.iterrows()):
                        with cc[k % 2]: trade_card(r)
                    st.dataframe(paint(d[cols], maps), hide_index=True, width="stretch")
                    if len(taken): st.write(f"Capital used if all YES trades are taken: **₹{(taken.qty*taken.entry).sum():,.0f}** of ₹{capital:,.0f}.")
                else:
                    st.info("No stock passes every filter today. Sitting idle is a valid result.")
            with t2:
                d = res[res.status == "WATCH"]
                if len(d): st.dataframe(paint(d[["ticker", "close", "regime", "adx", "atr_ratio", "note"]], maps), hide_index=True, width="stretch")
                else:
                    st.info("No stocks are compressed (ATR ratio under 0.7) today. The closest ones are below.")
                    st.dataframe(paint(res.nsmallest(8, "atr_ratio")[["ticker", "close", "regime", "adx", "atr_ratio", "vol_state"]], maps), hide_index=True, width="stretch")
            with t3:
                st.dataframe(paint(res[["ticker", "status"] + cols[2:] + ["note"]], maps), hide_index=True, width="stretch")
                st.download_button("Download CSV", res.to_csv(index=False), "screener_results.csv", "text/csv")
            with t4:
                sel = st.selectbox("Stock", res.ticker.tolist(), key="scan_sel")
                st.plotly_chart(chart(prepared[sel], res.set_index("ticker").loc[sel].to_dict()), width="stretch")
                st.caption(res.set_index("ticker").at[sel, "note"] or "No signal note.")
            if bt:
                c = cfg(capital, risk)
                tr = pd.DataFrame([x for t, d in prepared.items() for x in rs.backtest_ticker(t, d, c)])
                if len(tr):
                    sg = tr.groupby(["signal", "regime"]).apply(rs.stats, include_groups=False).reset_index()
                    st.subheader("Backtest: average result per trade by regime")
                    bf = go.Figure(go.Bar(x=sg.signal + " in " + sg.regime, y=sg.avg_R, marker_color=["#16a34a" if v > 0 else "#dc2626" for v in sg.avg_R],
                                          text=sg.avg_R.round(2), textposition="outside"))
                    bf.update_layout(height=380, yaxis_title="Average R per trade", margin=dict(t=20, b=10))
                    st.plotly_chart(bf, width="stretch")
                    st.caption("Green bars made money on average, red bars lost. The strategy should look best in the regime it is designed for.")
                    st.subheader("Did the filters help?")
                    st.dataframe(tr.groupby(["signal", "passes"]).apply(rs.stats, include_groups=False))
                    st.subheader("Walk-forward (past 3 years only)")
                    st.dataframe(rs.walk_forward(tr), hide_index=True)

# ------------------------------------------------------------------ any stock / index
with tab_look:
    st.write("Type any stock or index. Index names like Nifty, Bank Nifty, Sensex, Nifty IT, India VIX, S&P 500 and Nasdaq work in any mode.")
    c1, c2 = st.columns([2, 1])
    q = c1.text_input("Name or symbol", "BANK NIFTY", key="q")
    market = c2.selectbox("Market", ["NSE stock", "BSE stock", "Global (exact Yahoo symbol, e.g. AAPL, BTC-USD)"], key="mk")
    do_bt = st.checkbox("Also backtest this symbol", key="bt1")
    if q.strip():
        sym = resolve(q, market)
        st.caption(f"Yahoo symbol used: {sym}")
        df = fetch_any(sym)
        if len(df) < 260:
            st.error(f"Not enough data for {sym} (need about a year of daily history). Check the spelling or the Market setting. For an index, try its name (Nifty 50, Bank Nifty, Sensex, Nifty IT) or its Yahoo symbol such as ^NSEI.")
        else:
            c = cfg(capital, risk)
            d = rs.prepare(df, c)
            r = rs.screen_one(sym, d, c, True)
            indian = sym.endswith((".NS", ".BO")) or sym in ("^NSEI", "^BSESN", "^NSEBANK", "^NSMIDCP", "^CRSLDX", "^INDIAVIX") or sym.startswith("^CNX")
            last = d.dropna(subset=["adx", "atr_ratio", "sma200", "z"]).iloc[-1]
            chg = 100 * (d.Close.iloc[-1] / d.Close.iloc[-2] - 1)
            stt = r["status"] if r else "IDLE"
            msg = {"TRADE": f"TRADE: {r['note']} ({r['signal'].replace('_', ' ')})" if r else "", "WATCH": "WATCH: " + (r["note"] if r else ""),
                   "IDLE": "IDLE: " + ((r or {}).get("note") or "no signal today, sit out")}[stt]
            st.markdown(f"""<div class="banner" style="border-color:{STATUS_C[stt]};background:{STATUS_C[stt]}22"><b style="font-size:20px">{msg}</b>
            <div style="margin-top:6px">{chip(f'{d.Close.iloc[-1]:,.2f} ({chg:+.2f}%)', '#334155')} {chip(last.regime, REGIME_C[last.regime])}
            {chip(last.vol_state, VOL_C[last.vol_state])} {chip('Above 200 SMA' if last.Close > last.sma200 else 'Below 200 SMA', '#16a34a' if last.Close > last.sma200 else '#dc2626')}
            <span class="sm">as of {d.index[-1].date()}</span></div></div>""", unsafe_allow_html=True)
            if stt == "TRADE":
                trade_card({**r, "action": ""}, show_size=indian)
                if not indian: st.info("Share quantity is not shown: your capital is in rupees but this symbol trades in another currency. Use the levels only.")
                if sym.startswith("^"): st.info("An index cannot be bought directly. Use an index ETF, futures or options if you want to act on it.")
            g1, g2, g3 = st.columns(3)
            g1.plotly_chart(gauge("ADX (trend strength)", last.adx, [0, 60], [(0, 25, "rgba(59,130,246,.40)"), (25, 30, "rgba(148,163,184,.30)"), (30, 60, "rgba(22,163,74,.40)")]), width="stretch")
            g2.plotly_chart(gauge("ATR ratio (volatility)", last.atr_ratio, [0, 3], [(0, .7, "rgba(139,92,246,.45)"), (.7, 1.8, "rgba(148,163,184,.30)"), (1.8, 2.2, "rgba(249,115,22,.45)"), (2.2, 3, "rgba(220,38,38,.40)")], ".2f"), width="stretch")
            g3.plotly_chart(gauge("Z-score (stretch)", last.z, [-4, 4], [(-4, -2, "rgba(22,163,74,.40)"), (-2, 2, "rgba(148,163,184,.30)"), (2, 4, "rgba(220,38,38,.40)")], ".2f"), width="stretch")
            rows = [("ADX regime", f"ADX {last.adx:.1f}", {"RANGE": ("✅", "Range: mean reversion allowed"), "TREND": ("✅", "Trend: breakouts only"), "TRANSITION": ("⚠️", "25 to 30: no new trades")}[last.regime]),
                    ("Volatility", f"ATR ratio {last.atr_ratio:.2f}", {"COMPRESSION": ("👀", "Compression: watch for breakout"), "NORMAL": ("✅", "Normal"), "EXPANSION": ("⚠️", "Expansion: size cut 50%"), "EXTREME": ("⛔", "Extreme: no new trades")}[last.vol_state]),
                    ("200 SMA", f"{last.Close:,.2f} vs {last.sma200:,.2f}", ("✅", "Longs allowed") if last.Close > last.sma200 else ("⚠️", "Shorts only")),
                    ("Z-score", f"{last.z:.2f}", ("👀", "Stretched beyond ±2") if abs(last.z) >= 2 else ("✅", "Within ±2"))]
            st.markdown("".join(f'<div class="card row"><span><b>{n_}</b> &nbsp;<span class="sm">{v}</span></span><span>{i} {t}</span></div>' for n_, v, (i, t) in rows), unsafe_allow_html=True)
            st.plotly_chart(chart(d, r), width="stretch")
            if do_bt:
                tr = pd.DataFrame(rs.backtest_ticker(sym, d, c))
                if len(tr):
                    sg = tr.groupby(["signal", "regime"]).apply(rs.stats, include_groups=False).reset_index()
                    bf = go.Figure(go.Bar(x=sg.signal + " in " + sg.regime, y=sg.avg_R, marker_color=["#16a34a" if v > 0 else "#dc2626" for v in sg.avg_R]))
                    bf.update_layout(height=340, title="Average result per trade by regime (green = profit)", yaxis_title="Average R")
                    st.plotly_chart(bf, width="stretch")
                    st.dataframe(sg, hide_index=True)
                else:
                    st.write("No historical signals for this symbol.")

st.caption("Entry is the last close; place orders at the next open and recheck levels. Backtests assume 0.3% round-trip costs and use today\u2019s Nifty 50 members, so they flatter the real edge. Entry triggers, stops, targets and portfolio limits are assumptions, not from the source slides. Not investment advice.")
