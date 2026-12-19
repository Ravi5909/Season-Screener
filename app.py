import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
import regime_screener as rs

st.set_page_config(page_title="Regime Screener", layout="wide")
st.title("Regime screener")
st.caption("Live daily data from Yahoo Finance. Run after 3:30 PM IST so the last candle is complete.")

INDEX = {"NIFTY": "^NSEI", "NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "BANK NIFTY": "^NSEBANK", "BANKNIFTY": "^NSEBANK",
         "NIFTY BANK": "^NSEBANK", "NIFTY IT": "^CNXIT", "NIFTY AUTO": "^CNXAUTO", "NIFTY PHARMA": "^CNXPHARMA",
         "NIFTY FMCG": "^CNXFMCG", "NIFTY METAL": "^CNXMETAL", "NIFTY ENERGY": "^CNXENERGY", "NIFTY REALTY": "^CNXREALTY",
         "NIFTY PSU BANK": "^CNXPSUBANK", "INDIA VIX": "^INDIAVIX", "S&P 500": "^GSPC", "NASDAQ": "^IXIC", "DOW JONES": "^DJI"}

def resolve(text, market):
    s = text.strip().upper()
    if s in INDEX: return INDEX[s]
    if s.startswith("^") or any(ch in s for ch in ".-="): return s
    if market.startswith("NSE"): return s + ".NS"
    if market.startswith("BSE"): return s + ".BO"
    return s

def cfg(capital, risk):
    c = rs.Config(); c.capital, c.risk_pct = capital, risk / 100
    return c

@st.cache_data(ttl=900, show_spinner=False)
def fetch(tickers):
    return rs.load_yahoo(list(tickers), "5y")

@st.cache_data(ttl=900, show_spinner=False)
def fetch_any(sym):
    import yfinance as yf
    df = yf.Ticker(sym).history(period="5y", auto_adjust=True)
    if len(df): df.index = df.index.tz_localize(None)
    return df

@st.cache_data(ttl=900, show_spinner=False)
def analyze(tk, capital, risk, short):
    c = cfg(capital, risk)
    prepared = {t: rs.prepare(df, c) for t, df in fetch(tk).items()}
    rows = [r for t, d in prepared.items() if (r := rs.screen_one(t, d, c, short))]
    return pd.DataFrame(rows), prepared

def chart(d):
    d = d.iloc[-250:]
    f = make_subplots(rows=4, cols=1, shared_xaxes=True, row_heights=[.4, .2, .2, .2], vertical_spacing=.03,
                      subplot_titles=("Price, 20 and 200 SMA", "ADX(14): range below 25, trend above 30", "ATR ratio: compression below 0.7, expansion above 1.8", "Z-score (20)"))
    f.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price"), 1, 1)
    f.add_trace(go.Scatter(x=d.index, y=d.sma200, name="200 SMA"), 1, 1)
    f.add_trace(go.Scatter(x=d.index, y=d.sma20, name="20 SMA"), 1, 1)
    f.add_trace(go.Scatter(x=d.index, y=d.adx, name="ADX"), 2, 1)
    f.add_trace(go.Scatter(x=d.index, y=d.atr_ratio, name="ATR ratio"), 3, 1)
    f.add_trace(go.Scatter(x=d.index, y=d.z, name="Z"), 4, 1)
    for r_, ys in ((2, (25, 30)), (3, (.7, 1.8, 2.2)), (4, (-2, 2))):
        for y in ys: f.add_hline(y=y, line_dash="dot", row=r_, col=1)
    f.update_layout(height=760, xaxis_rangeslider_visible=False, showlegend=False, margin=dict(t=40, b=10))
    return f

with st.sidebar:
    st.markdown("**Scanner settings**")
    pick = st.selectbox("Stock list", ["Nifty 50", "My own list"])
    universe = st.text_area("NSE symbols (comma or one per line)", ", ".join(rs.NIFTY50 if pick == "Nifty 50" else []), height=160)
    capital = st.number_input("Capital (₹)", min_value=10000, value=1_000_000, step=50_000)
    risk = st.number_input("Risk per trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    max_pos = st.number_input("Max open positions", min_value=1, value=5)
    max_heat = st.number_input("Max total risk (% of capital)", min_value=0.5, value=4.0, step=0.5)
    short = st.checkbox("Include short signals")
    bt = st.checkbox("Run backtest (slower)")
    if st.button("Refresh data", type="primary"):
        st.cache_data.clear()

idx = fetch(("^NSEI",))
if "^NSEI" in idx:
    m = rs.prepare(idx["^NSEI"], cfg(capital, risk)).dropna(subset=["adx", "sma200", "atr_ratio"]).iloc[-1]
    side = "above" if m.Close > m.sma200 else "below"
    msg = f"Nifty 50 is {side} its 200 SMA. Regime {m.regime} (ADX {m.adx:.0f}), volatility {m.vol_state} (ATR ratio {m.atr_ratio:.2f}). "
    (st.success if side == "above" and m.vol_state != "EXTREME" else st.warning)(msg + ("Longs have market support." if side == "above" else "Market is weak: be selective with longs."))

tab_scan, tab_look = st.tabs(["Scanner", "Look up any stock or index"])

# ------------------------------------------------------------------ scanner
with tab_scan:
    tk = tuple(x.strip().upper() for x in universe.replace("\n", ",").split(",") if x.strip())
    if not tk:
        st.warning("Add at least one NSE symbol in the sidebar.")
    else:
        with st.spinner(f"Analysing {len(tk)} stocks..."):
            res, prepared = analyze(tk, capital, risk, short)
        if res.empty:
            st.error("No data came back. Check the symbols or press Refresh data in a minute.")
        else:
            res = res.copy(); res["action"] = ""
            heat, n = 0.0, 0
            for i in res[res.status == "TRADE"].sort_values("rr", ascending=False).index:
                if n < max_pos and heat + res.at[i, "risk_amt"] <= capital * max_heat / 100:
                    res.at[i, "action"] = "YES"; heat += res.at[i, "risk_amt"]; n += 1
                else:
                    res.at[i, "action"] = "skip (limit)"
            taken = res[res["action"] == "YES"]
            a, b, w, i_, h = st.columns(5)
            a.metric("Data as of", str(res.date.max()))
            b.metric("Trade", int((res.status == "TRADE").sum()))
            w.metric("Watch", int((res.status == "WATCH").sum()))
            i_.metric("Idle", int((res.status == "IDLE").sum()))
            h.metric("Risk in plan", f"₹{heat:,.0f}", f"{100*heat/capital:.2f}% of capital", delta_color="off")
            cols = ["ticker", "action", "signal", "close", "entry", "stop", "target", "rr", "qty", "risk_amt", "regime", "adx", "z", "atr_ratio", "size_mult"]
            t1, t2, t3, t4 = st.tabs(["Trade plan", "Watch (compression)", "All stocks", "Chart a stock"])
            with t1:
                d = res[res.status == "TRADE"]
                if len(d):
                    st.dataframe(d[cols], hide_index=True, width="stretch")
                    if len(taken): st.write(f"Capital used if all YES trades are taken: ₹{(taken.qty*taken.entry).sum():,.0f} of ₹{capital:,.0f}.")
                else:
                    st.info("No stock passes every filter today. Sitting idle is a valid result.")
            with t2:
                d = res[res.status == "WATCH"]
                st.dataframe(d[["ticker", "close", "regime", "adx", "atr_ratio", "note"]], hide_index=True, width="stretch") if len(d) else st.info("No compression setups.")
            with t3:
                st.dataframe(res[["ticker", "status"] + cols[2:] + ["note"]], hide_index=True, width="stretch")
                st.download_button("Download CSV", res.to_csv(index=False), "screener_results.csv", "text/csv")
            with t4:
                sel = st.selectbox("Stock", res.ticker.tolist(), key="scan_sel")
                st.plotly_chart(chart(prepared[sel]), width="stretch")
                st.caption(res.set_index("ticker").at[sel, "note"] or "No signal note.")
            if bt:
                c = cfg(capital, risk)
                tr = pd.DataFrame([x for t, d in prepared.items() for x in rs.backtest_ticker(t, d, c)])
                if len(tr):
                    st.subheader("Same strategy by regime (unfiltered, R-multiples net of costs)")
                    st.dataframe(tr.groupby(["signal", "regime"]).apply(rs.stats, include_groups=False))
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
            st.error(f"Not enough data for {sym} (need about a year of daily history). Check the spelling or the Market setting.")
        else:
            c = cfg(capital, risk)
            d = rs.prepare(df, c)
            r = rs.screen_one(sym, d, c, True)
            last = d.dropna(subset=["adx", "atr_ratio", "sma200", "z"]).iloc[-1]
            chg = 100 * (d.Close.iloc[-1] / d.Close.iloc[-2] - 1)
            k = st.columns(5)
            k[0].metric("Close", f"{d.Close.iloc[-1]:,.2f}", f"{chg:+.2f}%")
            k[1].metric("Regime", last.regime, f"ADX {last.adx:.0f}", delta_color="off")
            k[2].metric("Volatility", last.vol_state, f"ATR ratio {last.atr_ratio:.2f}", delta_color="off")
            k[3].metric("200 SMA", "Above" if last.Close > last.sma200 else "Below", f"{100*(last.Close/last.sma200-1):+.1f}%", delta_color="off")
            k[4].metric("Z-score", f"{last.z:.2f}", f"as of {d.index[-1].date()}", delta_color="off")
            checks = pd.DataFrame([
                ("ADX regime", f"ADX {last.adx:.1f}", {"RANGE": "Range: mean reversion allowed", "TREND": "Trend: breakouts only", "TRANSITION": "25 to 30: no new trades"}[last.regime]),
                ("Volatility (ATR ratio)", f"{last.atr_ratio:.2f}", {"COMPRESSION": "Compression: watch for breakout", "NORMAL": "Normal", "EXPANSION": "Expansion: size cut 50%", "EXTREME": "Extreme: no new trades"}[last.vol_state]),
                ("200 SMA", f"{last.Close:,.2f} vs {last.sma200:,.2f}", "Longs allowed" if last.Close > last.sma200 else "Shorts only"),
                ("Z-score (20)", f"{last.z:.2f}", "Stretched (beyond ±2)" if abs(last.z) >= 2 else "Within ±2"),
            ], columns=["Check", "Value", "Reading"])
            st.dataframe(checks, hide_index=True, width="stretch")
            if r and r["status"] == "TRADE":
                st.success(f"{r['note']}: {r['signal']}. Entry {r['entry']}, stop {r['stop']}, target {r['target']}, R:R {r['rr']}.")
                if sym.startswith("^"): st.info("An index cannot be bought directly. Use an index ETF, futures or options if you want to act on it.")
            elif r and r["status"] == "WATCH":
                st.warning(r["note"])
            else:
                st.info((r or {}).get("note") or "No signal today. Sit idle.")
            st.plotly_chart(chart(d), width="stretch")
            if do_bt:
                tr = pd.DataFrame(rs.backtest_ticker(sym, d, c))
                if len(tr):
                    st.subheader("History of this symbol by regime (unfiltered, R-multiples net of costs)")
                    st.dataframe(tr.groupby(["signal", "regime"]).apply(rs.stats, include_groups=False))
                else:
                    st.write("No historical signals for this symbol.")

st.caption("Entry is the last close; place orders at the next open and recheck levels. Entry triggers, stops, targets and portfolio limits are assumptions, not from the source slides. Not investment advice.")
