import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
import regime_screener as rs

st.set_page_config(page_title="Regime Screener", layout="wide")
st.title("Regime screener")
st.caption("Live daily data from Yahoo Finance for NSE stocks. Run after 3:30 PM IST so the last candle is complete.")

PRESETS = {"Nifty 50": rs.NIFTY50, "My own list": []}
with st.sidebar:
    pick = st.selectbox("Stock list", list(PRESETS))
    universe = st.text_area("NSE symbols (comma or one per line)", ", ".join(PRESETS[pick]), height=180)
    capital = st.number_input("Capital (₹)", min_value=10000, value=1_000_000, step=50_000)
    risk = st.number_input("Risk per trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    st.markdown("**Portfolio limits**")
    max_pos = st.number_input("Max open positions", min_value=1, value=5)
    max_heat = st.number_input("Max total risk (% of capital)", min_value=0.5, value=4.0, step=0.5)
    short = st.checkbox("Include short signals")
    bt = st.checkbox("Run backtest (slower)")
    run = st.button("Refresh data and run", type="primary")

@st.cache_data(ttl=900, show_spinner=False)
def fetch(tickers):
    return rs.load_yahoo(list(tickers), "5y")

def chart(t, d):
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

if run or "ran" not in st.session_state:
    st.session_state["ran"] = True
    c = rs.Config(); c.capital, c.risk_pct = capital, risk / 100
    tk = [x.strip().upper() for x in universe.replace("\n", ",").split(",") if x.strip()]
    if not tk:
        st.warning("Add at least one NSE symbol in the sidebar."); st.stop()
    with st.spinner(f"Downloading {len(tk)} stocks..."):
        data = fetch(tuple(tk)); idx = fetch(("^NSEI",))
    prepared = {t: rs.prepare(df, c) for t, df in data.items()}
    rows = [r for t, d in prepared.items() if (r := rs.screen_one(t, d, c, short))]
    if not rows:
        st.error("No data came back. Check the symbols or try again in a minute."); st.stop()
    res = pd.DataFrame(rows)

    # market regime banner (Nifty 50 index)
    if "^NSEI" in idx:
        m = rs.prepare(idx["^NSEI"], c).dropna(subset=["adx", "sma200", "atr_ratio"]).iloc[-1]
        side = "above" if m.Close > m.sma200 else "below"
        msg = f"Nifty 50 is {side} its 200 SMA. Regime {m.regime} (ADX {m.adx:.0f}), volatility {m.vol_state} (ATR ratio {m.atr_ratio:.2f})."
        (st.success if side == "above" and m.vol_state != "EXTREME" else st.warning)(msg + (" Longs have market support." if side == "above" else " Market is weak: be selective with longs."))

    # portfolio limits: rank trades by reward/risk, keep within position and total-risk caps
    res["action"] = ""
    tr_idx = res[res.status == "TRADE"].sort_values("rr", ascending=False).index
    heat, n = 0.0, 0
    for i in tr_idx:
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
            st.dataframe(d[cols], hide_index=True, use_container_width=True)
            if len(taken):
                st.write(f"Capital used if all YES trades are taken: ₹{(taken.qty*taken.entry).sum():,.0f} of ₹{capital:,.0f}.")
        else:
            st.info("No stock passes every filter today. Sitting idle is a valid result.")
    with t2:
        d = res[res.status == "WATCH"]
        st.dataframe(d[["ticker", "close", "regime", "adx", "atr_ratio", "note"]], hide_index=True, use_container_width=True) if len(d) else st.info("No compression setups.")
    with t3:
        st.dataframe(res[["ticker", "status"] + cols[2:] + ["note"]], hide_index=True, use_container_width=True)
        st.download_button("Download CSV", res.to_csv(index=False), "screener_results.csv", "text/csv")
    with t4:
        sel = st.selectbox("Stock", res.ticker.tolist())
        st.plotly_chart(chart(sel, prepared[sel]), use_container_width=True)
        st.caption(res.set_index("ticker").at[sel, "note"] or "No signal note.")
    if bt:
        with st.spinner("Backtesting..."):
            tr = pd.DataFrame([x for t, d in prepared.items() for x in rs.backtest_ticker(t, d, c)])
        if len(tr):
            st.subheader("Same strategy by regime (unfiltered, R-multiples net of costs)")
            st.dataframe(tr.groupby(["signal", "regime"]).apply(rs.stats, include_groups=False))
            st.subheader("Did the filters help?")
            st.dataframe(tr.groupby(["signal", "passes"]).apply(rs.stats, include_groups=False))
            st.subheader("Walk-forward (past 3 years only)")
            st.dataframe(rs.walk_forward(tr), hide_index=True)
    st.caption("Entry is the last close; place orders at the next open and recheck levels. Entry triggers, stops, targets and portfolio limits are assumptions, not from the source slides. Not investment advice.")
