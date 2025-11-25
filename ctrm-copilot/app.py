# app.py (FULL, patch with KPI cards + GARCH + PDF)
import streamlit as st
import pandas as pd
import plotly.graph_objs as go
import os
from data.data import fetch_commodity, DEFAULT_TICKERS, create_lag_features
from models.models import train_rf_forecaster, train_es_forecast
from risk.risk import historical_var, compute_volatility, simple_exposure_metrics
from llm.llm_agent import generate_summary
from models.garch_model import compute_garch_volatility
from utils.pdf_report import save_pdf_report
import yfinance as yf
import matplotlib.pyplot as plt
import tempfile

# USD->INR helper
def get_usd_to_inr():
    try:
        fx = yf.download("USDINR=X", period="5d", interval="1d", progress=False)
        if fx.empty:
            return 83
        return float(fx["Close"].iloc[-1])
    except Exception:
        return 83

st.set_page_config(layout="wide", page_title="CTRM Mini Copilot (INR, GARCH & PDF)")

st.title("CTRM Mini Copilot — Commodity Forecast & Risk (INR + GARCH + PDF)")

# Sidebar
st.sidebar.header("Controls")
ticker_name = st.sidebar.selectbox("Commodity", list(DEFAULT_TICKERS.keys()))
ticker = DEFAULT_TICKERS[ticker_name]
period = st.sidebar.selectbox("Data period", ["6mo", "1y", "2y", "5y"], index=2)
interval = st.sidebar.selectbox("Interval", ["1d", "1wk"], index=0)
forecast_horizon = st.sidebar.slider("Forecast horizon (days)", 3, 21, 7)
lags = st.sidebar.slider("Lag features (for RF)", 3, 10, 5)
enable_garch = st.sidebar.checkbox("Enable GARCH (if installed)", value=True)

# Fetch
with st.spinner("Fetching data..."):
    try:
        df = fetch_commodity(ticker, period=period, interval=interval)
        usd_inr = get_usd_to_inr()
        df["Close_INR"] = df["Close"] * usd_inr
    except Exception as e:
        st.error(f"Data fetch error: {e}")
        st.stop()

# MAIN CHART
st.subheader(f"{ticker_name} — Close Price (INR)")
fig = go.Figure()
fig.add_trace(go.Scatter(x=df.index, y=df["Close_INR"], name="Close (INR)"))
fig.update_layout(height=400, margin=dict(l=20, r=20, t=30, b=10))
st.plotly_chart(fig, use_container_width=True)

# Models / Forecasts
df_feat = create_lag_features(df, lags=lags)

col1, col2 = st.columns([2,1])

with col1:
    st.markdown("### Forecasts (INR)")
    try:
        rf_model, rf_preds = train_rf_forecaster(df_feat, n_forecast=forecast_horizon)
    except Exception as e:
        st.warning(f"RF failed: {e}")
        rf_model, rf_preds = None, []

    try:
        es_fit, es_preds = train_es_forecast(df["Close"].dropna(), n_forecast=forecast_horizon)
    except Exception as e:
        st.warning(f"ES failed: {e}")
        es_fit, es_preds = None, []

    # Convert forecasts to INR safely
    rf_preds_inr = [p * usd_inr for p in rf_preds] if rf_preds else []
    es_preds_inr = [p * usd_inr for p in es_preds] if es_preds else []

    future_index = pd.date_range(
        start=df.index[-1] + pd.Timedelta(days=1),
        periods=forecast_horizon,
        freq="D"
    )
    fcst_df = pd.DataFrame({"RF (INR)": rf_preds_inr, "ES (INR)": es_preds_inr}, index=future_index)
    st.dataframe(fcst_df.style.format("{:,.2f}"))

    # Plot recent + forecast
    plot_recent = df["Close_INR"].iloc[-200:]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=plot_recent.index, y=plot_recent.values, name="Close (INR)"))
    if not fcst_df["RF (INR)"].isnull().all():
        fig2.add_trace(go.Scatter(x=fcst_df.index, y=fcst_df["RF (INR)"], name="RF (INR)"))
    if not fcst_df["ES (INR)"].isnull().all():
        fig2.add_trace(go.Scatter(x=fcst_df.index, y=fcst_df["ES (INR)"], name="ES (INR)"))
    fig2.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=10))
    st.plotly_chart(fig2, use_container_width=True)

with col2:
    st.markdown("### Risk analytics (INR)")

    returns = df["Close"].pct_change().dropna()  # returns are currency independent

    def safe_float(x):
        try:
            if isinstance(x, pd.Series):
                x = x.iloc[0]
            return float(x)
        except:
            return None

    # Historical VaR & vol
    try:
        var_raw = historical_var(returns, level=0.95)
        var_95 = safe_float(var_raw)
    except:
        var_95 = None

    try:
        vol_raw = compute_volatility(returns, window=30)
        vol30 = safe_float(vol_raw)
    except:
        vol30 = None

    # GARCH (optional)
    garch_info = None
    if enable_garch:
        try:
            garch_info = compute_garch_volatility(returns)
        except Exception:
            garch_info = None

    latest_close_inr = safe_float(df["Close_INR"].iloc[-1]) or 0.0

    # KPI cards (simple styled columns)
    k1, k2 = st.columns(2)
    k1.metric("Latest Close (INR)", f"₹{latest_close_inr:,.2f}")
    if vol30 is not None:
        k2.metric("30d Annualized Vol", f"{vol30:.2%}")
    else:
        k2.metric("30d Annualized Vol", "N/A")

    k3, k4 = st.columns(2)
    if var_95 is not None:
        k3.metric("Historical VaR (95%)", f"{var_95:.2%}")
    else:
        k3.metric("Historical VaR (95%)", "N/A")
    if garch_info and "annualized_vol" in garch_info:
        k4.metric("GARCH Annualized Vol", f"{garch_info['annualized_vol']:.2%}")
    else:
        k4.metric("GARCH Annualized Vol", "N/A")

    st.markdown("**Exposure**")
    exposure = simple_exposure_metrics(df["Close"])
    st.write({
        "Mean Return (daily)": f"{exposure['mean_return']:.6f}",
        "Std Return (daily)": f"{exposure['std_return']:.6f}",
        "Max Drawdown": f"{exposure['max_drawdown']:.2%}"
    })

# Copilot & PDF
st.markdown("---")
st.subheader("Copilot & Reports")

question = st.text_area("Ask Copilot (e.g.: 'What is today's VaR?')")
if st.button("Ask Copilot"):
    rf_head = rf_preds_inr[:3] if rf_preds_inr else []
    es_head = es_preds_inr[:3] if es_preds_inr else []
    prompt = f"""
Commodity: {ticker_name}
Latest Close (INR): ₹{latest_close_inr:,.2f}
Volatility (30d): {vol30}
VaR95: {var_95}
Forecasts RF (first 3 in INR): {rf_head}
Forecasts ES (first 3 in INR): {es_head}
User question: {question}
Provide 3-6 bullet points.
"""
    summary = generate_summary(prompt)
    st.markdown("**Copilot answer:**")
    for line in summary.split("\n"):
        if line.strip():
            st.write(f"- {line.strip()}")

# PDF generation block
st.markdown("---")
st.markdown("### Export daily report (PDF)")

if st.button("Generate PDF Report"):
    with st.spinner("Creating report..."):
        tmpdir = tempfile.mkdtemp()
        chart_png = os.path.join(tmpdir, "chart.png")
        # save the main chart (plotly) as png via kaleido (works if installed)
        try:
            fig.write_image(chart_png, width=1200, height=600, engine="kaleido")
        except Exception:
            # fallback: save a quick matplotlib figure
            plt.figure(figsize=(10,4))
            plt.plot(df.index, df["Close_INR"])
            plt.title(f"{ticker_name} Close (INR)")
            plt.tight_layout()
            plt.savefig(chart_png)
            plt.close()

        metadata = {
            "Latest Close (INR)": f"₹{latest_close_inr:,.2f}",
            "30d Vol": f"{vol30:.2%}" if vol30 is not None else "N/A",
            "VaR95": f"{var_95:.2%}" if var_95 is not None else "N/A",
            "GARCH Vol": f"{garch_info['annualized_vol']:.2%}" if garch_info else "N/A"
        }
        summary_lines = [l for l in summary.split("\n") if l.strip()] if 'summary' in locals() and summary else None
        out_pdf = os.path.join(tmpdir, "ctrm_report.pdf")
        save_pdf_report(out_pdf, title=f"{ticker_name} Daily Report", metadata=metadata, charts=[chart_png], summary_lines=summary_lines)
        # show download link
        with open(out_pdf, "rb") as f:
            btn = st.download_button(label="Download PDF report", data=f, file_name="ctrm_report.pdf", mime="application/pdf")
        st.success("Report ready.")

st.caption("Notes: GARCH requires `arch` library; PNG export needs `kaleido`. If libraries are missing the app will fallback gracefully.")
