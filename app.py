import os
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from market import MODELS, simulate, demo
from pipeline import load, run

st.set_page_config(page_title="Gridline | Energy markets", layout="wide")
st.sidebar.title("Gridline")
st.sidebar.caption("ENERGY MARKET LAB  /  UTC")
source = st.sidebar.radio("Training data", ["Synthetic demo", "Upload CSV"])
upload = st.sidebar.file_uploader("Hourly history", type="csv") if source == "Upload CSV" else None
st.sidebar.download_button("Example CSV", demo().to_csv(index=False), "hourly.csv")
model = st.sidebar.selectbox("Forecast model", MODELS)
days = st.sidebar.slider("Evaluation days", 1, 21, 7)
st.sidebar.caption("Training replaces the current snapshot. Scheduled refreshes use the worker’s configured source.")
train = st.sidebar.button("Train & evaluate", type="primary", disabled=source=="Upload CSV" and upload is None)
st.sidebar.button("Reload latest snapshot")
snapshot = load()
if train or (snapshot is None and not os.getenv("DATABASE_URL")):
    try:
        with st.spinner("Checking readings and fitting daily forecasts…"):
            run(upload if upload is not None else "", model, days)
            snapshot = load()
    except (ValueError, OSError, pd.errors.ParserError) as exc:
        st.error(str(exc))
if snapshot is None:
    st.info("Waiting for the first successful run. Reload the snapshot after training.")
    st.stop()
df, result, m = snapshot
future, test = result.iloc[-24:], result.iloc[:-24]
st.title("Power market outlook")
st.caption(f"{m['source']}  /  {m['model']}  /  {m['days']} evaluation days  /  "
           f"Updated {m['updated'][:16].replace('T',' ')} UTC")
if m["demo"]:
    st.info("Synthetic 2025 history · Forecast dates follow the dataset. All trades are hypothetical.")
a,b,c,d = st.columns(4)
a.metric("Next 24h peak demand", f"{future.demand_mw_forecast.max():,.0f} MW")
b.metric("Next 24h mean price", f"{future.price_forecast.mean():,.2f}")
c.metric("Demand MAE · MW", f"{m['scores']['demand_mw']['MAE']:,.1f}")
d.metric("Price MAE · units/MWh", f"{m['scores']['price']['MAE']:,.2f}")

def chart(data, title, unit):
    fig = px.line(data, color_discrete_sequence=["#138B81","#4976D0","#E09143"])
    fig.update_layout(title=title, xaxis_title="UTC", yaxis_title=unit, hovermode="x unified",
                      legend=dict(orientation="h", title=None, y=-.22), height=380,
                      margin=dict(l=10,r=10,t=50,b=5))
    st.plotly_chart(fig, width="stretch")

outlook, trends, accuracy, trading, notes = st.tabs(
    ["Forecast", "Market patterns", "Model performance", "Trading simulator", "Analyst report"])
with outlook:
    col = st.radio("Series", ["price","demand_mw"], horizontal=True)
    unit = "units/MWh" if col=="price" else "MW"
    chart(result.tail(96)[[col,col+"_forecast",col+"_baseline"]].set_axis(
        ["Observed","Forecast","Yesterday"], axis=1), "Recent forecasts and next 24 hours", unit)
    st.dataframe(future.filter(like="_forecast"), width="stretch")
    st.download_button("Forecast CSV", future.filter(like="_forecast").to_csv(), "forecast.csv")
with trends:
    field = st.selectbox("Market variable", df.columns)
    chart(df[[field]].resample("D").mean(), "Daily averages", field)
    left,right = st.columns(2)
    with left:
        hourly = df.groupby([df.index.hour, df.index.dayofweek >= 5])[field].mean().unstack()
        hourly.columns = ["Weekday","Weekend"]
        st.subheader("Average by UTC hour")
        st.line_chart(hourly)
    with right:
        st.subheader("Hourly correlations")
        fig, ax = plt.subplots(figsize=(6,3))
        sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
with accuracy:
    st.write("Each daily forecast uses only earlier observations. Lower errors are better.")
    st.dataframe(pd.DataFrame(m["scores"]).T, width="stretch")
    chart(pd.DataFrame({"Model": test.price_forecast-test.price,
                        "Yesterday":test.price_baseline-test.price}), "Price forecast errors", "units/MWh")
    st.download_button("Evaluation CSV", test.to_csv(), "evaluation.csv")
with trading:
    st.write("Each position settles 1 MWh against yesterday’s same-hour price. "
             "Spread trades when the absolute forecast difference exceeds margin plus fee.")
    a,b,c = st.columns(3)
    strategy = a.selectbox("Position rule", ["Spread","Long","Flat"])
    edge = b.number_input("Minimum margin", 0., value=5., disabled=strategy!="Spread")
    fee = c.number_input("Fee per MWh", 0., value=1.)
    book = simulate(result, edge, fee, strategy)
    a,b,c,d = st.columns(4)
    trades = int(book.position.abs().sum())
    a.metric("Positions", trades)
    b.metric("Fees", f"{trades*fee:,.2f}")
    c.metric("Net P&L", f"{book.net.sum():,.2f}")
    d.metric("Worst drawdown", f"{book.drawdown.min():,.2f}")
    chart(book[["equity","drawdown"]], "Cumulative simulated P&L", "currency units")
    st.download_button("Hourly ledger", book.to_csv(), "ledger.csv")
with notes:
    st.caption(m["agent"]+" · Uses default trading parameters")
    st.markdown(m["report"])
    st.download_button("Download Markdown", m["source"]+"\n\n"+m["report"], "report.md")


