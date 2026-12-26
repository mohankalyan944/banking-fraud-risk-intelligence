import os

import pandas as pd
import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Fraud Risk Intelligence", layout="wide")
st.title("AI-Powered Banking Fraud Detection")


def api_get(path):
    response = requests.get(f"{API_URL}{path}", timeout=10)
    response.raise_for_status()
    return response.json()


try:
    summary = api_get("/analytics/summary")
except Exception as exc:
    st.error(f"Cannot reach API at {API_URL}: {exc}")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Transactions", summary["total_transactions"])
col2.metric("Assessed", summary["assessed_transactions"])
col3.metric("Flagged", summary["flagged_count"])

st.subheader("Risk distribution")
st.bar_chart(summary["risk_distribution"])

st.subheader("Transactions")
risk_band = st.selectbox("Risk band", ["", "low", "medium", "high"])
params = f"?risk_band={risk_band}" if risk_band else ""
transactions = api_get(f"/transactions{params}")
if transactions["items"]:
    st.dataframe(pd.DataFrame(transactions["items"]), use_container_width=True)
else:
    st.info("No transactions match this filter.")

st.subheader("Model evaluation")
metrics = api_get("/model/metrics")
st.json(metrics)
