# - Streamlit web app
import os, requests, streamlit as st
from src.predict import predict
from src.data import FEATURES, RANGES, ROOT

if not (ROOT / "models" / "model.joblib").exists():
    (ROOT / "models").mkdir(exist_ok=True)
    from src.train import train
    train()

st.set_page_config(page_title="Smart Battery Predictor", page_icon="🔋")
st.title("🔋 Smart Battery Performance Predictor")
st.caption("Student project trained on synthetic data | Version 2")
defaults = [18, 400, 6, 32, 40]
values = {f: st.slider(f.replace("_", " ").capitalize(), *RANGES[f], d)
          for f, d in zip(FEATURES, defaults)}
if st.button("Predict performance"):
    url = os.getenv("API_URL")
    r = requests.post(url + "/predict", json=values, timeout=10).json() if url else predict(values)
    show = {"Good": st.success, "Average": st.warning, "Poor": st.error}[r["performance"]]
    show(f"Performance (KNN): {r['performance']}")
    st.metric("Estimated battery health (Linear Regression)", f"{r['health_percent']}%")
    st.write(f"Usage group (K-Means): **{r['usage_group']}** | Model v{r['model_version']}")
