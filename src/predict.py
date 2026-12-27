# - prediction and logging (used by API and app)
import csv, datetime, joblib, pandas as pd
from src.data import FEATURES, ROOT

def predict(values: dict):
    b = joblib.load(ROOT / "models" / "model.joblib")
    X = pd.DataFrame([values])[FEATURES]
    out = {"performance": str(b["knn"].predict(X)[0]),
           "health_percent": round(float(min(100, max(0, b["linear"].predict(X)[0]))), 1),
           "usage_group": b["groups"][int(b["kmeans"].predict(X)[0])],
           "model_version": b["version"]}
    log = ROOT / "logs" / "predictions.csv"
    log.parent.mkdir(exist_ok=True)
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time"] + FEATURES + list(out))
        w.writerow([datetime.datetime.now()] + [values[k] for k in FEATURES] + list(out.values()))
    return out
