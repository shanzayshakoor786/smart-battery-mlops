# - Monitoring: data drift check
import joblib, pandas as pd
from src.data import ROOT, FEATURES

def check():
    log = ROOT / "logs" / "predictions.csv"
    if not log.exists():
        return print("No predictions yet.")
    new = pd.read_csv(log).tail(200)
    stats = joblib.load(ROOT / "models" / "model.joblib")["stats"]
    print("Predictions checked:", len(new))
    for f in FEATURES:
        shift = abs(new[f].mean() - stats[f][0]) / stats[f][1]
        print(f"{f:25s} shift={shift:.2f} {'DRIFT - check data / retrain' if shift > .5 else 'OK'}")

if __name__ == "__main__":
    check()
