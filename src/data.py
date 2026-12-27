# - Data engineering: create, validate and clean the dataset
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "battery_data.csv"
FEATURES = ["battery_age_months", "charge_cycles", "daily_usage_hours",
            "avg_temperature_c", "fast_charging_percent"]
RANGES = {"battery_age_months": (1, 60), "charge_cycles": (10, 1500),
          "daily_usage_hours": (1, 14), "avg_temperature_c": (20, 48),
          "fast_charging_percent": (0, 100)}

def generate_data(n=1500, seed=42):
    # - synthetic data (rule based + random noise)
    r = np.random.default_rng(seed)
    age = r.integers(1, 49, n)
    cycles = np.clip(age * r.uniform(15, 30, n), 10, 1500).round()
    usage = r.uniform(2, 12, n).round(1)
    temp = r.uniform(24, 45, n).round(1)
    fast = r.integers(0, 101, n)
    health = (101 - .15*age - .014*cycles - .5*usage - .35*np.maximum(temp-28, 0)
              - .03*fast + r.normal(0, 1.5, n))
    df = pd.DataFrame(dict(zip(FEATURES, [age, cycles, usage, temp, fast])))
    df["health_percent"] = np.clip(health, 40, 100).round(1)
    df["performance"] = pd.cut(df.health_percent, [0, 75, 85, 101],
                               labels=["Poor", "Average", "Good"])
    df.loc[r.choice(n, 30, replace=False), "avg_temperature_c"] = np.nan
    return df

def load_data():
    if not CSV.exists():
        generate_data().to_csv(CSV, index=False)
    df = pd.read_csv(CSV).drop_duplicates()
    # - data validation
    missing = set(FEATURES + ["health_percent", "performance"]) - set(df.columns)
    if missing:
        raise ValueError(f"Columns missing: {missing}")
    # - missing values are filled inside the model pipeline
    return df
