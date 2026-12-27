# - FastAPI backend
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.predict import predict

app = FastAPI(title="Smart Battery API")
class Battery(BaseModel):
    battery_age_months: float = Field(ge=1, le=60)
    charge_cycles: float = Field(ge=10, le=1500)
    daily_usage_hours: float = Field(ge=1, le=14)
    avg_temperature_c: float = Field(ge=20, le=48)
    fast_charging_percent: float = Field(ge=0, le=100)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def run(b: Battery):
    return predict(b.model_dump())
