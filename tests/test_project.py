from src.data import load_data, FEATURES
from src.train import train
from src.predict import predict

def test_data():
    assert set(FEATURES) <= set(load_data().columns)

def test_train_and_predict():
    train()
    r = predict(dict(zip(FEATURES, [12, 250, 5, 30, 30])))
    assert r["performance"] in ["Good", "Average", "Poor"]
    assert 0 <= r["health_percent"] <= 100
