# - Model development and model management
import json, hashlib, datetime, joblib
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.data import load_data, FEATURES, ROOT, CSV

def prep(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)

def train():
    df = load_data()
    X = df[FEATURES]
    Xtr, Xte, ctr, cte, htr, hte = train_test_split(
        X, df.performance, df.health_percent, test_size=.2,
        random_state=42, stratify=df.performance)
    # - KNN with best K (cross validation)
    grid = GridSearchCV(prep(KNeighborsClassifier()),
                        {"kneighborsclassifier__n_neighbors": range(3, 26, 2)}, cv=5)
    knn = grid.fit(Xtr, ctr).best_estimator_
    # - Linear Regression for health percent
    lin = prep(LinearRegression()).fit(Xtr, htr)
    # - K-Means for user groups
    km = prep(KMeans(n_clusters=3, n_init=10, random_state=42)).fit(Xtr)
    pred = knn.predict(Xte)
    metrics = {
        "best_k": grid.best_params_["kneighborsclassifier__n_neighbors"],
        "knn_accuracy": round(accuracy_score(cte, pred), 3),
        "confusion_matrix": confusion_matrix(cte, pred, labels=["Good", "Average", "Poor"]).tolist(),
        "linear_r2": round(r2_score(hte, lin.predict(Xte)), 3),
        "linear_mae": round(mean_absolute_error(hte, lin.predict(Xte)), 2)}
    # - quality gate
    if metrics["knn_accuracy"] < .70 or metrics["linear_r2"] < .70:
        raise SystemExit(f"Model rejected: {metrics}")
    # - group names ordered by average real health
    means = htr.groupby(km.predict(Xtr)).mean().sort_values()
    groups = {int(c): n for c, n in zip(means.index, ["Heavy wear", "Moderate wear", "Light wear"])}
    stats = {f: [float(Xtr[f].mean()), float(Xtr[f].std())] for f in FEATURES}
    # - model registry with versions
    reg = ROOT / "models" / "registry.json"
    history = json.loads(reg.read_text()) if reg.exists() else []
    version = len(history) + 1
    bundle = {"knn": knn, "linear": lin, "kmeans": km, "groups": groups,
              "stats": stats, "version": version}
    joblib.dump(bundle, ROOT / "models" / f"model_v{version}.joblib")
    joblib.dump(bundle, ROOT / "models" / "model.joblib")
    history.append({"version": version, "date": str(datetime.datetime.now()),
                    "data_hash": hashlib.md5(CSV.read_bytes()).hexdigest(), "metrics": metrics})
    reg.write_text(json.dumps(history, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics

if __name__ == "__main__":
    train()
