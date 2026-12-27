# Smart Battery Performance Prediction (Shanzay Shakoor, 2024-cse-094)

## Problem
Users cannot easily judge battery condition. We predict performance class and health %.

## Success criteria
KNN accuracy >= 0.70 and Linear Regression R2 >= 0.70 (enforced in train.py).

## 13 MLOps stages
| Stage | Where |
|---|---|
| 1 Planning | this file |
| 2 Development environment | requirements.txt, Anaconda |
| 3 Data engineering | src/data.py |
| 4 Data and features | 5 features, validation, median imputation, scaling |
| 5 Model development | src/train.py: KNN, Linear Regression, K-Means |
| 6 Model management | models/registry.json, versioned model files |
| 7 Containerization | Dockerfile |
| 8 API and app | api.py, app.py |
| 9 Cloud infrastructure | render.yaml (Render) |
| 10 CI/CD/CT | .github/workflows/mlops.yml |
| 11 Deployment | Render, from GitHub |
| 12 Monitoring | logs/predictions.csv, src/monitor.py |
| 13 Maintenance and governance | GOVERNANCE.md |
