# Model card and maintenance
- Use: education only, not a real battery diagnosis.
- Data: SYNTHETIC (generated in src/data.py with rules and noise). No personal data.
- Limitation: metrics show how well models learn these rules, not real phones.
- Retraining: weekly in GitHub Actions, or when monitor.py reports drift. Real retraining needs new real data.
- Release rule: tests and quality gate must pass.
- Rollback: copy models/model_vN.joblib over models/model.joblib.
- Owner: Shanzay Shakoor.
