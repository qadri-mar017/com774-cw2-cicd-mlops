# COM774 CW2 - CI/CD Failure Prediction (MLOps)

Predicts whether a GitHub Actions CI/CD run will fail, using the GADFPD dataset
(Mendeley Data, DOI 10.17632/mggwn7rj9f.1, CC BY 4.0).

- Data versioning, experiment tracking, model registry and deployment: Azure ML
- Automated tests: Python `unittest`, run on every push by GitHub Actions
- `data/sample_v2.csv`: 3,000-row sample (personal data removed) used for fast CI tests
- `baseline_metrics.json`: registered model metrics and the CI quality gate
