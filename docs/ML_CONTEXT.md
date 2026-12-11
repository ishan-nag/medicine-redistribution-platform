# ML Service - Context

Last updated: 2026-12-11

This file is the current handoff context for Abhinandan and Claude Code. Update it after every milestone. Keep historical session notes in `docs/PROJECT_LOG.md`.

## Purpose
Predicts expiry/wastage risk (LOW / MEDIUM / HIGH) for a medicine batch with messy real-world pharmacy inputs.

Owner: Ishan (`ai-service/`).

## Stack
Python, FastAPI, scikit-learn, pandas.

No paid services or external ML APIs are required. The trained model runs locally; a deterministic rule fallback keeps `/predict` working if the model file or inference code fails.

## API contract (implemented - confirm field names with Abhinandan/backend)

POST /predict

Request:
```json
{
  "currentStock": 120,
  "averageMonthlySales": 20,
  "daysUntilExpiry": 60,
  "recentSales": 18,
  "medicineCategory": "Seasonal",
  "isSeasonal": true,
  "unitPrice": 12.5,
  "pendingIncomingStock": 10
}
```

Required core fields: `currentStock`, `averageMonthlySales`, `daysUntilExpiry`. The other fields are optional and are sanitized before inference. Snake-case field names are also accepted.

Response:
```json
{
  "risk": "HIGH",
  "fallback_used": false
}
```

`risk` is one of `LOW`, `MEDIUM`, `HIGH`. `fallback_used` is `false` when the trained model made the prediction and `true` when a rule, safety override, or fallback path was used.

GET /health
```json
{"status": "ok", "model_loaded": true}
```

## Messy-input cleanup

Implemented in `app/cleanup.py` and applied before model inference:

- Missing or blank `recentSales` -> `averageMonthlySales`
- `medicineCategory` -> case-insensitive, whitespace stripped; unknown or blank -> `General`
- Missing `unitPrice` -> `0.0`
- Missing `pendingIncomingStock` -> `0`
- Missing `isSeasonal` -> `false`
- Non-numeric or non-finite values -> safe defaults
- Negative values -> clamped to zero
- `daysUntilExpiry <= 0` -> `HIGH`, model skipped (expired)
- `currentStock <= 0` -> `LOW`, model skipped (out of stock)
- Expired takes precedence over out-of-stock

## Labelling / fallback rule
Expected consumption = sales rate x remaining months:

```text
effectiveStock = currentStock + pendingIncomingStock
salesRate = 0.7 * averageMonthlySales + 0.3 * recentSales
expectedConsumption = salesRate * (daysUntilExpiry / 30)
```

Labels:

- `HIGH` if `daysUntilExpiry <= 0`
- `LOW` if `currentStock <= 0`
- `HIGH` if `effectiveStock > 2 * expectedConsumption`
- `MEDIUM` if `expectedConsumption < effectiveStock <= 2 * expectedConsumption`
- `LOW` otherwise

The same rule is implemented as the fallback in `app/model.py`. The synthetic dataset was generated from this rule with bounded boundary noise: full-dataset rule agreement is 92.65%, and held-out test rule agreement is 93.00%.

## Dataset
The 4,000-row synthetic dataset is at `ai-service/data/synthetic_inventory_risk.csv`.

Raw fields:

```text
[currentStock, averageMonthlySales, recentSales, daysUntilExpiry, medicineCategory, isSeasonal, unitPrice, pendingIncomingStock]
```

Class balance: LOW 1,670 (41.8%), MEDIUM 927 (23.2%), HIGH 1,403 (35.1%). Category counts: Chronic 1,458, Acute 963, Seasonal 775, General 804. Edge cases include 229 zero-sales rows, 74 expired rows, 553 out-of-stock rows, 185 high-stock/short-expiry rows, and 312 seasonal dips.

More detail: `ai-service/data/DATASET_NOTES.md`.

## Model
Chosen: **Hist Gradient Boosting**, saved at `ai-service/models/risk_model.pkl`. Metadata is at `ai-service/models/model_metadata.json`.

Training script: `ai-service/train_model.py` uses an 80/20 stratified split with seed 42 and 3-fold stratified grid search scored by macro F1.

| Model | CV F1 macro | Accuracy | F1 macro | F1 weighted |
|---|---:|---:|---:|---:|
| Decision Tree | 0.8987 | 0.9187 | 0.9079 | 0.9193 |
| Random Forest | 0.9203 | 0.9350 | 0.9266 | 0.9356 |
| Extra Trees | 0.8922 | 0.9225 | 0.9114 | 0.9223 |
| Gradient Boosting | 0.9178 | 0.9350 | 0.9274 | 0.9361 |
| Hist Gradient Boosting | 0.9212 | 0.9463 | 0.9399 | 0.9469 |
| Logistic Regression | 0.8679 | 0.8925 | 0.8756 | 0.8896 |

Best parameters: `max_iter=100`, `max_leaf_nodes=15`. Reason: highest held-out F1 macro, then accuracy, then CV F1. The held-out test accuracy is 94.63% against 93.00% test rule agreement; this is close enough to be expected for noisy synthetic labels and is not treated as evidence of leakage.

Numeric raw feature order:

```text
[currentStock, averageMonthlySales, recentSales, daysUntilExpiry, unitPrice, pendingIncomingStock]
```

Model feature order, built by `app/features.py`:

```text
[currentStock, averageMonthlySales, recentSales, daysUntilExpiry, unitPrice, pendingIncomingStock, isSeasonal, medicineCategory_Chronic, medicineCategory_Acute, medicineCategory_Seasonal, medicineCategory_General, salesRate, expectedConsumption, stockToExpectedRatio, remainingMonths, salesTrend]
```

Derived features:

```text
salesRate = 0.7 * averageMonthlySales + 0.3 * recentSales
expectedConsumption = salesRate * (daysUntilExpiry / 30)
stockToExpectedRatio = currentStock / (expectedConsumption + 1e-6)
remainingMonths = daysUntilExpiry / 30
salesTrend = recentSales / (averageMonthlySales + 1e-6)
```

`medicineCategory` is one-hot encoded. `isSeasonal` is a boolean numeric feature. Numeric labels are encoded as `0=LOW`, `1=MEDIUM`, `2=HIGH`; the loader accepts Python and NumPy numerics plus string labels.

Top permutation-importance features for the chosen model: `stockToExpectedRatio` (0.4643), `pendingIncomingStock` (0.2259), and `expectedConsumption` (0.1492).

Report artifacts live in `ai-service/reports/`: `REPORTS_INDEX.md`, `model_comparison.md`, `metrics.json`, `model_comparison.csv`, `hyperparameter_comparison.md`, `confusion_matrices.md`, per-model confusion matrices, and per-model feature importance charts. `.gitignore` permits `ai-service/models/*.pkl` so deployment includes the model.

## Folder structure
Implemented under `ai-service/`:

```text
ai-service/
  app/main.py
  app/model.py
  app/cleanup.py
  app/features.py
  app/schemas.py
  data/generate_dataset.py
  data/DATASET_NOTES.md
  data/synthetic_inventory_risk.csv
  models/risk_model.pkl
  models/model_metadata.json
  notebooks/
  reports/REPORTS_INDEX.md
  reports/model_comparison.md
  reports/model_comparison.csv
  reports/metrics.json
  reports/hyperparameter_comparison.md
  reports/confusion_matrices.md
  reports/confusion_matrix_<model>.png
  reports/feature_importance_<model>.png
  reports/confusion_matrix.png
  reports/feature_importance.png
  tests/test_service.py
  train_model.py
  requirements.txt
  requirements-dev.txt
  Procfile
```

## How to run
From `ai-service/`:

```bash
python -m pip install -r requirements-dev.txt
python data/generate_dataset.py
python train_model.py
python -m pytest -q
python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
```

For local integration, Spring Boot calls `http://localhost:8001/predict`. For deployment, use `Procfile` with `requirements.txt` on any free Python host that can run uvicorn; do not depend on a paid service.

## Status
Done:

- Repo structure and owners defined
- API contract implemented with camelCase and snake-case input support
- Expanded API with `medicineCategory`, `isSeasonal`, `unitPrice`, and `pendingIncomingStock`
- Messy-input cleanup and safety overrides implemented in `app/cleanup.py`
- Labelling and fallback rule implemented with pending incoming stock and expiry/out-of-stock precedence
- `/health` and `/predict` endpoints implemented
- Synthetic 4000-row dataset regenerated with new parameters, realistic distributions, and edge cases
- Six-model comparison with hyperparameter grids completed
- Hist Gradient Boosting saved at `models/risk_model.pkl` with metadata
- Full metrics, per-model confusion matrices, per-model feature importance charts, and comparison reports generated
- 20 pytest tests passing
- Live TestClient smoke test passed with `model_loaded: true`, model-backed prediction, expired override, and out-of-stock override
- Context and progress log created under `docs/`
- GitHub remote verified

In progress:

- Spring Boot integration testing with Abhinandan

Pending:

- Final deployment smoke test after backend integration
- Viva explanation using `ai-service/reports/` artifacts
