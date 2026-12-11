# Model Comparison Report

## Dataset

- Rows: 4000
- Rule agreement with noisy labels: 92.65%
- Held-out test rule agreement: 93.00%
- Train/test split: 80%/20%, stratified, seed 42
- Hyperparameter search: 3-fold stratified CV, macro F1 scoring
- Category counts: Chronic=1458, Acute=963, Seasonal=775, General=804
- Edge cases: zero_sales=229, expired=74, out_of_stock=553, high_stock_short_expiry=185, seasonal_dips=312

## Inputs

Raw API fields: currentStock, averageMonthlySales, recentSales, daysUntilExpiry, unitPrice, pendingIncomingStock, medicineCategory, isSeasonal.

Derived model inputs:

- `currentStock`
- `averageMonthlySales`
- `recentSales`
- `daysUntilExpiry`
- `unitPrice`
- `pendingIncomingStock`
- `isSeasonal`
- `medicineCategory_Chronic`
- `medicineCategory_Acute`
- `medicineCategory_Seasonal`
- `medicineCategory_General`
- `salesRate`: 0.7 * averageMonthlySales + 0.3 * recentSales
- `expectedConsumption`: salesRate * (daysUntilExpiry / 30)
- `stockToExpectedRatio`: currentStock / (expectedConsumption + 1e-6)
- `remainingMonths`: daysUntilExpiry / 30
- `salesTrend`: recentSales / (averageMonthlySales + 1e-6)

## Messy-data cleanup

Inputs are sanitized before inference:

- `recentSales`: missing or blank -> averageMonthlySales
- `medicineCategory`: case-insensitive, whitespace stripped; unknown or blank -> General
- `unitPrice`: missing -> 0.0
- `pendingIncomingStock`: missing -> 0
- `isSeasonal`: missing -> false
- `non_numeric_or_non_finite`: coerced to safe defaults
- `negative_numbers`: clamped to zero
- `daysUntilExpiry<=0`: HIGH, model skipped (expired)
- `currentStock<=0`: LOW, model skipped (out of stock)
- `edge_case_precedence`: expired overrides out-of-stock

## Models tested

Decision Tree, Random Forest, Extra Trees, Gradient Boosting, Hist Gradient Boosting, Logistic Regression

## Comparison

| Model | CV F1 macro | Accuracy | F1 macro | F1 weighted |
|---|---:|---:|---:|---:|
| Decision Tree | 0.8987 | 0.9187 | 0.9079 | 0.9193 |
| Random Forest | 0.9203 | 0.9350 | 0.9266 | 0.9356 |
| Extra Trees | 0.8922 | 0.9225 | 0.9114 | 0.9223 |
| Gradient Boosting | 0.9178 | 0.9350 | 0.9274 | 0.9361 |
| Hist Gradient Boosting | 0.9212 | 0.9463 | 0.9399 | 0.9469 |
| Logistic Regression | 0.8679 | 0.8925 | 0.8756 | 0.8896 |

## Chosen model: Hist Gradient Boosting

- Best parameters: max_iter=100, max_leaf_nodes=15
- Test accuracy: 0.9463
- Test macro F1: 0.9399
- Selection rule: highest test F1 macro, then highest accuracy, then CV F1 macro.

## Confusion matrix (chosen model)

| Actual / Predicted | LOW | MEDIUM | HIGH |
|---|---:|---:|---:|
| LOW | 312 | 21 | 1 |
| MEDIUM | 6 | 172 | 7 |
| HIGH | 0 | 8 | 273 |

## Feature importance (chosen model)

Source: permutation.
The model receives the raw numeric fields, encoded category/seasonality, and derived demand features: currentStock, averageMonthlySales, recentSales, daysUntilExpiry, unitPrice, pendingIncomingStock, isSeasonal, medicineCategory_Chronic, medicineCategory_Acute, medicineCategory_Seasonal, medicineCategory_General, salesRate, expectedConsumption, stockToExpectedRatio, remainingMonths, salesTrend.

| Feature | Importance |
|---|---:|
| currentStock | 0.0025 |
| averageMonthlySales | 0.0011 |
| recentSales | 0.0017 |
| daysUntilExpiry | 0.0187 |
| unitPrice | 0.0005 |
| pendingIncomingStock | 0.2259 |
| isSeasonal | -0.0007 |
| medicineCategory_Chronic | -0.0017 |
| medicineCategory_Acute | 0.0000 |
| medicineCategory_Seasonal | 0.0014 |
| medicineCategory_General | 0.0001 |
| salesRate | 0.0074 |
| expectedConsumption | 0.1492 |
| stockToExpectedRatio | 0.4643 |
| remainingMonths | 0.0000 |
| salesTrend | 0.0017 |

## Interpretation

The data is synthetic and labels include controlled boundary noise. Full-dataset rule agreement is 92.65%, while held-out test rule agreement is 93.00%. The chosen model's test accuracy is 94.62%, which is close to this range; small differences are expected from finite-sample variation and learnable boundary patterns. A near-perfect score would suggest leakage or a memorised rule.

## Artifacts

- `metrics.json`: full metrics and parameters for every model
- `model_comparison.csv`: spreadsheet-friendly comparison
- `hyperparameter_comparison.md`: grids, best parameters, CV and test scores
- `confusion_matrices.md`: confusion matrix for every model
- `confusion_matrix_<model>.png`: confusion matrix chart for every model
- `feature_importance_<model>.png`: importance chart for every model
- `confusion_matrix.png` and `feature_importance.png`: chosen model charts
