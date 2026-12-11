# Dataset Notes

## Synthetic Inventory Risk Dataset

**This dataset is entirely synthetic.** It was generated programmatically for model development and evaluation because no suitable public dataset exists with the exact fields required: inventory, sales, expiry, medicine category, price, incoming stock, and an expiry-risk label.

**This is not real pharmacy data.** It must not be described as real, anonymized, or sourced from any pharmacy, hospital, or public repository (including Kaggle).

---

## Generation Parameters

- **Seed**: 42 (fixed for reproducibility)
- **Default row count**: 4,000
- **CSV columns**:
  1. `currentStock`
  2. `averageMonthlySales`
  3. `recentSales`
  4. `daysUntilExpiry`
  5. `medicineCategory`
  6. `isSeasonal`
  7. `unitPrice`
  8. `pendingIncomingStock`
  9. `risk`

`medicineCategory` is one of `Chronic`, `Acute`, `Seasonal`, `General`. `isSeasonal` is a boolean. `salesTrend` is derived during model inference, not stored in the CSV.

---

## Labelling Rule (Domain Heuristic)

```text
effectiveStock = currentStock + pendingIncomingStock
salesRate = 0.7 * averageMonthlySales + 0.3 * recentSales
expectedConsumption = salesRate * (daysUntilExpiry / 30)

risk = HIGH    if daysUntilExpiry <= 0
risk = LOW     if currentStock <= 0
risk = HIGH    if effectiveStock > 2 * expectedConsumption
risk = MEDIUM  if expectedConsumption < effectiveStock <= 2 * expectedConsumption
risk = LOW     otherwise
```

Expired batches take precedence over the out-of-stock rule. The fallback in `app/model.py` follows the same precedence.

---

## Noise Method

Bounded label noise is applied near decision boundaries to avoid perfect separability and simulate real-world ambiguity:

- **Near HIGH/MEDIUM boundary** (`|effectiveStock - 2*expected| / expected < 0.25`): 35% chance to flip between HIGH and MEDIUM
- **Near LOW/MEDIUM boundary** (`|effectiveStock - expected| / expected < 0.25`): 30% chance to flip between LOW and MEDIUM

This yields approximately **92.65% agreement** between the deterministic rule and the final labels on the full dataset. The held-out test split has about **93.0%** rule agreement.

---

## Final Class Balance

- **LOW**: 1,670 rows (41.8%)
- **MEDIUM**: 927 rows (23.2%)
- **HIGH**: 1,403 rows (35.1%)

The mild LOW/HIGH skew reflects realistic stock policy: many batches are either overstocked or comfortably below consumption, while mid-range batches are less common.

---

## Realism Measures

- `daysUntilExpiry`: 1–365, skewed toward shorter horizons (60% sampled from 1–90); 1.5% expired rows at 0
- `averageMonthlySales`: category-specific Poisson rates (Chronic 9, Acute 5, Seasonal 7, General 4), clipped to [0, 50]
- `recentSales`: correlated with `averageMonthlySales`, with higher volatility for Acute and Seasonal categories, clipped to [0, 60]
- `medicineCategory`: Chronic 36%, Acute 24%, Seasonal 20%, General 20%
- `isSeasonal`: mostly true for Seasonal medicine, rare for other categories
- `unitPrice`: category-specific log-normal distribution, rounded to 2 decimals, clipped to [0.5, 500]
- `pendingIncomingStock`: 40% of rows have incoming stock, drawn from category-specific Poisson rates, clipped to [0, 300]
- `currentStock`: log-normal multiplier around expected consumption, clipped to [0, 500]
- Zero-sales batches, expired batches, out-of-stock batches, high-stock/short-expiry batches, and seasonal sales dips are explicitly represented

---

## Edge Cases

- **Zero-sales rows**: 229
- **Expired rows**: 74
- **Out-of-stock rows**: 553
- **High-stock + short-expiry rows**: 185
- **Seasonal-dip rows**: 312

---

## Cleanup and Validation Rules

The API sanitizes messy inputs before model inference:

- Missing or blank `recentSales` is filled with `averageMonthlySales`
- `medicineCategory` is case-insensitive and whitespace-stripped; unknown or blank values become `General`
- Missing `unitPrice`, `pendingIncomingStock`, or `isSeasonal` becomes `0.0`, `0`, or `false`
- Non-numeric or non-finite values use safe defaults; negative numbers are clamped to zero
- `daysUntilExpiry <= 0` returns `HIGH` immediately without model inference
- `currentStock <= 0` returns `LOW` immediately without model inference

---

## Validation Asserts

The generator enforces:

- No null values
- No negative values in numeric columns
- Risk labels ∈ {LOW, MEDIUM, HIGH}
- Medicine categories ∈ {Chronic, Acute, Seasonal, General}
- Exact column order as specified

---

## Intended Use

This dataset is for **prototyping, baseline modelling, and educational demonstration** only. It encodes a simplified domain heuristic with controlled noise. It does not capture real pharmacy dynamics such as supplier delays, batch recalls, prescription demand, or regulatory constraints. Any model trained on this should be validated on real inventory data before deployment.
