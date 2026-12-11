from __future__ import annotations

from typing import Any

import numpy as np

MEDICINE_CATEGORIES = ("Chronic", "Acute", "Seasonal", "General")
NUMERIC_RAW_FEATURE_ORDER = (
    "currentStock",
    "averageMonthlySales",
    "recentSales",
    "daysUntilExpiry",
    "unitPrice",
    "pendingIncomingStock",
)
RAW_FEATURE_ORDER = NUMERIC_RAW_FEATURE_ORDER + ("medicineCategory", "isSeasonal")
MODEL_FEATURE_ORDER = NUMERIC_RAW_FEATURE_ORDER + (
    "isSeasonal",
    "medicineCategory_Chronic",
    "medicineCategory_Acute",
    "medicineCategory_Seasonal",
    "medicineCategory_General",
    "salesRate",
    "expectedConsumption",
    "stockToExpectedRatio",
    "remainingMonths",
    "salesTrend",
)

_CATEGORY_ALIASES = {category.lower(): category for category in MEDICINE_CATEGORIES}


def normalise_medicine_category(value: Any) -> str:
    if value is None:
        return "General"
    text = str(value).strip().lower()
    return _CATEGORY_ALIASES.get(text, "General")


def _broadcast(value: Any, size: int) -> list[Any]:
    if value is None:
        return [None] * size
    if isinstance(value, str) or not hasattr(value, "__len__"):
        return [value] * size
    values = list(value)
    if len(values) != size:
        raise ValueError(f"Expected {size} values, got {len(values)}")
    return values


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def model_features(
    values: Any,
    medicine_categories: Any = None,
    is_seasonal: Any = None,
) -> np.ndarray:
    data = np.asarray(values, dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.ndim != 2:
        raise ValueError("Feature values must be a 1D or 2D array-like")

    if data.shape[1] == 4:
        padding = np.zeros((data.shape[0], 2), dtype=float)
        data = np.column_stack([data, padding])
    if data.shape[1] != len(NUMERIC_RAW_FEATURE_ORDER):
        raise ValueError(f"Expected {len(NUMERIC_RAW_FEATURE_ORDER)} numeric raw features")

    size = data.shape[0]
    categories = [
        normalise_medicine_category(value)
        for value in _broadcast(medicine_categories, size)
    ]
    seasonal = np.asarray(
        [_coerce_bool(value) for value in _broadcast(is_seasonal, size)],
        dtype=float,
    )

    category_index = {
        category: index for index, category in enumerate(MEDICINE_CATEGORIES)
    }
    one_hot = np.zeros((size, len(MEDICINE_CATEGORIES)), dtype=float)
    for row, category in enumerate(categories):
        one_hot[row, category_index[category]] = 1.0

    stock = data[:, 0]
    average_sales = data[:, 1]
    recent_sales = data[:, 2]
    days = data[:, 3]

    sales_rate = 0.7 * average_sales + 0.3 * recent_sales
    expected_consumption = sales_rate * (days / 30.0)
    stock_ratio = stock / (expected_consumption + 1e-6)
    remaining_months = days / 30.0
    sales_trend = recent_sales / (average_sales + 1e-6)

    return np.column_stack(
        [
            data,
            seasonal,
            one_hot,
            sales_rate,
            expected_consumption,
            stock_ratio,
            remaining_months,
            sales_trend,
        ]
    )
