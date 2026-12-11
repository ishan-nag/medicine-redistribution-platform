from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.features import normalise_medicine_category


@dataclass(frozen=True)
class SanitizedInput:
    current_stock: float
    average_monthly_sales: float
    recent_sales: float
    days_until_expiry: float
    medicine_category: str
    is_seasonal: bool
    unit_price: float
    pending_incoming_stock: int

    def numeric_values(self) -> list[list[float]]:
        return [
            [
                self.current_stock,
                self.average_monthly_sales,
                self.recent_sales,
                self.days_until_expiry,
                self.unit_price,
                float(self.pending_incoming_stock),
            ]
        ]


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _non_negative(value: Any, default: float = 0.0) -> float:
    number = _optional_float(value)
    if number is None:
        return default
    return max(0.0, number)


def _non_negative_int(value: Any, default: int = 0) -> int:
    number = _optional_float(value)
    if number is None:
        return default
    return int(round(max(0.0, number)))


def _boolean(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False


def sanitize_inputs(
    current_stock: Any,
    average_monthly_sales: Any,
    days_until_expiry: Any,
    recent_sales: Any = None,
    medicine_category: Any = None,
    is_seasonal: Any = None,
    unit_price: Any = None,
    pending_incoming_stock: Any = None,
) -> SanitizedInput:
    stock = _non_negative(current_stock)
    average_sales = _non_negative(average_monthly_sales)
    recent = _optional_float(recent_sales)
    clean_recent = average_sales if recent is None else max(0.0, recent)

    return SanitizedInput(
        current_stock=stock,
        average_monthly_sales=average_sales,
        recent_sales=clean_recent,
        days_until_expiry=_non_negative(days_until_expiry),
        medicine_category=normalise_medicine_category(medicine_category),
        is_seasonal=_boolean(is_seasonal),
        unit_price=_non_negative(unit_price),
        pending_incoming_stock=_non_negative_int(pending_incoming_stock),
    )


def sanitize_predict_request(payload: Any) -> SanitizedInput:
    return sanitize_inputs(
        current_stock=payload.current_stock,
        average_monthly_sales=payload.average_monthly_sales,
        days_until_expiry=payload.days_until_expiry,
        recent_sales=payload.recent_sales,
        medicine_category=payload.medicine_category,
        is_seasonal=payload.is_seasonal,
        unit_price=payload.unit_price,
        pending_incoming_stock=payload.pending_incoming_stock,
    )
