from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True, allow_inf_nan=False, extra="ignore")

    current_stock: Any = Field(alias="currentStock")
    average_monthly_sales: Any = Field(alias="averageMonthlySales")
    days_until_expiry: Any = Field(alias="daysUntilExpiry")
    recent_sales: Any = Field(default=None, alias="recentSales")
    medicine_category: Any = Field(default=None, alias="medicineCategory")
    is_seasonal: Any = Field(default=None, alias="isSeasonal")
    unit_price: Any = Field(default=None, alias="unitPrice")
    pending_incoming_stock: Any = Field(default=None, alias="pendingIncomingStock")


class PredictResponse(BaseModel):
    risk: Literal["LOW", "MEDIUM", "HIGH"]
    fallback_used: bool
