from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_ROOT))

from app.features import model_features

REVERSE_LABEL_MAP = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
MODEL_PATH = AI_SERVICE_ROOT / "models" / "risk_model.pkl"
INPUT_CSV = Path(__file__).resolve().parent / "test_real_world.csv"
OUTPUT_CSV = Path(__file__).resolve().parent / "results.csv"


def sanitize_row(row: pd.Series) -> tuple[float, float, float, float, str | None]:
    """Sanitize a messy pharmacy row and return (stock, avg_sales, recent_sales, days, override_label)."""
    stock = pd.to_numeric(row.get("currentStock"), errors="coerce")
    avg_sales = pd.to_numeric(row.get("averageMonthlySales"), errors="coerce")
    recent_sales = pd.to_numeric(row.get("recentSales"), errors="coerce")
    days = pd.to_numeric(row.get("daysUntilExpiry"), errors="coerce")

    stock = 0.0 if pd.isna(stock) else float(stock)
    avg_sales = 0.0 if pd.isna(avg_sales) else max(0.0, float(avg_sales))
    recent_sales = avg_sales if pd.isna(recent_sales) else max(0.0, float(recent_sales))
    days = 0.0 if pd.isna(days) else float(days)

    if days <= 0:
        return stock, avg_sales, recent_sales, days, "HIGH"
    if stock <= 0:
        return stock, avg_sales, recent_sales, days, "LOW"
    return stock, avg_sales, recent_sales, days, None


def main() -> None:
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(INPUT_CSV)

    predictions: list[str] = []
    sources: list[str] = []

    for _, row in df.iterrows():
        stock, avg_sales, recent_sales, days, override = sanitize_row(row)
        if override is not None:
            predictions.append(override)
            sources.append("sanity_rule")
        else:
            feats = model_features([[stock, avg_sales, recent_sales, days]])
            pred_idx = int(model.predict(feats)[0])
            predictions.append(REVERSE_LABEL_MAP[pred_idx])
            sources.append("ml_model")

    df["predictedRisk"] = predictions
    df["decisionSource"] = sources
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Evaluated {len(df)} rows -> saved to {OUTPUT_CSV}")
    print("\nRisk distribution:")
    print(df["predictedRisk"].value_counts().to_string())
    print("\nDecision source:")
    print(df["decisionSource"].value_counts().to_string())


if __name__ == "__main__":
    main()
