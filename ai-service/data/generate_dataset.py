import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MEDICINE_CATEGORIES = ("Chronic", "Acute", "Seasonal", "General")
CATEGORY_PROBABILITIES = np.array([0.36, 0.24, 0.20, 0.20])
SALES_LAMBDA = np.array([9.0, 5.0, 7.0, 4.0])
PRICE_MU = np.array([2.7, 3.2, 2.9, 3.5])
PRICE_SIGMA = np.array([0.45, 0.60, 0.50, 0.70])
PENDING_LAMBDA = np.array([12.0, 8.0, 10.0, 6.0])


def generate_dataset(n_rows: int = 4000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    category_codes = rng.choice(
        len(MEDICINE_CATEGORIES),
        size=n_rows,
        p=CATEGORY_PROBABILITIES,
    )
    medicine_category = np.asarray(MEDICINE_CATEGORIES, dtype=object)[category_codes]

    seasonal_category = category_codes == MEDICINE_CATEGORIES.index("Seasonal")
    seasonal_probability = np.where(seasonal_category, 0.85, 0.05)
    is_seasonal = rng.random(n_rows) < seasonal_probability

    days_until_expiry = rng.integers(1, 366, size=n_rows)
    skew_mask = rng.random(n_rows) < 0.6
    days_until_expiry[skew_mask] = rng.integers(1, 91, size=skew_mask.sum())

    expired_mask = rng.random(n_rows) < 0.015
    days_until_expiry[expired_mask] = 0

    near_expiry_mask = (rng.random(n_rows) < 0.04) & (~expired_mask)
    days_until_expiry[near_expiry_mask] = rng.integers(
        1, 15, size=near_expiry_mask.sum()
    )

    average_monthly_sales = rng.poisson(SALES_LAMBDA[category_codes])
    average_monthly_sales = np.clip(average_monthly_sales, 0, 50)

    zero_sales_mask = rng.random(n_rows) < 0.05
    average_monthly_sales[zero_sales_mask] = 0

    volatility = np.where(category_codes == 1, 0.45, np.where(category_codes == 2, 0.35, 0.22))
    recent_sales = np.round(
        average_monthly_sales * rng.normal(1.0, volatility)
    ).astype(int)
    recent_sales = np.clip(recent_sales, 0, 60)

    seasonal_dip_mask = is_seasonal & (rng.random(n_rows) < 0.55)
    recent_sales[seasonal_dip_mask] = np.round(
        recent_sales[seasonal_dip_mask]
        * rng.uniform(0.20, 0.60, size=seasonal_dip_mask.sum())
    ).astype(int)
    recent_sales[zero_sales_mask] = 0

    high_stock_short_expiry_mask = (rng.random(n_rows) < 0.05) & (~expired_mask)
    days_until_expiry[high_stock_short_expiry_mask] = rng.integers(
        1, 15, size=high_stock_short_expiry_mask.sum()
    )
    average_monthly_sales[high_stock_short_expiry_mask] = rng.integers(
        0, 8, size=high_stock_short_expiry_mask.sum()
    )
    recent_sales[high_stock_short_expiry_mask] = rng.integers(
        0, 5, size=high_stock_short_expiry_mask.sum()
    )

    unit_price = rng.lognormal(
        mean=PRICE_MU[category_codes],
        sigma=PRICE_SIGMA[category_codes],
    )
    unit_price = np.round(np.clip(unit_price, 0.5, 500.0), 2)

    pending_mask = rng.random(n_rows) < 0.40
    pending_incoming_stock = np.zeros(n_rows, dtype=int)
    pending_incoming_stock[pending_mask] = rng.poisson(
        PENDING_LAMBDA[category_codes][pending_mask]
    )
    pending_incoming_stock = np.clip(pending_incoming_stock, 0, 300)

    sales_rate = 0.7 * average_monthly_sales + 0.3 * recent_sales
    expected_consumption = sales_rate * (days_until_expiry / 30.0)

    stock_multiplier = rng.lognormal(mean=-0.05, sigma=0.7, size=n_rows)
    current_stock = np.round(expected_consumption * stock_multiplier).astype(int)
    current_stock = np.clip(current_stock, 0, 500)
    current_stock[high_stock_short_expiry_mask] = rng.integers(
        100, 501, size=high_stock_short_expiry_mask.sum()
    )

    out_of_stock_mask = (rng.random(n_rows) < 0.03) & (days_until_expiry > 0)
    current_stock[out_of_stock_mask] = 0

    effective_stock = current_stock + pending_incoming_stock
    risk = np.full(n_rows, "LOW", dtype=object)
    high_mask = effective_stock > 2 * expected_consumption
    medium_mask = (effective_stock > expected_consumption) & (~high_mask)
    risk[high_mask] = "HIGH"
    risk[medium_mask] = "MEDIUM"

    boundary_high = np.abs(effective_stock - 2 * expected_consumption) / (
        expected_consumption + 1e-6
    )
    boundary_low = np.abs(effective_stock - expected_consumption) / (
        expected_consumption + 1e-6
    )

    near_high = (boundary_high < 0.25) & (risk != "LOW")
    near_low = (boundary_low < 0.25) & (risk != "HIGH")

    flip_high = near_high & (rng.random(n_rows) < 0.35)
    flip_low = near_low & (rng.random(n_rows) < 0.30)

    risk[flip_high & (risk == "HIGH")] = "MEDIUM"
    risk[flip_high & (risk == "MEDIUM")] = "HIGH"
    risk[flip_low & (risk == "LOW")] = "MEDIUM"
    risk[flip_low & (risk == "MEDIUM")] = "LOW"

    risk[out_of_stock_mask] = "LOW"
    risk[days_until_expiry <= 0] = "HIGH"

    df = pd.DataFrame(
        {
            "currentStock": current_stock,
            "averageMonthlySales": average_monthly_sales,
            "recentSales": recent_sales,
            "daysUntilExpiry": days_until_expiry,
            "medicineCategory": medicine_category,
            "isSeasonal": is_seasonal,
            "unitPrice": unit_price,
            "pendingIncomingStock": pending_incoming_stock,
            "risk": risk,
        }
    )

    assert df.notnull().all().all(), "Null values found"
    assert (
        df.select_dtypes(include=[np.number]) >= 0
    ).all().all(), "Negative values found"
    assert set(df["risk"].unique()).issubset({"LOW", "MEDIUM", "HIGH"}), "Invalid risk labels"
    assert set(df["medicineCategory"].unique()).issubset(
        set(MEDICINE_CATEGORIES)
    ), "Invalid medicine category"
    assert list(df.columns) == [
        "currentStock",
        "averageMonthlySales",
        "recentSales",
        "daysUntilExpiry",
        "medicineCategory",
        "isSeasonal",
        "unitPrice",
        "pendingIncomingStock",
        "risk",
    ], "Column order mismatch"

    return df


def vector_rule_risk(df: pd.DataFrame) -> np.ndarray:
    effective_stock = df["currentStock"] + df["pendingIncomingStock"]
    sales_rate = 0.7 * df["averageMonthlySales"] + 0.3 * df["recentSales"]
    expected = sales_rate * (df["daysUntilExpiry"] / 30.0)

    rule_risk = np.full(len(df), "LOW", dtype=object)
    rule_risk[effective_stock > 2 * expected] = "HIGH"
    rule_risk[(effective_stock > expected) & (effective_stock <= 2 * expected)] = "MEDIUM"
    rule_risk[df["currentStock"] <= 0] = "LOW"
    rule_risk[df["daysUntilExpiry"] <= 0] = "HIGH"
    return rule_risk


def print_report(df: pd.DataFrame):
    print(f"Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    print("\nClass counts and percentages:")
    counts = df["risk"].value_counts()
    for cls in ["LOW", "MEDIUM", "HIGH"]:
        cnt = counts.get(cls, 0)
        pct = 100 * cnt / len(df)
        print(f"  {cls}: {cnt} ({pct:.1f}%)")

    print("\nMedicine category counts:")
    for category, count in df["medicineCategory"].value_counts().items():
        print(f"  {category}: {count} ({100 * count / len(df):.1f}%)")

    print("\nMin/max for numeric columns:")
    for col in [
        "currentStock",
        "averageMonthlySales",
        "recentSales",
        "daysUntilExpiry",
        "unitPrice",
        "pendingIncomingStock",
    ]:
        print(f"  {col}: min={df[col].min()}, max={df[col].max()}")

    zero_sales = (df["averageMonthlySales"] == 0) & (df["recentSales"] == 0)
    expired = df["daysUntilExpiry"] <= 0
    out_of_stock = df["currentStock"] <= 0
    high_stock_short = (df["currentStock"] >= 100) & (df["daysUntilExpiry"] <= 14)
    seasonal_dips = (
        (df["medicineCategory"] == "Seasonal")
        & df["isSeasonal"]
        & (df["recentSales"] < 0.6 * df["averageMonthlySales"])
    )
    print("\nEdge cases:")
    print(f"  zero-sales rows: {int(zero_sales.sum())}")
    print(f"  expired rows: {int(expired.sum())}")
    print(f"  out-of-stock rows: {int(out_of_stock.sum())}")
    print(f"  high-stock + short-expiry rows: {int(high_stock_short.sum())}")
    print(f"  seasonal-dip rows: {int(seasonal_dips.sum())}")

    rule_risk = vector_rule_risk(df)
    flipped = (rule_risk != df["risk"]).sum()
    print(f"\nRows with label flipped by noise: {flipped} ({100 * flipped / len(df):.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic inventory risk dataset")
    parser.add_argument("--rows", type=int, default=4000, help="Number of rows to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="synthetic_inventory_risk.csv", help="Output CSV path")
    args = parser.parse_args()

    df = generate_dataset(args.rows, args.seed)
    output_path = Path(__file__).resolve().parent / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")
    print_report(df)


if __name__ == "__main__":
    main()
