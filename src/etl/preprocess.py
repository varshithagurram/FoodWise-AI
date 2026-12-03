import pandas as pd

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    STORE_ID
)

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    sales = pd.read_csv(RAW_DATA_DIR / "sales_train_validation.csv")
    calendar = pd.read_csv(RAW_DATA_DIR / "calendar.csv")
    prices = pd.read_csv(RAW_DATA_DIR / "sell_prices.csv")

    return sales, calendar, prices


def preprocess_data(sales, calendar, prices):
    store_data = sales[sales["store_id"] == STORE_ID].copy()

    daily_sales = store_data.melt(
        id_vars=[
            "id", "item_id", "dept_id",
            "cat_id", "store_id", "state_id"
        ],
        var_name="d",
        value_name="sales"
    )

    daily_sales = daily_sales.merge(
        calendar[["d", "date", "wm_yr_wk", "weekday", "month", "year"]],
        on="d",
        how="left"
    )

    store_prices = prices[prices["store_id"] == STORE_ID].copy()

    daily_sales = daily_sales.merge(
        store_prices,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left"
    )

    daily_sales["revenue"] = (
        daily_sales["sales"] * daily_sales["sell_price"]
    )

    daily_sales["date"] = pd.to_datetime(daily_sales["date"])

    return daily_sales
def validate_data(data):
    """Perform basic data-quality checks."""

    print("\n--- DATA QUALITY CHECKS ---")

    print("Missing values:")
    print(data.isnull().sum())

    print("\nDuplicate rows:", data.duplicated().sum())

    print("\nNegative sales:", (data["sales"] < 0).sum())

    print("\nUnique products:", data["item_id"].nunique())

    print("\nDate range:")
    print(data["date"].min(), "to", data["date"].max())

def save_data(data):
    output_path = PROCESSED_DATA_DIR / f"{STORE_ID.lower()}_daily_sales.parquet"
    data.to_parquet(output_path, index=False)

    print(f"Processed data saved to: {output_path}")
    print(f"Final dataset shape: {data.shape}")


def main():
    sales, calendar, prices = load_data()
    daily_sales = preprocess_data(sales, calendar, prices)
    save_data(daily_sales)
    validate_data(daily_sales)

if __name__ == "__main__":
    main()