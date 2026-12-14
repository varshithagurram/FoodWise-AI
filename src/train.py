
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_engineering import create_features
from src.config import PROCESSED_DATA_DIR, FORECAST_HORIZON
from src.models.baseline import evaluate_baseline
from src.models.random_forest import (
    train_random_forest,
    forecast_28_days,
    evaluate_model
)
from src.inventory.inventory_analysis import calculate_inventory_metrics
FEATURE_COLUMNS = [
    "day_of_week",
    "is_weekend",
    "month",
    "day_of_month",
    "lag_7",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
]


def prepare_data():
    # Load processed data
    data = pd.read_parquet(
        PROCESSED_DATA_DIR / "ca_3_daily_sales.parquet"
    )

    # Select top 100 products
    top_products = (
        data.groupby("item_id")["sales"]
        .sum()
        .nlargest(100)
        .index
    )

    data = data[data["item_id"].isin(top_products)].copy()

    # Generate historical features
    data = create_features(data)

    # Remove rows without sufficient history
    data = data.dropna(subset=FEATURE_COLUMNS)

    # Define forecast boundary
    validation_start = (
        data["date"].max()
        - pd.Timedelta(days=FORECAST_HORIZON - 1)
    )

    # Split chronologically
    train_data = data[data["date"] < validation_start].copy()

    validation_data = data[
        data["date"] >= validation_start
    ].copy()

    X_train = train_data[FEATURE_COLUMNS]
    y_train = train_data["sales"]

    # Keep validation dates and actual sales for evaluation only
    y_validation = validation_data[
        ["item_id", "date", "sales"]
    ].copy()

    print("Training features:", X_train.shape)
    print("Training target:", y_train.shape)
    print("Validation actuals:", y_validation.shape)

    print("\nTraining period:")
    print(train_data["date"].min(), "to", train_data["date"].max())

    print("\nValidation period:")
    print(
        y_validation["date"].min(),
        "to",
        y_validation["date"].max()
    )
    baseline_results = evaluate_baseline(
        train_data,
        y_validation
    )
    print("\nTraining Random Forest model...")

    model = train_random_forest(X_train, y_train)

    rf_results = forecast_28_days(
        model,
        train_data,
        y_validation
    )

    evaluate_model(rf_results)
    model_metrics = pd.DataFrame([
    {
        "Model": "Baseline",
        "MAE": (baseline_results["actual"] - baseline_results["prediction"]).abs().mean(),
        "RMSE": ((baseline_results["actual"] - baseline_results["prediction"]) ** 2).mean() ** 0.5
    },
    {
        "Model": "Random Forest",
        "MAE": (rf_results["actual"] - rf_results["prediction"]).abs().mean(),
        "RMSE": ((rf_results["actual"] - rf_results["prediction"]) ** 2).mean() ** 0.5
    }
])

    model_metrics.to_csv(
    PROCESSED_DATA_DIR / "model_metrics.csv",
    index=False
)
    rf_results.to_csv(
    PROCESSED_DATA_DIR / "sales_forecast.csv",
    index=False
)

    print("\nSales forecast saved successfully!")
    print("\nGenerating Inventory Insights...")

    inventory_results = calculate_inventory_metrics(rf_results)

    print("\n--- INVENTORY ANALYSIS ---")
    print(inventory_results.head(10))
    inventory_results.to_csv(
    PROCESSED_DATA_DIR / "inventory_analysis.csv",
    index=False
)
    print("\n--- INVENTORY STATUS SUMMARY ---")

    print(
    inventory_results["inventory_status"]
    .value_counts()
)
    print("\nInventory analysis saved successfully!")
    return X_train, y_train, y_validation


if __name__ == "__main__":
    prepare_data()
