import pandas as pd
import numpy as np


def calculate_inventory_metrics(forecast_results):
    inventory = forecast_results.groupby("item_id").agg(
        expected_demand=("prediction", "sum"),
        average_daily_demand=("prediction", "mean")
    ).reset_index()

    inventory["recommended_stock"] = (
        inventory["expected_demand"] * 1.10
    ).round().astype(int)

    rng = np.random.default_rng(42)

    stock_ratio = rng.uniform(0.7, 1.3, len(inventory))

    inventory["simulated_current_stock"] = (
        inventory["expected_demand"] * stock_ratio
    ).round().astype(int)

    inventory["stock_gap"] = (
        inventory["recommended_stock"]
        - inventory["simulated_current_stock"]
    )

    inventory["inventory_status"] = inventory.apply(
        lambda row:
            "Understock Risk"
            if row["simulated_current_stock"] < row["expected_demand"]
            else (
                "Overstock Risk"
                if row["simulated_current_stock"] > row["recommended_stock"]
                else "Balanced"
            ),
        axis=1
    )

    return inventory