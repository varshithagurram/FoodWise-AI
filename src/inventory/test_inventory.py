import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
import pandas as pd
from src.inventory.inventory_analysis import calculate_inventory_metrics


def test_inventory_analysis():
    forecast = pd.DataFrame({
        "item_id": ["A"] * 28 + ["B"] * 28,
        "prediction": [10.0] * 28 + [20.0] * 28
    })

    result = calculate_inventory_metrics(forecast)

    assert len(result) == 2
    assert result.loc[0, "expected_demand"] == 280
    assert result.loc[1, "expected_demand"] == 560
    assert result.loc[0, "recommended_stock"] == 308
    assert result.loc[1, "recommended_stock"] == 616
    assert result["expected_demand"].notna().all()
    assert result["recommended_stock"].notna().all()
    assert result["simulated_current_stock"].notna().all()
    assert result["inventory_status"].isin(
        ["Understock Risk", "Overstock Risk", "Balanced"]
    ).all()

    print("All inventory tests passed!")


if __name__ == "__main__":
    test_inventory_analysis()