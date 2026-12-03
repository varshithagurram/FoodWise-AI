import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_engineering import create_features


# Create sample sales data
sample_data = pd.DataFrame({
    "item_id": ["ITEM_1"] * 40,
    "date": pd.date_range("2024-01-01", periods=40),
    "sales": range(1, 41)
})

# Generate features
result = create_features(sample_data)

# Validate calculations
assert result.loc[7, "lag_7"] == 1
assert result.loc[28, "lag_28"] == 1
assert result.loc[7, "rolling_mean_7"] == 4
assert result.loc[28, "rolling_mean_28"] == 14.5

print("All feature engineering tests passed!")
print(result.tail())