import unittest
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from src.models.custom_forecast import generate_custom_forecast
from src.etl.custom_preprocess import create_custom_features


class TestCustomForecast(unittest.TestCase):

    def test_forecast_generation(self):

        data = pd.DataFrame({
            "date": list(pd.date_range(
                start="2026-01-01",
                periods=60
            )) * 2,

            "item_id": ["ITEM_001"] * 60 + ["ITEM_002"] * 60,

            "sales": list(range(10, 70)) +
                     list(range(20, 80))
        })

        featured_data = create_custom_features(data)

        feature_columns = [
            "day_of_week",
            "day_of_month",
            "month",
            "lag_7",
            "lag_28",
            "rolling_mean_7",
            "rolling_mean_28"
        ]

        training_data = featured_data.dropna(
            subset=feature_columns
        )

        model = RandomForestRegressor(
            n_estimators=10,
            random_state=42
        )

        model.fit(
            training_data[feature_columns],
            training_data["sales"]
        )

        result = generate_custom_forecast(
            model,
            data,
            forecast_days=28
        )

        self.assertEqual(len(result), 56)
        self.assertIn("predicted_sales", result.columns)
        self.assertEqual(result["item_id"].nunique(), 2)

        print("Custom forecast generation test passed!")


if __name__ == "__main__":
    unittest.main()