import unittest
import pandas as pd

from src.etl.custom_preprocess import (
    preprocess_custom_data,
    create_custom_features
)


class TestCustomFeatures(unittest.TestCase):

    def test_feature_creation(self):

        data = pd.DataFrame({
            "date": pd.date_range(
                start="2026-01-01",
                periods=35
            ),
            "item_id": ["ITEM_001"] * 35,
            "sales": range(1, 36)
        })

        cleaned_data = preprocess_custom_data(data)
        result = create_custom_features(cleaned_data)

        self.assertIn("lag_7", result.columns)
        self.assertIn("lag_28", result.columns)
        self.assertIn("rolling_mean_7", result.columns)
        self.assertIn("rolling_mean_28", result.columns)

        self.assertEqual(result.loc[7, "lag_7"], 1)
        self.assertEqual(result.loc[7, "rolling_mean_7"], 4)

        print("Custom feature engineering test passed!")


if __name__ == "__main__":
    unittest.main()