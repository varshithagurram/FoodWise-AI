
import sys
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_engineering import create_features


class TestFeatureEngineering(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        sample_data = pd.DataFrame({
            "item_id": ["ITEM_1"] * 40,
            "date": pd.date_range("2024-01-01", periods=40),
            "sales": range(1, 41)
        })

        cls.result = create_features(sample_data)

    def test_lag_7(self):
        self.assertEqual(self.result.loc[7, "lag_7"], 1)

    def test_lag_28(self):
        self.assertEqual(self.result.loc[28, "lag_28"], 1)

    def test_rolling_mean_7(self):
        self.assertEqual(self.result.loc[7, "rolling_mean_7"], 4)

    def test_rolling_mean_28(self):
        self.assertEqual(self.result.loc[28, "rolling_mean_28"], 14.5)


if __name__ == "__main__":
    unittest.main()
