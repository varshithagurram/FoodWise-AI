
import sys
from pathlib import Path
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inventory.inventory_analysis import calculate_inventory_metrics


class TestInventoryAnalysis(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        forecast = pd.DataFrame({
            "item_id": ["A"] * 28 + ["B"] * 28,
            "prediction": [10.0] * 28 + [20.0] * 28
        })

        cls.result = calculate_inventory_metrics(forecast)

    def test_product_count(self):
        self.assertEqual(len(self.result), 2)

    def test_expected_demand(self):
        self.assertEqual(self.result.loc[0, "expected_demand"], 280)
        self.assertEqual(self.result.loc[1, "expected_demand"], 560)

    def test_recommended_stock(self):
        self.assertEqual(self.result.loc[0, "recommended_stock"], 308)
        self.assertEqual(self.result.loc[1, "recommended_stock"], 616)

    def test_no_missing_values(self):
        columns = [
            "expected_demand",
            "recommended_stock",
            "simulated_current_stock",
            "inventory_status"
        ]

        for column in columns:
            with self.subTest(column=column):
                self.assertTrue(self.result[column].notna().all())

    def test_inventory_status_values(self):
        allowed_statuses = [
            "Understock Risk",
            "Overstock Risk",
            "Balanced"
        ]

        self.assertTrue(
            self.result["inventory_status"].isin(allowed_statuses).all()
        )


if __name__ == "__main__":
    unittest.main()
