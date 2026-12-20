import unittest
import pandas as pd

from src.models.custom_model import train_custom_model


class TestCustomModel(unittest.TestCase):

    def test_model_training(self):

        data = pd.DataFrame({
            "date": list(pd.date_range(
                start="2026-01-01",
                periods=60
            )) * 2,

            "item_id": ["ITEM_001"] * 60 + ["ITEM_002"] * 60,

            "sales": list(range(10, 70)) +
                     list(range(20, 80))
        })

        model, metrics = train_custom_model(data)

        self.assertIsNotNone(model)
        self.assertIn("MAE", metrics)
        self.assertIn("RMSE", metrics)

        self.assertGreaterEqual(metrics["MAE"], 0)
        self.assertGreaterEqual(metrics["RMSE"], 0)

        print("Custom model training test passed!")


if __name__ == "__main__":
    unittest.main()