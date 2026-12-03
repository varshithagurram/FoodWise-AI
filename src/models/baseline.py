
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_baseline(train_history, validation_data):
    predictions = []

    for item_id, validation_group in validation_data.groupby("item_id"):
        history = (
            train_history[train_history["item_id"] == item_id]
            .sort_values("date")["sales"]
            .astype(float)
            .tolist()
        )

        for _, row in validation_group.sort_values("date").iterrows():
            prediction = sum(history[-7:]) / 7
            prediction = max(0, prediction)

            predictions.append({
                "item_id": item_id,
                "date": row["date"],
                "prediction": prediction,
                "actual": row["sales"]
            })

            # Use prediction, not actual validation sales
            history.append(prediction)

    results = pd.DataFrame(predictions)

    mae = mean_absolute_error(
        results["actual"], results["prediction"]
    )

    rmse = mean_squared_error(
        results["actual"], results["prediction"]
    ) ** 0.5

    print("\n--- BASELINE MODEL RESULTS ---")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    return results
