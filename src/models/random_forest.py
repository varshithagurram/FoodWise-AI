
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def train_random_forest(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    print("\n--- FEATURE IMPORTANCE ---")

    importance = pd.DataFrame({
         "Feature": FEATURE_COLUMNS,
         "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print(importance)
    output_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "feature_importance.csv"

    importance.to_csv(output_path, index=False)

    print(f"Feature importance saved to: {output_path}")
    output_dir = Path(__file__).resolve().parents[2] / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    importance.sort_values("Importance").plot(
        x="Feature",
        y="Importance",
        kind="barh",
        legend=False,
        title="Random Forest - Feature Importance"
)

    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=300)
    plt.close()
    return model


def forecast_28_days(model, train_history, validation_data):
    """Generate recursive forecasts without using validation actuals."""

    predictions = []

    for item_id, group in validation_data.groupby("item_id"):
        history = (
            train_history[train_history["item_id"] == item_id]
            .sort_values("date")["sales"]
            .astype(float)
            .tolist()
        )

        for _, row in group.sort_values("date").iterrows():
            date = row["date"]

            features = pd.DataFrame([{
                "day_of_week": date.dayofweek,
                "is_weekend": int(date.dayofweek >= 5),
                "month": date.month,
                "day_of_month": date.day,
                "lag_7": history[-7],
                "lag_28": history[-28],
                "rolling_mean_7": sum(history[-7:]) / 7,
                "rolling_mean_28": sum(history[-28:]) / 28
            }], columns=FEATURE_COLUMNS)

            prediction = max(0, float(model.predict(features)[0]))

            predictions.append({
                "item_id": item_id,
                "date": date,
                "prediction": prediction,
                "actual": row["sales"]
            })

            history.append(prediction)

    return pd.DataFrame(predictions)


def evaluate_model(results):
    mae = mean_absolute_error(
        results["actual"], results["prediction"]
    )
    rmse = mean_squared_error(
        results["actual"], results["prediction"]
    ) ** 0.5

    print("\n--- RANDOM FOREST RESULTS ---")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    return mae, rmse
