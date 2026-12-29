import pandas as pd


def generate_custom_forecast(model, data, forecast_days=28):

    feature_columns = [
        "day_of_week",
        "day_of_month",
        "month",
        "lag_7",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28"
    ]

    forecasts = []

    for item_id, group in data.groupby("item_id"):

        group = group.sort_values("date")

        history = group["sales"].astype(float).tolist()
        last_date = group["date"].max()

        if len(history) < 28:
            continue

        for day in range(1, forecast_days + 1):

            forecast_date = (
                last_date + pd.Timedelta(days=day)
            )

            features = pd.DataFrame([{
                "day_of_week": forecast_date.dayofweek,
                "day_of_month": forecast_date.day,
                "month": forecast_date.month,
                "lag_7": history[-7],
                "lag_28": history[-28],
                "rolling_mean_7": sum(history[-7:]) / 7,
                "rolling_mean_28": sum(history[-28:]) / 28
            }])

            prediction = float(
                model.predict(features[feature_columns])[0]
            )

            prediction = max(0, prediction)

            forecasts.append({
                "date": forecast_date,
                "item_id": item_id,
                "predicted_sales": prediction
            })

            history.append(prediction)

    return pd.DataFrame(forecasts)