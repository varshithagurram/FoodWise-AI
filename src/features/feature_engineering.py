import pandas as pd


def create_features(data):
    """Create time-based and historical sales features."""

    data = data.copy()

    # Ensure chronological order
    data = data.sort_values(
        ["item_id", "date"]
    ).reset_index(drop=True)

    # Time-based features
    data["day_of_week"] = data["date"].dt.dayofweek
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    data["month"] = data["date"].dt.month
    data["day_of_month"] = data["date"].dt.day

    # Historical sales features
    grouped = data.groupby("item_id")["sales"]

    data["lag_7"] = grouped.shift(7)
    data["lag_28"] = grouped.shift(28)

    # Rolling averages (exclude current day's sales)
    data["rolling_mean_7"] = (
        data.groupby("item_id")["sales"]
        .transform(lambda x: x.shift(1).rolling(7).mean())
    )

    data["rolling_mean_28"] = (
        data.groupby("item_id")["sales"]
        .transform(lambda x: x.shift(1).rolling(28).mean())
    )

    return data