import pandas as pd


def preprocess_custom_data(data):

    required_columns = ["date", "item_id", "sales"]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = data[required_columns].copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["sales"] = pd.to_numeric(
        df["sales"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "item_id", "sales"]
    )

    if (df["sales"] < 0).any():
        raise ValueError("Sales cannot be negative.")

    if df.duplicated(
        subset=["date", "item_id"]
    ).any():
        raise ValueError(
            "Duplicate date and item ID records found."
        )

    df = df.sort_values(
        ["item_id", "date"]
    ).reset_index(drop=True)

    return df
def create_custom_features(data):

    df = data.copy()

    df = df.sort_values(
        ["item_id", "date"]
    ).reset_index(drop=True)

    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month

    df["lag_7"] = (
        df.groupby("item_id")["sales"].shift(7)
    )

    df["lag_28"] = (
        df.groupby("item_id")["sales"].shift(28)
    )

    df["rolling_mean_7"] = (
        df.groupby("item_id")["sales"]
        .transform(
            lambda x: x.shift(1).rolling(7).mean()
        )
    )

    df["rolling_mean_28"] = (
        df.groupby("item_id")["sales"]
        .transform(
            lambda x: x.shift(1).rolling(28).mean()
        )
    )

    return df