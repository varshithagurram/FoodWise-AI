import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="FoodWise AI",
    page_icon="📊",
    layout="wide"
)

st.title("🥗 FoodWise AI")
st.subheader("AI-Powered Demand Forecasting & Inventory Intelligence")

st.markdown("""
Welcome to FoodWise AI!

This dashboard provides:
- Sales demand forecasting
- Machine learning model evaluation
- Feature importance analysis
- Inventory risk monitoring
""")

st.divider()

st.header("Dashboard Overview")

DATA_PATH = Path(__file__).resolve().parent / "data" / "processed"

inventory_path = DATA_PATH / "inventory_analysis.csv"

if inventory_path.exists():
    try:
         inventory = pd.read_csv(inventory_path)
    except Exception as e:
         st.error(f"Unable to load inventory data: {e}")
         st.stop()
    required_columns = [
    "item_id",
    "expected_demand",
    "recommended_stock",
    "simulated_current_stock",
    "inventory_status"
]

    if not all(column in inventory.columns for column in required_columns):
      st.error("Inventory data is missing required columns.")
      st.stop()
    st.success("Inventory data loaded successfully!")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Products", len(inventory))
    col2.metric(
        "Understock Risk",
        (inventory["inventory_status"] == "Understock Risk").sum()
    )
    col3.metric(
        "Overstock Risk",
        (inventory["inventory_status"] == "Overstock Risk").sum()
    )
    col4.metric(
        "Balanced",
        (inventory["inventory_status"] == "Balanced").sum()
    )

    st.subheader("Inventory Risk Distribution")

    status_counts = inventory["inventory_status"].value_counts()

    chart_data = pd.DataFrame({"Products": status_counts})
    st.bar_chart(chart_data)

    st.subheader("Inventory Details")
    st.dataframe(inventory, use_container_width=True)

else:
    st.warning(
        "Inventory data file not found. "
        "Please run the training pipeline first."
    )

st.divider()

st.header("Machine Learning - Feature Importance")

feature_path = DATA_PATH / "feature_importance.csv"

if feature_path.exists():
     try:
          feature_importance = pd.read_csv(feature_path)
     except Exception as e:
          st.error(f"Unable to load feature importance data: {e}")
          st.stop()
     required_columns = ["Feature", "Importance"]

     if not all(column in feature_importance.columns for column in required_columns):
      st.error("Feature importance data is missing required columns.")
      st.stop()
     st.bar_chart(
        feature_importance.set_index("Feature")["Importance"]
    )

     st.dataframe(
        feature_importance,
        use_container_width=True
    )
else:
    st.warning("Feature importance data not found.")
st.divider()

st.header("Model Performance Comparison")

metrics_path = DATA_PATH / "model_metrics.csv"

if metrics_path.exists():
    try:
      metrics = pd.read_csv(metrics_path)
    except Exception as e:
     st.error(f"Unable to load model metrics: {e}")
     st.stop()
    required_columns = ["Model", "MAE", "RMSE"]

    if not all(column in metrics.columns for column in required_columns):
      st.error("Model metrics data is missing required columns.")
      st.stop()
    col1, col2 = st.columns(2)

    for _, row in metrics.iterrows():
        with col1 if row["Model"] == "Baseline" else col2:
            st.subheader(row["Model"])
            st.metric("MAE", round(row["MAE"], 4))
            st.metric("RMSE", round(row["RMSE"], 4))

    st.dataframe(metrics, use_container_width=True)

else:
    st.warning("Model metrics file not found.")
st.divider()

st.header("28-Day Sales Forecast")

forecast_path = DATA_PATH / "sales_forecast.csv"

if forecast_path.exists():
    try:
       forecast = pd.read_csv(forecast_path)
    except Exception as e:
     st.error(f"Unable to load sales forecast data: {e}")
     st.stop()
    required_columns = ["item_id", "date", "actual", "prediction"]

    if not all(column in forecast.columns for column in required_columns):
      st.error("Sales forecast data is missing required columns.")
      st.stop()
    forecast["date"] = pd.to_datetime(forecast["date"])

    daily_forecast = forecast.groupby("date").agg(
        Actual_Sales=("actual", "sum"),
        Predicted_Sales=("prediction", "sum")
    )

    st.line_chart(daily_forecast)
    st.subheader("Individual Product Forecast")

    selected_product = st.selectbox(
    "Select a Product",
    forecast["item_id"].unique()
)

    product_forecast = forecast[
    forecast["item_id"] == selected_product
].set_index("date")

    st.line_chart(
    product_forecast[["actual", "prediction"]]
)
    st.subheader("Forecast Data")
    st.dataframe(forecast, use_container_width=True)

else:
    st.warning("Sales forecast file not found.")