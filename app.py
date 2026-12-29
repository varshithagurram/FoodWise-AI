import streamlit as st
import pandas as pd
from pathlib import Path
from src.models.custom_model import train_custom_model
from src.models.custom_forecast import generate_custom_forecast
st.set_page_config(
    page_title="FoodWise AI",
    page_icon="📊",
    layout="wide"
)
st.sidebar.title("🥗 FoodWise AI")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Sales Forecasting",
        "Model Performance",
        "Inventory Analysis",
        "Custom Dataset"
    ]
)
st.sidebar.markdown("---")
st.sidebar.caption("AI-Powered Retail Intelligence")
st.sidebar.markdown("**Project:** FoodWise AI")
st.sidebar.markdown("**Forecast Horizon:** 28 Days")
st.sidebar.markdown("**Model:** Random Forest")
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


DATA_PATH = Path(__file__).resolve().parent / "data" / "processed"


def load_data(filename, required_columns):
    file_path = DATA_PATH / filename

    if not file_path.exists():
        st.warning(f"{filename} not found. Please run the training pipeline.")
        return None

    try:
        data = pd.read_csv(file_path)
    except Exception as e:
        st.error(f"Unable to load {filename}: {e}")
        return None

    if not all(col in data.columns for col in required_columns):
        st.error(f"{filename} is missing required columns.")
        return None

    return data


if page == "Dashboard Overview":

    st.header("Dashboard Overview")
    st.caption(
    "Monitor product inventory risks and explore the latest "
    "28-day sales demand forecasts in one place."
)

    inventory = load_data(
        "inventory_analysis.csv",
        ["item_id", "inventory_status"]
    )

    if inventory is not None:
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
    st.divider()
    st.subheader("Sales Forecast Highlights")

    forecast = load_data(
        "sales_forecast.csv",
        ["item_id", "date", "actual", "prediction"]
    )

    if forecast is not None:
        forecast["date"] = pd.to_datetime(forecast["date"])

        total_forecast = forecast["prediction"].sum()

        daily_sales = forecast.groupby("date")["prediction"].sum()

        average_daily_forecast = daily_sales.mean()

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Forecasted Sales",
            f"{total_forecast:,.0f}"
        )

        col2.metric(
            "Average Daily Forecast",
            f"{average_daily_forecast:,.0f}"
        )

    st.info("Use the sidebar to explore forecasting, model performance and inventory analysis.")


elif page == "Sales Forecasting":

    st.header("28-Day Sales Forecast")
    st.caption(
    "Explore predicted sales for the next 28 days "
    "and compare them with actual sales."
)

    forecast = load_data(
        "sales_forecast.csv",
        ["item_id", "date", "actual", "prediction"]
    )

    if forecast is not None:
        forecast["date"] = pd.to_datetime(forecast["date"])

        daily_forecast = forecast.groupby("date").agg(
            Actual_Sales=("actual", "sum"),
            Predicted_Sales=("prediction", "sum")
        )

        st.subheader("Overall Sales Forecast")
        st.line_chart(daily_forecast)

        st.subheader("Individual Product Forecast")

        selected_product = st.selectbox(
            "Select a Product",
            forecast["item_id"].unique()
        )

        product_forecast = forecast[
            forecast["item_id"] == selected_product
        ].set_index("date")

        st.line_chart(product_forecast[["actual", "prediction"]])

        st.subheader("Forecast Data")
        st.dataframe(forecast, use_container_width=True)
        st.download_button(
    label="Download Sales Forecast",
    data=forecast.to_csv(index=False).encode("utf-8"),
    file_name="foodwise_sales_forecast.csv",
    mime="text/csv"
)

elif page == "Model Performance":

    st.header("Model Performance Comparison")
    st.caption(
    "Compare forecasting accuracy between the baseline "
    "and Random Forest models. Lower MAE and RMSE indicate better performance."
)

    metrics = load_data(
        "model_metrics.csv",
        ["Model", "MAE", "RMSE"]
    )

    if metrics is not None:
        col1, col2 = st.columns(2)

        for _, row in metrics.iterrows():
            with col1 if row["Model"] == "Baseline" else col2:
                st.subheader(row["Model"])
                st.metric("MAE", round(row["MAE"], 4))
                st.metric("RMSE", round(row["RMSE"], 4))

        st.subheader("Model Metrics")
        st.dataframe(metrics, use_container_width=True)
        st.download_button(
    label="Download Model Metrics",
    data=metrics.to_csv(index=False).encode("utf-8"),
    file_name="foodwise_model_metrics.csv",
    mime="text/csv"
)
    st.divider()

    st.subheader("Feature Importance")

    feature_importance = load_data(
        "feature_importance.csv",
        ["Feature", "Importance"]
    )

    if feature_importance is not None:
        st.bar_chart(
            feature_importance.set_index("Feature")["Importance"]
        )

        st.dataframe(feature_importance, use_container_width=True)


elif page == "Inventory Analysis":

    st.header("Inventory Risk Analysis")
    st.caption(
    "Note: Inventory risk categories are based on simulated stock "
    "levels and forecasted demand, not actual store inventory records."
)
    inventory = load_data(
        "inventory_analysis.csv",
        [
            "item_id",
            "expected_demand",
            "recommended_stock",
            "simulated_current_stock",
            "inventory_status"
        ]
    )

    if inventory is not None:
        status_filter = st.selectbox(
    "Filter by Inventory Status",
    ["All", "Understock Risk", "Overstock Risk", "Balanced"]
)

    if status_filter != "All":
     filtered_inventory = inventory[
        inventory["inventory_status"] == status_filter
    ]
    else:
        filtered_inventory = inventory.copy()
    st.subheader("Inventory Risk Distribution")

    status_counts = filtered_inventory["inventory_status"].value_counts()

    chart_data = pd.DataFrame({"Products": status_counts})
    st.bar_chart(chart_data)

    st.subheader("Inventory Details")
    st.dataframe(filtered_inventory, use_container_width=True)
    st.download_button(
     label="Download Inventory Report",
     data=inventory.to_csv(index=False).encode("utf-8"),
     file_name="foodwise_inventory_report.csv",
     mime="text/csv"
)
elif page == "Custom Dataset":

    st.header("Custom Dataset Upload")

    st.write(
        "Upload your own historical sales dataset "
        "to use FoodWise AI with different products."
    )

    uploaded_file = st.file_uploader(
        "Upload Sales Dataset (CSV)",
        type=["csv"]
    )

    
    if uploaded_file is not None:
        try:
            custom_data = pd.read_csv(uploaded_file)

            required_columns = ["date", "item_id", "sales"]

            missing_columns = [
                col for col in required_columns
                if col not in custom_data.columns
            ]

            if missing_columns:
                st.error(
                    f"Missing required columns: {missing_columns}"
                )
            else:
                custom_data["sales"] = pd.to_numeric(
                    custom_data["sales"],
                    errors="coerce"
                )
                custom_data["date"] = pd.to_datetime(
                    custom_data["date"],
                    errors="coerce"
                )

                if custom_data["date"].isna().any():
                    st.error("Dataset contains invalid or missing dates.")
                else:
                    if (
                        custom_data["sales"].isna().any()
                        or (custom_data["sales"] < 0).any()
                        or custom_data["item_id"].isna().any()
                    ):
                        st.error(
                            "Sales must contain valid, non-negative numbers,"
                            "and item IDs must not be missing."
                        )
                    else:
                            if custom_data.duplicated(
                             subset=["date", "item_id"]
                            ).any():
                              st.warning(
                                "Duplicate date and item ID records found."
                            )
                            else:
                                product_counts = custom_data.groupby(
                                "item_id"
                            )["date"].nunique()

                            insufficient_products = product_counts[
                                product_counts < 28
                            ]

                            if not insufficient_products.empty:
                                   st.warning(
                                      f"{len(insufficient_products)} products have fewer "
                                     "than 28 days of sales history. "
                                      "More historical data is recommended for forecasting."
                                       ) 
                            st.success("Dataset uploaded successfully!")

                            st.subheader("Dataset Preview")
                            st.dataframe(
                                custom_data.head(10),
                                use_container_width=True
                                 )

                            st.write(
                                "Dataset Shape:",
                                custom_data.shape
                            )
                            st.write(
                              "Date Range:",
                               f"{custom_data['date'].min().date()} to "
                               f"{custom_data['date'].max().date()}"
                                 )
                            st.write(
                              "Unique Products:",
                               custom_data["item_id"].nunique()
                                )  
                            st.write(
                                "Total Sales:",
                                 custom_data["sales"].sum()
                                   ) 
                            daily_sales = custom_data.groupby("date")["sales"].sum()

                            st.subheader("Daily Sales Trend")
                            st.line_chart(daily_sales)  
                            product_sales = (
                           custom_data.groupby("item_id")["sales"]
                           .sum()
                         .sort_values(ascending=False)
                          .head(10)
                            )

                            st.subheader("Top 10 Products by Sales")
                            st.bar_chart(product_sales)
                            st.subheader("Custom Machine Learning Model")

                            if st.button("Train Custom Forecasting Model"):

                               try:
                                  model, metrics = train_custom_model(custom_data)

                                  st.success("Custom model trained successfully!")

                                  st.write("Mean Absolute Error (MAE):", round(metrics["MAE"], 2))
                                  st.write("Root Mean Squared Error (RMSE):", round(metrics["RMSE"], 2))
                                  forecast_data = generate_custom_forecast(
                                      model,
                                      custom_data,
                                      forecast_days=28
                                   )

                                  if forecast_data.empty:
                                      st.warning(
                                              "No forecasts generated. "
                                               "Each product needs at least 28 days of history."
                                          )
                                  else:
                                       st.subheader("28-Day Custom Sales Forecast")

                                       st.dataframe(
                                                  forecast_data,
                                              use_container_width=True
                                        )
                                       st.write(
                                         "Average Predicted Daily Sales:",
                                          round(forecast_data["predicted_sales"].mean(), 2)
                                          )

                                       st.write(
                                           "Total Predicted Sales (28 Days):",
                                              round(forecast_data["predicted_sales"].sum(), 2)
                                       )
                                       st.download_button(
                                              label="Download Custom Forecast",
                                                  data=forecast_data.to_csv(index=False),
                                          file_name="foodwise_custom_forecast.csv",
                                           mime="text/csv"
                                         )

                                       st.line_chart(
                                               forecast_data.pivot(
                                             index="date",
                                              columns="item_id",
                                               values="predicted_sales"
                                             )
                                       )
                               except ValueError as e:
                                  st.error(str(e))

                               except Exception as e:
                                  st.error(f"Model training failed: {e}") 
                            st.download_button(
                            label="Download Uploaded Dataset",
                            data=custom_data.to_csv(index=False),
                            file_name="foodwise_custom_dataset.csv",
                             mime="text/csv"
                            )        
        except Exception as e:
            st.error(f"Unable to read the uploaded CSV: {e}")

st.divider()

st.caption(
    "FoodWise AI | AI-Powered Demand Forecasting & Inventory Intelligence"
)

st.caption(
    "Built with Python, Pandas, Scikit-learn and Streamlit"
)