# FoodWise AI – Demand Forecasting & Inventory Intelligence

An end-to-end machine learning application for retail sales forecasting and inventory risk analysis, built using Python, Scikit-learn and Streamlit.

## Project Overview

FoodWise AI analyzes historical retail sales data, predicts future product demand and provides inventory intelligence through an interactive dashboard.

The application also supports uploading custom retail sales datasets with a standardized schema.

## Key Features

- **Data preprocessing:** Data cleaning, transformation and validation.
- **Exploratory Data Analysis:** Analysis of product sales and historical trends.
- **Demand Forecasting:** 28-day sales forecasting using machine learning.
- **Model Comparison:** Baseline model vs Random Forest.
- **Feature Engineering:** Lag features, rolling averages and calendar features.
- **Inventory Intelligence:** Understock and overstock risk classification using simulated inventory levels.
- **Custom Dataset Support:** Upload and validate external retail sales CSV files.
- **Custom ML Training:** Train a Random Forest model on uploaded datasets.
- **Interactive Dashboard:** Visualizations, metrics and downloadable reports.
- **Automated Testing:** Unit tests and GitHub Actions CI.

## Model Performance

| Model | MAE | RMSE |
|---|---:|---:|
| Baseline | 8.1479 | 12.6146 |
| Random Forest | 7.1752 | 10.7868 |

The Random Forest model improved MAE by approximately 11.94% compared with the baseline.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- PyArrow
- Git and GitHub
- GitHub Actions

## Custom Dataset Format

Required CSV columns:

| Column | Description |
|---|---|
| date | Sales transaction date |
| item_id | Product identifier |
| sales | Units sold |

Optional columns can be extended in future versions.

## Project Structure

```text
FoodWise-AI/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── reports/
├── screenshots/
├── src/
│   ├── etl/
│   ├── features/
│   ├── models/
│   └── inventory/
├── tests/
├── .github/workflows/
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/varshithagurram/FoodWise-AI.git
cd FoodWise-AI
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Launch the dashboard:

```bash
streamlit run app.py
```

## Run Tests

```bash
python -m unittest discover -s src -p "test_*.py" -v
```

## Important Notes

- Inventory stock levels in the demonstration dataset are simulated, not actual store inventory.
- Custom dataset forecasting requires sufficient historical sales data.
- Forecasting performance depends on the quality and characteristics of the uploaded dataset.

## Dashboard Screenshots

### Dashboard Overview
![Dashboard Overview](screenshots/dashboard_overview.png)

### Sales Forecasting
![Sales Forecasting](screenshots/sales_forecast.png)

### Model Performance
![Model Performance](screenshots/model_performance.png)

### Feature Importance
![Feature Importance](screenshots/feature_importance.png)

### Inventory Analysis
![Inventory Analysis](screenshots/inventory_analysis.png)
## Author

**Varshitha Gurram**

Computer Science and Engineering

[GitHub – FoodWise AI](https://github.com/varshithagurram/FoodWise-AI)
