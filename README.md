# FoodWise AI 🥗
### AI-Powered Demand Forecasting & Inventory Intelligence

FoodWise AI is a machine learning-based retail analytics project that forecasts product demand and provides inventory recommendations to support better stock management.

## Key Features

- **Demand Forecasting:** Predicts product demand for the next 28 days.
- **Machine Learning:** Uses a Random Forest Regressor for demand prediction.
- **Inventory Intelligence:** Identifies understock, overstock, and balanced inventory.
- **Interactive Dashboard:** Displays forecasts, inventory insights, and model performance using Streamlit.
- **Feature Importance:** Identifies the most influential features in demand prediction.


## Dashboard Preview

### Dashboard Overview
![Dashboard Overview](screenshots/dashboard_overview.png)

### Model Performance
![Model Performance](screenshots/model_performance.png)

### Sales Forecast
![Sales Forecast](screenshots/sales_forecast.png)

### Feature Importance
![Feature Importance](screenshots/feature_importance.png)

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Jupyter Notebook
- Git & GitHub

## Machine Learning Model Performance

The Random Forest model was evaluated against a 7-day moving-average baseline.

| Model         | MAE    | RMSE    |
|---------------|--------|---------|
| Baseline      | 8.1479 | 12.6146 |
| Random Forest | 7.1752 | 10.7868 |

The Random Forest model achieved approximately:
- **11.94% improvement in MAE**
- **14.49% improvement in RMSE**

## Inventory Analysis

The project classifies products into three inventory categories:

- Understock Risk
- Overstock Risk
- Balanced

**Note:** Current inventory levels are simulated for analysis because actual inventory data is not available in the dataset. Recommended stock includes a 10% buffer over forecast demand.

## Project Structure

```text
FoodWise-AI/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── 01_data_exploration.ipynb
├── reports/
│   └── figures/
├── src/
│   ├── etl/
│   ├── features/
│   ├── models/
│   └── inventory/
├── app.py
├── requirements.txt
└── README.md
```


## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/varshithagurram/FoodWise-AI.git
cd FoodWise-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the M5 Walmart sales forecasting dataset and place these files inside `data/raw/`:

- sales_train_validation.csv
- calendar.csv
- sell_prices.csv

### 5. Run data preprocessing

```bash
python -m src.etl.preprocess
```

### 6. Train and evaluate models

```bash
python -m src.train
```

This generates the processed data, model evaluation results, sales forecasts, and inventory analysis files.

### 7. Launch the dashboard

```bash
streamlit run app.py
```

**Note:** Dataset files and generated outputs are excluded from GitHub. Run the preprocessing and training steps before launching the dashboard.


## Dataset

This project uses the M5 Walmart sales forecasting dataset, containing historical retail sales information.

## Author

**Varshitha Gurram**

GitHub: [varshithagurram](https://github.com/varshithagurram)