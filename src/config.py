from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset configuration
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Store configuration
STORE_ID = "CA_3"

# Forecasting configuration
FORECAST_HORIZON = 28
VALIDATION_DAYS = 28