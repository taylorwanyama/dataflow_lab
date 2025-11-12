"""
Configuration settings for DataFlow Lab
Centralized configuration management
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
UPLOAD_DIR = BASE_DIR / "uploads"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
ASSETS_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

# Application settings
APP_NAME = "DataFlow Lab"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = "Professional Data Inspection, Cleaning & Visualization Tool"

# File upload settings
MAX_FILE_SIZE_MB = 200
ALLOWED_EXTENSIONS = ['.csv', '.xlsx', '.xls']
UPLOAD_FOLDER = str(UPLOAD_DIR)

# Data processing settings
MAX_ROWS_PREVIEW = 1000
DEFAULT_SAMPLE_SIZE = 10000
OUTLIER_METHODS = ['IQR', 'Z-Score']
CORRELATION_METHODS = ['pearson', 'spearman', 'kendall']

# Visualization settings
DEFAULT_PLOT_HEIGHT = 500
DEFAULT_PLOT_WIDTH = 800
COLOR_PALETTE = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A']

# Authentication settings (for FastAPI)
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Database settings (for future use)
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./dataflow.db")

# API settings
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", 8000))
API_RELOAD = os.getenv("API_RELOAD", "True").lower() == "true"

# Streamlit settings
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", 8501))
STREAMLIT_THEME = {
    "primaryColor": "#1f77b4",
    "backgroundColor": "#ffffff",
    "secondaryBackgroundColor": "#f0f2f6",
    "textColor": "#262730",
    "font": "sans serif"
}

# Feature flags
ENABLE_API = True
ENABLE_AUTH = False  # Set to True in production
ENABLE_ADVANCED_STATS = True
ENABLE_ML_FEATURES = False  # For future AI/ML capabilities

# Logging settings
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = BASE_DIR / "logs" / "dataflow.log"
LOG_FILE.parent.mkdir(exist_ok=True)

# Sample datasets
SAMPLE_DATASETS = {
    "sample_sales.csv": "Sales transaction data with missing values and outliers",
    "sample_healthcare.xlsx": "Healthcare patient data with various data quality issues"
}

# Export formats
EXPORT_FORMATS = {
    "csv": {"extension": ".csv", "mime": "text/csv"},
    "excel": {"extension": ".xlsx", "mime": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"},
    "json": {"extension": ".json", "mime": "application/json"},
    "parquet": {"extension": ".parquet", "mime": "application/octet-stream"}
}

# Cleaning methods
MISSING_VALUE_METHODS = {
    "mean": "Fill with mean (numeric only)",
    "median": "Fill with median (numeric only)",
    "mode": "Fill with mode (most frequent)",
    "forward_fill": "Forward fill (use previous value)",
    "backward_fill": "Backward fill (use next value)",
    "drop": "Drop rows with missing values",
    "MICE": "Multivariate Imputation by Chained Equations"
}

DUPLICATE_STRATEGIES = {
    "keep_first": "Keep first occurrence",
    "keep_last": "Keep last occurrence",
    "remove_all": "Remove all duplicates"
}

# Data type conversions
TYPE_CONVERSIONS = {
    "numeric": "Convert to numeric (int/float)",
    "datetime": "Convert to datetime",
    "category": "Convert to category",
    "string": "Convert to string"
}

# Outlier actions
OUTLIER_ACTIONS = {
    "flag": "Flag outliers (add column)",
    "remove": "Remove outlier rows",
    "cap": "Cap outliers at boundaries"
}

# Statistical test thresholds
NORMALITY_ALPHA = 0.05
CORRELATION_THRESHOLD = 0.7
OUTLIER_Z_THRESHOLD = 3.0
OUTLIER_IQR_MULTIPLIER = 1.5

# UI Messages
MESSAGES = {
    "upload_success": "✅ File uploaded successfully!",
    "upload_error": "❌ Error uploading file. Please check the format.",
    "no_data": "⚠️ No data loaded. Please upload a file first.",
    "cleaning_success": "✅ Data cleaning completed successfully!",
    "export_success": "✅ Data exported successfully!",
    "no_numeric_cols": "⚠️ No numeric columns found for this operation.",
    "no_categorical_cols": "⚠️ No categorical columns found for this operation.",
}

# Help text
HELP_TEXT = {
    "missing_values": """
    **Missing Value Imputation:**
    - **Mean**: Best for normally distributed numeric data
    - **Median**: Best for skewed numeric data or with outliers
    - **Mode**: Best for categorical data
    - **Forward/Backward Fill**: Best for time series data
    - **Drop**: Use when missing data is minimal (<5%)
    """,
    
    "outliers": """
    **Outlier Detection Methods:**
    - **IQR (Interquartile Range)**: Values beyond Q1-1.5*IQR or Q3+1.5*IQR
    - **Z-Score**: Values with |z-score| > 3 (assumes normal distribution)
    """,
    
    "correlation": """
    **Correlation Methods:**
    - **Pearson**: Linear relationships, assumes normality
    - **Spearman**: Monotonic relationships, rank-based
    - **Kendall**: Similar to Spearman, better for small samples
    """
}

# Email settings (for future notifications)
EMAIL_ENABLED = os.getenv("EMAIL_ENABLED", "False").lower() == "true"
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", 587))
EMAIL_FROM = os.getenv("EMAIL_FROM", "noreply@dataflow.com")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")

# Redis settings (for future caching)
REDIS_ENABLED = os.getenv("REDIS_ENABLED", "False").lower() == "true"
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))

# Rate limiting
RATE_LIMIT_ENABLED = False
RATE_LIMIT_PER_MINUTE = 60

# Development settings
DEBUG = os.getenv("DEBUG", "True").lower() == "true"
TESTING = os.getenv("TESTING", "False").lower() == "true"

print(f"✅ Configuration loaded: {APP_NAME} v{APP_VERSION}")