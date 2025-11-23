"""
Configuration settings and constants for the financial analyzer package.
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
CONFIG_DIR = PROJECT_ROOT / "config"

# Data file paths
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "samples"

# Default file names
DEFAULT_NEWS_FILE = "financial_news.csv"
DEFAULT_PRICE_FILE = "stock_prices.csv"

# Analysis parameters
DEFAULT_SENTIMENT_THRESHOLD = 0.1
DEFAULT_CORRELATION_LAGS = 5
DEFAULT_TECHNICAL_INDICATORS = ["SMA", "EMA", "RSI", "MACD"]

# NLP settings
SENTIMENT_MODELS = ["vader", "textblob"]
DEFAULT_SENTIMENT_WEIGHTS = {"vader": 0.7, "textblob": 0.3}

# Visualization settings
DEFAULT_FIGURE_SIZE = (12, 8)
DEFAULT_DPI = 300
PLOT_STYLE = "seaborn-v0_8"

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
