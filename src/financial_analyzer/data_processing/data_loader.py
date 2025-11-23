"""
Data loading utilities for financial news and market data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union
from ..logger_setup import setup_logger
from ..configuration import RAW_DATA_DIR, DEFAULT_NEWS_FILE, DEFAULT_PRICE_FILE

logger = setup_logger(__name__)


def load_news_data(
    file_path: Optional[Union[str, Path]] = None,
    date_column: str = "date",
    timezone: str = "UTC-4"
) -> pd.DataFrame:
    """
    Load financial news data from CSV file.
    
    Args:
        file_path: Path to news CSV file. If None, uses default location.
        date_column: Name of the date column
        timezone: Timezone for date parsing
        
    Returns:
        DataFrame with news data
    """
    if file_path is None:
        file_path = RAW_DATA_DIR / DEFAULT_NEWS_FILE
    
    file_path = Path(file_path)
    
    if not file_path.exists():
        logger.error(f"News data file not found: {file_path}")
        raise FileNotFoundError(f"News data file not found: {file_path}")
    
    logger.info(f"Loading news data from: {file_path}")
    
    try:
        # Load the CSV file
        df = pd.read_csv(file_path)
        
        # Parse dates
        if date_column in df.columns:
            df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
            
            # Remove rows with invalid dates
            initial_count = len(df)
            df = df.dropna(subset=[date_column])
            dropped_count = initial_count - len(df)
            
            if dropped_count > 0:
                logger.warning(f"Dropped {dropped_count} rows with invalid dates")
        
        # Basic data validation
        required_columns = ['headline', 'publisher', 'stock', date_column]
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            logger.warning(f"Missing expected columns: {missing_columns}")
        
        logger.info(f"Successfully loaded {len(df)} news records")
        return df
        
    except Exception as e:
        logger.error(f"Error loading news data: {str(e)}")
        raise


def load_market_data(
    file_path: Optional[Union[str, Path]] = None,
    date_column: str = "Date",
    symbol_filter: Optional[list] = None
) -> pd.DataFrame:
    """
    Load stock market price data from CSV file.
    
    Args:
        file_path: Path to market data CSV file. If None, uses default location.
        date_column: Name of the date column
        symbol_filter: List of stock symbols to filter for
        
    Returns:
        DataFrame with market data
    """
    if file_path is None:
        file_path = RAW_DATA_DIR / DEFAULT_PRICE_FILE
    
    file_path = Path(file_path)
    
    if not file_path.exists():
        logger.error(f"Market data file not found: {file_path}")
        raise FileNotFoundError(f"Market data file not found: {file_path}")
    
    logger.info(f"Loading market data from: {file_path}")
    
    try:
        # Load the CSV file
        df = pd.read_csv(file_path)
        
        # Parse dates
        if date_column in df.columns:
            df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
            
            # Remove rows with invalid dates
            initial_count = len(df)
            df = df.dropna(subset=[date_column])
            dropped_count = initial_count - len(df)
            
            if dropped_count > 0:
                logger.warning(f"Dropped {dropped_count} rows with invalid dates")
        
        # Filter by symbols if specified
        if symbol_filter and 'Symbol' in df.columns:
            df = df[df['Symbol'].isin(symbol_filter)]
            logger.info(f"Filtered data for symbols: {symbol_filter}")
        
        # Validate OHLC columns
        price_columns = ['Open', 'High', 'Low', 'Close']
        for col in price_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Validate Volume column
        if 'Volume' in df.columns:
            df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce')
        
        logger.info(f"Successfully loaded {len(df)} market records")
        return df
        
    except Exception as e:
        logger.error(f"Error loading market data: {str(e)}")
        raise


def validate_data_quality(df: pd.DataFrame, data_type: str = "news") -> dict:
    """
    Perform basic data quality checks on loaded data.
    
    Args:
        df: DataFrame to validate
        data_type: Type of data ("news" or "market")
        
    Returns:
        Dictionary with validation results
    """
    results = {
        'total_rows': len(df),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_rows': df.duplicated().sum(),
        'data_types': df.dtypes.to_dict()
    }
    
    if data_type == "news":
        # News-specific validations
        if 'headline' in df.columns:
            results['empty_headlines'] = df['headline'].isnull().sum()
            results['avg_headline_length'] = df['headline'].str.len().mean()
        
        if 'publisher' in df.columns:
            results['unique_publishers'] = df['publisher'].nunique()
    
    elif data_type == "market":
        # Market-specific validations
        price_cols = ['Open', 'High', 'Low', 'Close']
        available_price_cols = [col for col in price_cols if col in df.columns]
        
        if available_price_cols:
            results['negative_prices'] = (df[available_price_cols] < 0).sum().to_dict()
            results['zero_prices'] = (df[available_price_cols] == 0).sum().to_dict()
    
    return results
