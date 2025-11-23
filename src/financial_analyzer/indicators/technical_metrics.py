"""
Technical indicators implementation using TA-Lib and custom calculations.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from ..logger_setup import setup_logger

logger = setup_logger(__name__)


def calculate_moving_averages(
    df: pd.DataFrame,
    price_col: str = "Close",
    periods: List[int] = [5, 10, 20, 50]
) -> pd.DataFrame:
    """
    Calculate Simple and Exponential Moving Averages.
    
    Args:
        df: DataFrame with price data
        price_col: Column name for price data
        periods: List of periods for moving averages
        
    Returns:
        DataFrame with moving average columns added
    """
    result_df = df.copy()
    
    if price_col not in result_df.columns:
        logger.error(f"Price column '{price_col}' not found")
        return result_df
    
    # Ensure price column is numeric
    result_df[price_col] = pd.to_numeric(result_df[price_col], errors='coerce')
    
    for period in periods:
        # Simple Moving Average
        result_df[f'SMA_{period}'] = result_df[price_col].rolling(window=period).mean()
        
        # Exponential Moving Average
        result_df[f'EMA_{period}'] = result_df[price_col].ewm(span=period).mean()
    
    logger.info(f"Calculated moving averages for periods: {periods}")
    return result_df


def calculate_rsi(
    df: pd.DataFrame,
    price_col: str = "Close",
    period: int = 14
) -> pd.DataFrame:
    """
    Calculate Relative Strength Index (RSI).
    
    Args:
        df: DataFrame with price data
        price_col: Column name for price data
        period: RSI calculation period
        
    Returns:
        DataFrame with RSI column added
    """
    result_df = df.copy()
    
    if price_col not in result_df.columns:
        logger.error(f"Price column '{price_col}' not found")
        return result_df
    
    # Calculate price changes
    delta = result_df[price_col].diff()
    
    # Separate gains and losses
    gains = delta.where(delta > 0, 0)
    losses = -delta.where(delta < 0, 0)
    
    # Calculate average gains and losses
    avg_gains = gains.rolling(window=period).mean()
    avg_losses = losses.rolling(window=period).mean()
    
    # Calculate RS and RSI
    rs = avg_gains / avg_losses
    result_df['RSI'] = 100 - (100 / (1 + rs))
    
    logger.info(f"Calculated RSI with period {period}")
    return result_df


def calculate_macd(
    df: pd.DataFrame,
    price_col: str = "Close",
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9
) -> pd.DataFrame:
    """
    Calculate MACD (Moving Average Convergence Divergence).
    
    Args:
        df: DataFrame with price data
        price_col: Column name for price data
        fast_period: Fast EMA period
        slow_period: Slow EMA period
        signal_period: Signal line EMA period
        
    Returns:
        DataFrame with MACD columns added
    """
    result_df = df.copy()
    
    if price_col not in result_df.columns:
        logger.error(f"Price column '{price_col}' not found")
        return result_df
    
    # Calculate EMAs
    ema_fast = result_df[price_col].ewm(span=fast_period).mean()
    ema_slow = result_df[price_col].ewm(span=slow_period).mean()
    
    # Calculate MACD line
    result_df['MACD'] = ema_fast - ema_slow
    
    # Calculate Signal line
    result_df['MACD_Signal'] = result_df['MACD'].ewm(span=signal_period).mean()
    
    # Calculate MACD Histogram
    result_df['MACD_Histogram'] = result_df['MACD'] - result_df['MACD_Signal']
    
    logger.info(f"Calculated MACD with periods {fast_period}/{slow_period}/{signal_period}")
    return result_df


def calculate_bollinger_bands(
    df: pd.DataFrame,
    price_col: str = "Close",
    period: int = 20,
    std_dev: float = 2.0
) -> pd.DataFrame:
    """
    Calculate Bollinger Bands.
    
    Args:
        df: DataFrame with price data
        price_col: Column name for price data
        period: Moving average period
        std_dev: Standard deviation multiplier
        
    Returns:
        DataFrame with Bollinger Bands columns added
    """
    result_df = df.copy()
    
    if price_col not in result_df.columns:
        logger.error(f"Price column '{price_col}' not found")
        return result_df
    
    # Calculate middle band (SMA)
    result_df['BB_Middle'] = result_df[price_col].rolling(window=period).mean()
    
    # Calculate standard deviation
    rolling_std = result_df[price_col].rolling(window=period).std()
    
    # Calculate upper and lower bands
    result_df['BB_Upper'] = result_df['BB_Middle'] + (rolling_std * std_dev)
    result_df['BB_Lower'] = result_df['BB_Middle'] - (rolling_std * std_dev)
    
    # Calculate band width and position
    result_df['BB_Width'] = result_df['BB_Upper'] - result_df['BB_Lower']
    result_df['BB_Position'] = (result_df[price_col] - result_df['BB_Lower']) / result_df['BB_Width']
    
    logger.info(f"Calculated Bollinger Bands with period {period}")
    return result_df


def calculate_daily_returns(
    df: pd.DataFrame,
    price_col: str = "Close"
) -> pd.DataFrame:
    """
    Calculate daily returns and related metrics.
    
    Args:
        df: DataFrame with price data
        price_col: Column name for price data
        
    Returns:
        DataFrame with return columns added
    """
    result_df = df.copy()
    
    if price_col not in result_df.columns:
        logger.error(f"Price column '{price_col}' not found")
        return result_df
    
    # Daily returns (percentage change)
    result_df['Daily_Return'] = result_df[price_col].pct_change()
    
    # Log returns
    result_df['Log_Return'] = np.log(result_df[price_col] / result_df[price_col].shift(1))
    
    # Cumulative returns
    result_df['Cumulative_Return'] = (1 + result_df['Daily_Return']).cumprod() - 1
    
    # Rolling volatility (20-day)
    result_df['Volatility_20d'] = result_df['Daily_Return'].rolling(window=20).std() * np.sqrt(252)
    
    logger.info("Calculated daily returns and volatility metrics")
    return result_df


def calculate_volume_indicators(
    df: pd.DataFrame,
    volume_col: str = "Volume",
    price_col: str = "Close"
) -> pd.DataFrame:
    """
    Calculate volume-based indicators.
    
    Args:
        df: DataFrame with price and volume data
        volume_col: Column name for volume data
        price_col: Column name for price data
        
    Returns:
        DataFrame with volume indicator columns added
    """
    result_df = df.copy()
    
    if volume_col not in result_df.columns:
        logger.warning(f"Volume column '{volume_col}' not found")
        return result_df
    
    # Volume moving averages
    result_df['Volume_SMA_10'] = result_df[volume_col].rolling(window=10).mean()
    result_df['Volume_SMA_20'] = result_df[volume_col].rolling(window=20).mean()
    
    # Volume ratio
    result_df['Volume_Ratio'] = result_df[volume_col] / result_df['Volume_SMA_20']
    
    # On-Balance Volume (OBV)
    if price_col in result_df.columns:
        price_change = result_df[price_col].diff()
        volume_direction = np.where(price_change > 0, result_df[volume_col],
                                  np.where(price_change < 0, -result_df[volume_col], 0))
        result_df['OBV'] = volume_direction.cumsum()
    
    logger.info("Calculated volume indicators")
    return result_df


def calculate_all_indicators(
    df: pd.DataFrame,
    price_col: str = "Close",
    volume_col: str = "Volume"
) -> pd.DataFrame:
    """
    Calculate all technical indicators at once.
    
    Args:
        df: DataFrame with OHLCV data
        price_col: Column name for price data
        volume_col: Column name for volume data
        
    Returns:
        DataFrame with all technical indicators
    """
    result_df = df.copy()
    
    # Sort by date if date column exists
    if 'Date' in result_df.columns:
        result_df = result_df.sort_values('Date')
    
    # Calculate all indicators
    result_df = calculate_moving_averages(result_df, price_col)
    result_df = calculate_rsi(result_df, price_col)
    result_df = calculate_macd(result_df, price_col)
    result_df = calculate_bollinger_bands(result_df, price_col)
    result_df = calculate_daily_returns(result_df, price_col)
    
    if volume_col in result_df.columns:
        result_df = calculate_volume_indicators(result_df, volume_col, price_col)
    
    logger.info("Calculated all technical indicators")
    return result_df
