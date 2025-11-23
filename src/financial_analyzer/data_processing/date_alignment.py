"""
Date alignment utilities for synchronizing news data with trading days.
"""

import pandas as pd
import numpy as np
from typing import Optional
from ..logger_setup import setup_logger

logger = setup_logger(__name__)


def align_news_to_trading_days(
    news_df: pd.DataFrame,
    market_df: pd.DataFrame,
    news_date_col: str = "date",
    market_date_col: str = "Date"
) -> pd.DataFrame:
    """
    Align news data to trading days based on market data availability.
    
    Args:
        news_df: News DataFrame with date column
        market_df: Market DataFrame with trading dates
        news_date_col: Column name for news dates
        market_date_col: Column name for market dates
        
    Returns:
        News DataFrame with additional trading_date column
    """
    news_aligned = news_df.copy()
    
    # Ensure date columns are datetime
    news_aligned[news_date_col] = pd.to_datetime(news_aligned[news_date_col])
    market_dates = pd.to_datetime(market_df[market_date_col]).dt.normalize()
    
    # Get unique trading days
    trading_days = sorted(market_dates.unique())
    
    # Normalize news dates to date only
    news_aligned['news_date_normalized'] = news_aligned[news_date_col].dt.normalize()
    
    # Map each news item to the closest trading day
    def find_closest_trading_day(news_date):
        """Find the closest trading day for a given news date."""
        if pd.isna(news_date):
            return None
            
        # If news date is a trading day, use it
        if news_date in trading_days:
            return news_date
            
        # Find the next trading day
        future_days = [day for day in trading_days if day >= news_date]
        if future_days:
            return future_days[0]
            
        # If no future trading day, use the last trading day
        return trading_days[-1] if trading_days else None
    
    news_aligned['trading_date'] = news_aligned['news_date_normalized'].apply(
        find_closest_trading_day
    )
    
    # Remove rows where no trading date could be found
    initial_count = len(news_aligned)
    news_aligned = news_aligned.dropna(subset=['trading_date'])
    dropped_count = initial_count - len(news_aligned)
    
    if dropped_count > 0:
        logger.warning(f"Dropped {dropped_count} news items without valid trading dates")
    
    logger.info(f"Aligned {len(news_aligned)} news items to trading days")
    return news_aligned


def aggregate_daily_news(
    news_df: pd.DataFrame,
    group_by_col: str = "trading_date",
    text_col: str = "headline"
) -> pd.DataFrame:
    """
    Aggregate news items by trading day.
    
    Args:
        news_df: News DataFrame with trading_date column
        group_by_col: Column to group by (typically trading_date)
        text_col: Text column to aggregate
        
    Returns:
        Aggregated DataFrame with daily news metrics
    """
    if group_by_col not in news_df.columns:
        raise ValueError(f"Column '{group_by_col}' not found in news DataFrame")
    
    # Group by trading date and aggregate
    aggregated = news_df.groupby(group_by_col).agg({
        text_col: [
            ('headline_count', 'count'),
            ('combined_headlines', lambda x: ' | '.join(x.astype(str)))
        ],
        'publisher': [
            ('unique_publishers', 'nunique'),
            ('publisher_list', lambda x: ', '.join(x.unique()))
        ],
        'stock': [
            ('unique_stocks', 'nunique'),
            ('stock_list', lambda x: ', '.join(x.unique()))
        ]
    }).reset_index()
    
    # Flatten column names
    aggregated.columns = [
        col[0] if col[1] == '' else col[1] 
        for col in aggregated.columns
    ]
    
    logger.info(f"Aggregated news into {len(aggregated)} daily records")
    return aggregated


def merge_news_with_market_data(
    news_df: pd.DataFrame,
    market_df: pd.DataFrame,
    date_col: str = "trading_date",
    market_date_col: str = "Date"
) -> pd.DataFrame:
    """
    Merge aggregated news data with market data on trading dates.
    
    Args:
        news_df: Aggregated news DataFrame
        market_df: Market data DataFrame
        date_col: Date column in news DataFrame
        market_date_col: Date column in market DataFrame
        
    Returns:
        Merged DataFrame with news and market data
    """
    # Normalize market dates
    market_normalized = market_df.copy()
    market_normalized[market_date_col] = pd.to_datetime(
        market_normalized[market_date_col]
    ).dt.normalize()
    
    # Merge on dates
    merged = pd.merge(
        news_df,
        market_normalized,
        left_on=date_col,
        right_on=market_date_col,
        how='inner'
    )
    
    logger.info(f"Merged data contains {len(merged)} records")
    return merged
