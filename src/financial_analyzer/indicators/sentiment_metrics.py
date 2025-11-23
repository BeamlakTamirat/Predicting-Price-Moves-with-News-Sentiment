"""
Sentiment-based feature engineering and aggregation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from ..logger_setup import setup_logger

logger = setup_logger(__name__)


def aggregate_sentiment_features(
    df: pd.DataFrame,
    group_col: str = "trading_date",
    sentiment_col: str = "sentiment_score"
) -> pd.DataFrame:
    """
    Aggregate sentiment features by trading date.
    
    Args:
        df: DataFrame with sentiment data
        group_col: Column to group by
        sentiment_col: Sentiment score column
        
    Returns:
        Aggregated DataFrame with sentiment metrics
    """
    if group_col not in df.columns or sentiment_col not in df.columns:
        logger.error("Required columns not found for sentiment aggregation")
        return pd.DataFrame()
    
    # Group and aggregate
    agg_df = df.groupby(group_col).agg({
        sentiment_col: [
            ('sentiment_mean', 'mean'),
            ('sentiment_median', 'median'),
            ('sentiment_std', 'std'),
            ('sentiment_min', 'min'),
            ('sentiment_max', 'max'),
            ('sentiment_count', 'count')
        ]
    }).reset_index()
    
    # Flatten column names
    agg_df.columns = [col[0] if col[1] == '' else col[1] for col in agg_df.columns]
    
    # Calculate additional metrics
    positive_sentiment = df[df[sentiment_col] > 0.1].groupby(group_col).size()
    negative_sentiment = df[df[sentiment_col] < -0.1].groupby(group_col).size()
    
    agg_df = agg_df.merge(positive_sentiment.rename('positive_count'), 
                         left_on=group_col, right_index=True, how='left')
    agg_df = agg_df.merge(negative_sentiment.rename('negative_count'), 
                         left_on=group_col, right_index=True, how='left')
    
    # Fill NaN values
    agg_df = agg_df.fillna(0)
    
    # Calculate sentiment ratios
    agg_df['positive_ratio'] = agg_df['positive_count'] / agg_df['sentiment_count']
    agg_df['negative_ratio'] = agg_df['negative_count'] / agg_df['sentiment_count']
    
    logger.info(f"Aggregated sentiment features for {len(agg_df)} periods")
    return agg_df
