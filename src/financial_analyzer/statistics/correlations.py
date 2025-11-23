"""
Correlation analysis between sentiment and stock price movements.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy import stats
from ..logger_setup import setup_logger

logger = setup_logger(__name__)


def calculate_sentiment_correlation(
    sentiment_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    sentiment_col: str = "sentiment_mean",
    returns_col: str = "Daily_Return",
    date_col: str = "Date"
) -> Dict[str, float]:
    """
    Calculate correlation between sentiment and stock returns.
    
    Args:
        sentiment_df: DataFrame with sentiment data
        returns_df: DataFrame with stock returns
        sentiment_col: Sentiment column name
        returns_col: Returns column name
        date_col: Date column for merging
        
    Returns:
        Dictionary with correlation metrics
    """
    # Merge dataframes on date
    merged_df = pd.merge(sentiment_df, returns_df, on=date_col, how='inner')
    
    if len(merged_df) == 0:
        logger.warning("No matching dates found between sentiment and returns data")
        return {}
    
    # Calculate correlations
    sentiment_values = merged_df[sentiment_col].dropna()
    returns_values = merged_df[returns_col].dropna()
    
    # Align the data
    valid_indices = sentiment_values.index.intersection(returns_values.index)
    sentiment_aligned = sentiment_values.loc[valid_indices]
    returns_aligned = returns_values.loc[valid_indices]
    
    if len(sentiment_aligned) < 2:
        logger.warning("Insufficient data for correlation calculation")
        return {}
    
    # Pearson correlation
    pearson_corr, pearson_p = stats.pearsonr(sentiment_aligned, returns_aligned)
    
    # Spearman correlation
    spearman_corr, spearman_p = stats.spearmanr(sentiment_aligned, returns_aligned)
    
    results = {
        'pearson_correlation': pearson_corr,
        'pearson_p_value': pearson_p,
        'spearman_correlation': spearman_corr,
        'spearman_p_value': spearman_p,
        'sample_size': len(sentiment_aligned)
    }
    
    logger.info(f"Calculated correlations with {len(sentiment_aligned)} observations")
    return results


def lag_correlation_analysis(
    sentiment_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    max_lags: int = 5,
    sentiment_col: str = "sentiment_mean",
    returns_col: str = "Daily_Return",
    date_col: str = "Date"
) -> pd.DataFrame:
    """
    Analyze correlation at different time lags.
    
    Args:
        sentiment_df: DataFrame with sentiment data
        returns_df: DataFrame with stock returns
        max_lags: Maximum number of lags to test
        sentiment_col: Sentiment column name
        returns_col: Returns column name
        date_col: Date column for merging
        
    Returns:
        DataFrame with lag correlation results
    """
    # Merge and sort data
    merged_df = pd.merge(sentiment_df, returns_df, on=date_col, how='inner')
    merged_df = merged_df.sort_values(date_col)
    
    results = []
    
    for lag in range(0, max_lags + 1):
        # Shift returns by lag periods
        if lag == 0:
            shifted_returns = merged_df[returns_col]
        else:
            shifted_returns = merged_df[returns_col].shift(-lag)
        
        # Calculate correlation
        valid_mask = ~(merged_df[sentiment_col].isna() | shifted_returns.isna())
        
        if valid_mask.sum() > 1:
            corr, p_value = stats.pearsonr(
                merged_df[sentiment_col][valid_mask],
                shifted_returns[valid_mask]
            )
            
            results.append({
                'lag': lag,
                'correlation': corr,
                'p_value': p_value,
                'sample_size': valid_mask.sum()
            })
    
    results_df = pd.DataFrame(results)
    logger.info(f"Completed lag correlation analysis for {max_lags} lags")
    return results_df


def rolling_correlation(
    sentiment_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    window: int = 30,
    sentiment_col: str = "sentiment_mean",
    returns_col: str = "Daily_Return",
    date_col: str = "Date"
) -> pd.DataFrame:
    """
    Calculate rolling correlation over time.
    
    Args:
        sentiment_df: DataFrame with sentiment data
        returns_df: DataFrame with stock returns
        window: Rolling window size
        sentiment_col: Sentiment column name
        returns_col: Returns column name
        date_col: Date column for merging
        
    Returns:
        DataFrame with rolling correlations
    """
    # Merge and sort data
    merged_df = pd.merge(sentiment_df, returns_df, on=date_col, how='inner')
    merged_df = merged_df.sort_values(date_col)
    
    # Calculate rolling correlation
    rolling_corr = merged_df[sentiment_col].rolling(window=window).corr(
        merged_df[returns_col]
    )
    
    result_df = merged_df[[date_col]].copy()
    result_df['rolling_correlation'] = rolling_corr
    result_df['window_size'] = window
    
    logger.info(f"Calculated rolling correlation with window size {window}")
    return result_df


def correlation_by_sentiment_strength(
    sentiment_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    sentiment_col: str = "sentiment_mean",
    returns_col: str = "Daily_Return",
    date_col: str = "Date",
    quantiles: List[float] = [0.2, 0.4, 0.6, 0.8]
) -> Dict[str, Dict]:
    """
    Analyze correlation for different sentiment strength levels.
    
    Args:
        sentiment_df: DataFrame with sentiment data
        returns_df: DataFrame with stock returns
        sentiment_col: Sentiment column name
        returns_col: Returns column name
        date_col: Date column for merging
        quantiles: Quantile thresholds for sentiment strength
        
    Returns:
        Dictionary with correlations by sentiment strength
    """
    # Merge data
    merged_df = pd.merge(sentiment_df, returns_df, on=date_col, how='inner')
    
    # Calculate absolute sentiment for strength measure
    merged_df['sentiment_strength'] = abs(merged_df[sentiment_col])
    
    # Define quantile ranges
    quantile_values = merged_df['sentiment_strength'].quantile(quantiles).tolist()
    
    results = {}
    
    for i, threshold in enumerate(quantile_values):
        if i == 0:
            mask = merged_df['sentiment_strength'] <= threshold
            label = f"Low (≤{threshold:.2f})"
        else:
            prev_threshold = quantile_values[i-1]
            mask = (merged_df['sentiment_strength'] > prev_threshold) & \
                   (merged_df['sentiment_strength'] <= threshold)
            label = f"Medium-{i} ({prev_threshold:.2f}-{threshold:.2f})"
    
        # High sentiment strength (above highest quantile)
        if i == len(quantile_values) - 1:
            high_mask = merged_df['sentiment_strength'] > threshold
            if high_mask.sum() > 1:
                corr, p_val = stats.pearsonr(
                    merged_df[sentiment_col][high_mask],
                    merged_df[returns_col][high_mask]
                )
                results[f"High (>{threshold:.2f})"] = {
                    'correlation': corr,
                    'p_value': p_val,
                    'sample_size': high_mask.sum()
                }
        
        # Current quantile range
        if mask.sum() > 1:
            corr, p_val = stats.pearsonr(
                merged_df[sentiment_col][mask],
                merged_df[returns_col][mask]
            )
            results[label] = {
                'correlation': corr,
                'p_value': p_val,
                'sample_size': mask.sum()
            }
    
    logger.info(f"Analyzed correlation by sentiment strength across {len(results)} levels")
    return results
