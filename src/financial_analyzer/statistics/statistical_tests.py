"""
Statistical hypothesis testing for sentiment-return relationships.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy import stats
from ..logger_setup import setup_logger

logger = setup_logger(__name__)


def perform_significance_tests(
    sentiment_data: pd.Series,
    returns_data: pd.Series,
    alpha: float = 0.05
) -> Dict[str, float]:
    """
    Perform statistical significance tests on sentiment-return relationship.
    
    Args:
        sentiment_data: Series with sentiment scores
        returns_data: Series with return values
        alpha: Significance level
        
    Returns:
        Dictionary with test results
    """
    # Align data
    aligned_data = pd.DataFrame({
        'sentiment': sentiment_data,
        'returns': returns_data
    }).dropna()
    
    if len(aligned_data) < 3:
        logger.warning("Insufficient data for statistical tests")
        return {}
    
    sentiment = aligned_data['sentiment']
    returns = aligned_data['returns']
    
    # Correlation test
    corr_coef, corr_p = stats.pearsonr(sentiment, returns)
    
    # Linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(sentiment, returns)
    
    # Normality tests
    sentiment_normality = stats.shapiro(sentiment)[1]
    returns_normality = stats.shapiro(returns)[1]
    
    results = {
        'correlation_coefficient': corr_coef,
        'correlation_p_value': corr_p,
        'correlation_significant': corr_p < alpha,
        'regression_slope': slope,
        'regression_p_value': p_value,
        'regression_r_squared': r_value**2,
        'regression_significant': p_value < alpha,
        'sentiment_normality_p': sentiment_normality,
        'returns_normality_p': returns_normality,
        'sample_size': len(aligned_data)
    }
    
    logger.info(f"Performed significance tests on {len(aligned_data)} observations")
    return results
