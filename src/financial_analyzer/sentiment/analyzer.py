"""
Sentiment analysis implementation using VADER and TextBlob.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Union
from ..logger_setup import setup_logger

logger = setup_logger(__name__)


def _get_vader_analyzer():
    """Lazy import and initialize VADER sentiment analyzer."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except ImportError:
        logger.error("VADER not available. Install: pip install vaderSentiment")
        raise


def _get_textblob():
    """Lazy import TextBlob."""
    try:
        from textblob import TextBlob
        return TextBlob
    except ImportError:
        logger.error("TextBlob not available. Install: pip install textblob")
        raise


def analyze_vader_sentiment(text: str) -> Dict[str, float]:
    """
    Analyze sentiment using VADER.
    
    Args:
        text: Input text to analyze
        
    Returns:
        Dictionary with VADER sentiment scores
    """
    analyzer = _get_vader_analyzer()
    scores = analyzer.polarity_scores(text)
    return {
        'vader_negative': scores['neg'],
        'vader_neutral': scores['neu'], 
        'vader_positive': scores['pos'],
        'vader_compound': scores['compound']
    }


def analyze_textblob_sentiment(text: str) -> Dict[str, float]:
    """
    Analyze sentiment using TextBlob.
    
    Args:
        text: Input text to analyze
        
    Returns:
        Dictionary with TextBlob sentiment scores
    """
    TextBlob = _get_textblob()
    blob = TextBlob(text)
    return {
        'textblob_polarity': blob.sentiment.polarity,
        'textblob_subjectivity': blob.sentiment.subjectivity
    }


def analyze_sentiment(
    df: pd.DataFrame,
    text_col: str = "headline",
    include_vader: bool = True,
    include_textblob: bool = True
) -> pd.DataFrame:
    """
    Analyze sentiment for all texts in DataFrame.
    
    Args:
        df: DataFrame containing text data
        text_col: Column name containing text to analyze
        include_vader: Whether to include VADER analysis
        include_textblob: Whether to include TextBlob analysis
        
    Returns:
        DataFrame with sentiment scores added
    """
    result_df = df.copy()
    
    if text_col not in result_df.columns:
        logger.error(f"Column '{text_col}' not found in DataFrame")
        return result_df
    
    # Ensure text column is string and handle NaN
    result_df[text_col] = result_df[text_col].astype(str).fillna("")
    
    logger.info(f"Analyzing sentiment for {len(result_df)} texts")
    
    if include_vader:
        try:
            vader_scores = result_df[text_col].apply(analyze_vader_sentiment)
            vader_df = pd.json_normalize(vader_scores)
            vader_df.index = result_df.index
            result_df = pd.concat([result_df, vader_df], axis=1)
        except Exception as e:
            logger.error(f"VADER analysis failed: {e}")
    
    if include_textblob:
        try:
            textblob_scores = result_df[text_col].apply(analyze_textblob_sentiment)
            textblob_df = pd.json_normalize(textblob_scores)
            textblob_df.index = result_df.index
            result_df = pd.concat([result_df, textblob_df], axis=1)
        except Exception as e:
            logger.error(f"TextBlob analysis failed: {e}")
    
    logger.info("Sentiment analysis completed")
    return result_df


def calculate_ensemble_score(
    df: pd.DataFrame,
    vader_weight: float = 0.7,
    textblob_weight: float = 0.3,
    vader_col: str = "vader_compound",
    textblob_col: str = "textblob_polarity"
) -> pd.Series:
    """
    Calculate ensemble sentiment score combining VADER and TextBlob.
    
    Args:
        df: DataFrame with sentiment scores
        vader_weight: Weight for VADER score
        textblob_weight: Weight for TextBlob score
        vader_col: Column name for VADER compound score
        textblob_col: Column name for TextBlob polarity score
        
    Returns:
        Series with ensemble sentiment scores
    """
    # Get scores, default to 0 if column missing
    vader_scores = df.get(vader_col, pd.Series(0.0, index=df.index))
    textblob_scores = df.get(textblob_col, pd.Series(0.0, index=df.index))
    
    # Calculate weighted ensemble
    ensemble = (vader_weight * vader_scores + textblob_weight * textblob_scores)
    
    # Clip to [-1, 1] range
    ensemble = ensemble.clip(-1.0, 1.0)
    
    return ensemble


def categorize_sentiment(
    scores: Union[pd.Series, np.ndarray],
    positive_threshold: float = 0.1,
    negative_threshold: float = -0.1
) -> pd.Series:
    """
    Categorize sentiment scores into positive, negative, neutral.
    
    Args:
        scores: Sentiment scores
        positive_threshold: Threshold for positive sentiment
        negative_threshold: Threshold for negative sentiment
        
    Returns:
        Series with sentiment categories
    """
    if isinstance(scores, np.ndarray):
        scores = pd.Series(scores)
    
    categories = pd.Series('neutral', index=scores.index)
    categories[scores >= positive_threshold] = 'positive'
    categories[scores <= negative_threshold] = 'negative'
    
    return categories


def get_sentiment_summary(df: pd.DataFrame, score_col: str = "sentiment_score") -> Dict:
    """
    Generate summary statistics for sentiment scores.
    
    Args:
        df: DataFrame with sentiment scores
        score_col: Column name containing sentiment scores
        
    Returns:
        Dictionary with sentiment summary statistics
    """
    if score_col not in df.columns:
        logger.warning(f"Column '{score_col}' not found")
        return {}
    
    scores = df[score_col].dropna()
    
    summary = {
        'count': len(scores),
        'mean': scores.mean(),
        'median': scores.median(),
        'std': scores.std(),
        'min': scores.min(),
        'max': scores.max(),
        'positive_count': (scores > 0.1).sum(),
        'negative_count': (scores < -0.1).sum(),
        'neutral_count': ((scores >= -0.1) & (scores <= 0.1)).sum()
    }
    
    return summary
