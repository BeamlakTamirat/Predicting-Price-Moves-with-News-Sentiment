"""
Text processing utilities for cleaning and extracting features from news headlines.
"""

import pandas as pd
import numpy as np
import re
from typing import List, Optional
from ..logger_setup import setup_logger

logger = setup_logger(__name__)


def clean_headlines(
    df: pd.DataFrame,
    text_col: str = "headline",
    remove_urls: bool = True,
    remove_special_chars: bool = True,
    lowercase: bool = False
) -> pd.DataFrame:
    """
    Clean and preprocess news headlines.
    
    Args:
        df: DataFrame containing headlines
        text_col: Column name containing text to clean
        remove_urls: Whether to remove URLs
        remove_special_chars: Whether to remove special characters
        lowercase: Whether to convert to lowercase
        
    Returns:
        DataFrame with cleaned headlines
    """
    cleaned_df = df.copy()
    
    if text_col not in cleaned_df.columns:
        logger.warning(f"Column '{text_col}' not found")
        return cleaned_df
    
    # Convert to string and handle NaN values
    cleaned_df[text_col] = cleaned_df[text_col].astype(str).fillna("")
    
    # Remove URLs
    if remove_urls:
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        cleaned_df[text_col] = cleaned_df[text_col].str.replace(url_pattern, '', regex=True)
    
    # Remove special characters but keep basic punctuation
    if remove_special_chars:
        cleaned_df[text_col] = cleaned_df[text_col].str.replace(r'[^\w\s\.\,\!\?\-\$\%]', '', regex=True)
    
    # Remove extra whitespace
    cleaned_df[text_col] = cleaned_df[text_col].str.replace(r'\s+', ' ', regex=True).str.strip()
    
    # Convert to lowercase if requested
    if lowercase:
        cleaned_df[text_col] = cleaned_df[text_col].str.lower()
    
    logger.info(f"Cleaned {len(cleaned_df)} headlines")
    return cleaned_df


def extract_text_features(
    df: pd.DataFrame,
    text_col: str = "headline"
) -> pd.DataFrame:
    """
    Extract basic text features from headlines.
    
    Args:
        df: DataFrame containing headlines
        text_col: Column name containing text
        
    Returns:
        DataFrame with additional text feature columns
    """
    feature_df = df.copy()
    
    if text_col not in feature_df.columns:
        logger.warning(f"Column '{text_col}' not found")
        return feature_df
    
    # Ensure text column is string
    feature_df[text_col] = feature_df[text_col].astype(str).fillna("")
    
    # Character count
    feature_df['char_count'] = feature_df[text_col].str.len()
    
    # Word count
    feature_df['word_count'] = feature_df[text_col].str.split().str.len()
    
    # Sentence count (approximate)
    feature_df['sentence_count'] = feature_df[text_col].str.count(r'[.!?]+') + 1
    
    # Average word length
    feature_df['avg_word_length'] = feature_df[text_col].apply(
        lambda x: np.mean([len(word) for word in x.split()]) if x.split() else 0
    )
    
    # Count of uppercase words (potential emphasis)
    feature_df['uppercase_word_count'] = feature_df[text_col].apply(
        lambda x: sum(1 for word in x.split() if word.isupper() and len(word) > 1)
    )
    
    # Count of financial keywords
    financial_keywords = [
        'earnings', 'revenue', 'profit', 'loss', 'stock', 'shares', 'price',
        'target', 'upgrade', 'downgrade', 'buy', 'sell', 'hold', 'analyst',
        'forecast', 'guidance', 'dividend', 'merger', 'acquisition', 'ipo',
        'quarter', 'q1', 'q2', 'q3', 'q4', 'annual', 'growth', 'decline'
    ]
    
    feature_df['financial_keyword_count'] = feature_df[text_col].apply(
        lambda x: sum(1 for keyword in financial_keywords if keyword.lower() in x.lower())
    )
    
    # Exclamation and question marks (sentiment indicators)
    feature_df['exclamation_count'] = feature_df[text_col].str.count('!')
    feature_df['question_count'] = feature_df[text_col].str.count(r'\?')
    
    # Dollar signs and percentage signs
    feature_df['dollar_sign_count'] = feature_df[text_col].str.count(r'\$')
    feature_df['percent_sign_count'] = feature_df[text_col].str.count('%')
    
    logger.info(f"Extracted text features for {len(feature_df)} headlines")
    return feature_df


def extract_stock_mentions(
    df: pd.DataFrame,
    text_col: str = "headline",
    known_tickers: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Extract stock ticker mentions from headlines.
    
    Args:
        df: DataFrame containing headlines
        text_col: Column name containing text
        known_tickers: List of known stock tickers to search for
        
    Returns:
        DataFrame with stock mention features
    """
    ticker_df = df.copy()
    
    if text_col not in ticker_df.columns:
        logger.warning(f"Column '{text_col}' not found")
        return ticker_df
    
    # Default list of common tickers if none provided
    if known_tickers is None:
        known_tickers = [
            'AAPL', 'MSFT', 'GOOGL', 'GOOG', 'AMZN', 'TSLA', 'META', 'NVDA',
            'BRK.A', 'BRK.B', 'UNH', 'JNJ', 'JPM', 'V', 'PG', 'HD', 'MA',
            'BAC', 'ABBV', 'PFE', 'KO', 'AVGO', 'PEP', 'TMO', 'COST', 'DIS'
        ]
    
    # Convert to uppercase for matching
    known_tickers = [ticker.upper() for ticker in known_tickers]
    
    # Extract ticker mentions
    def find_tickers(text):
        """Find ticker symbols in text."""
        if pd.isna(text):
            return []
        
        # Look for patterns like $AAPL or AAPL
        ticker_pattern = r'\$?([A-Z]{1,5})\b'
        matches = re.findall(ticker_pattern, str(text).upper())
        
        # Filter to known tickers
        found_tickers = [ticker for ticker in matches if ticker in known_tickers]
        return found_tickers
    
    ticker_df['mentioned_tickers'] = ticker_df[text_col].apply(find_tickers)
    ticker_df['ticker_mention_count'] = ticker_df['mentioned_tickers'].apply(len)
    ticker_df['has_ticker_mention'] = ticker_df['ticker_mention_count'] > 0
    
    logger.info(f"Extracted ticker mentions for {len(ticker_df)} headlines")
    return ticker_df
