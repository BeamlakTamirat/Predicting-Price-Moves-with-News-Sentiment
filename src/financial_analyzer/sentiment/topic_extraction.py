"""
Topic modeling and keyword extraction for financial news.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import Counter
from ..logger_setup import setup_logger

logger = setup_logger(__name__)


def get_keyword_frequency(
    df: pd.DataFrame,
    text_col: str = "headline",
    top_n: int = 20,
    min_word_length: int = 3
) -> pd.DataFrame:
    """
    Extract most frequent keywords from text data.
    
    Args:
        df: DataFrame containing text data
        text_col: Column name containing text
        top_n: Number of top keywords to return
        min_word_length: Minimum word length to consider
        
    Returns:
        DataFrame with keywords and frequencies
    """
    if text_col not in df.columns:
        logger.warning(f"Column '{text_col}' not found")
        return pd.DataFrame()
    
    # Common stop words for financial news
    stop_words = {
        'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
        'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before',
        'after', 'above', 'below', 'between', 'among', 'is', 'are', 'was',
        'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does',
        'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must',
        'can', 'shall', 'a', 'an', 'this', 'that', 'these', 'those'
    }
    
    # Extract all words
    all_words = []
    for text in df[text_col].dropna():
        words = str(text).lower().split()
        # Filter words
        filtered_words = [
            word.strip('.,!?";()[]{}') for word in words
            if len(word.strip('.,!?";()[]{}')) >= min_word_length
            and word.lower().strip('.,!?";()[]{}') not in stop_words
            and word.isalpha()
        ]
        all_words.extend(filtered_words)
    
    # Count frequencies
    word_counts = Counter(all_words)
    top_words = word_counts.most_common(top_n)
    
    # Create DataFrame
    keywords_df = pd.DataFrame(top_words, columns=['keyword', 'frequency'])
    
    logger.info(f"Extracted {len(keywords_df)} top keywords")
    return keywords_df


def extract_topics(
    df: pd.DataFrame,
    text_col: str = "headline",
    n_topics: int = 5,
    n_words_per_topic: int = 10
) -> Dict[str, List[str]]:
    """
    Extract topics using simple TF-IDF and clustering approach.
    
    Args:
        df: DataFrame containing text data
        text_col: Column name containing text
        n_topics: Number of topics to extract
        n_words_per_topic: Number of words per topic
        
    Returns:
        Dictionary mapping topic names to word lists
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import LatentDirichletAllocation
    except ImportError:
        logger.error("scikit-learn not available for topic modeling")
        return {}
    
    if text_col not in df.columns:
        logger.warning(f"Column '{text_col}' not found")
        return {}
    
    # Prepare text data
    texts = df[text_col].dropna().astype(str).tolist()
    
    if len(texts) < n_topics:
        logger.warning(f"Not enough texts ({len(texts)}) for {n_topics} topics")
        return {}
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(
        max_features=1000,
        stop_words='english',
        min_df=2,
        max_df=0.8,
        ngram_range=(1, 2)
    )
    
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
    except Exception as e:
        logger.error(f"TF-IDF vectorization failed: {e}")
        return {}
    
    # LDA Topic Modeling
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=100
    )
    
    try:
        lda.fit(tfidf_matrix)
    except Exception as e:
        logger.error(f"LDA fitting failed: {e}")
        return {}
    
    # Extract topics
    topics = {}
    for topic_idx, topic in enumerate(lda.components_):
        top_words_idx = topic.argsort()[-n_words_per_topic:][::-1]
        top_words = [feature_names[i] for i in top_words_idx]
        topics[f"Topic_{topic_idx + 1}"] = top_words
    
    logger.info(f"Extracted {len(topics)} topics")
    return topics


def analyze_financial_themes(
    df: pd.DataFrame,
    text_col: str = "headline"
) -> Dict[str, int]:
    """
    Analyze common financial themes in the text data.
    
    Args:
        df: DataFrame containing text data
        text_col: Column name containing text
        
    Returns:
        Dictionary with theme counts
    """
    if text_col not in df.columns:
        logger.warning(f"Column '{text_col}' not found")
        return {}
    
    # Define financial theme keywords
    themes = {
        'earnings': ['earnings', 'profit', 'revenue', 'income', 'eps'],
        'market_movement': ['surge', 'jump', 'rise', 'fall', 'drop', 'decline', 'gain', 'loss'],
        'analyst_action': ['upgrade', 'downgrade', 'target', 'rating', 'analyst', 'recommendation'],
        'corporate_action': ['merger', 'acquisition', 'buyback', 'dividend', 'split', 'ipo'],
        'guidance': ['guidance', 'forecast', 'outlook', 'expects', 'projects'],
        'regulatory': ['fda', 'sec', 'regulation', 'approval', 'investigation'],
        'technology': ['ai', 'artificial intelligence', 'tech', 'innovation', 'digital'],
        'financial_health': ['debt', 'cash', 'balance sheet', 'liquidity', 'bankruptcy']
    }
    
    theme_counts = {}
    
    for theme_name, keywords in themes.items():
        count = 0
        for text in df[text_col].dropna():
            text_lower = str(text).lower()
            if any(keyword in text_lower for keyword in keywords):
                count += 1
        theme_counts[theme_name] = count
    
    logger.info(f"Analyzed financial themes for {len(df)} texts")
    return theme_counts


def extract_sentiment_keywords(
    df: pd.DataFrame,
    text_col: str = "headline",
    sentiment_col: str = "sentiment_score"
) -> Dict[str, List[Tuple[str, float]]]:
    """
    Extract keywords associated with positive and negative sentiment.
    
    Args:
        df: DataFrame with text and sentiment data
        text_col: Column name containing text
        sentiment_col: Column name containing sentiment scores
        
    Returns:
        Dictionary with positive and negative keywords
    """
    if text_col not in df.columns or sentiment_col not in df.columns:
        logger.warning("Required columns not found")
        return {'positive': [], 'negative': []}
    
    # Split data by sentiment
    positive_texts = df[df[sentiment_col] > 0.1][text_col].dropna()
    negative_texts = df[df[sentiment_col] < -0.1][text_col].dropna()
    
    def get_word_sentiment_association(texts, sentiment_type):
        """Get words strongly associated with sentiment type."""
        word_counts = Counter()
        for text in texts:
            words = str(text).lower().split()
            word_counts.update(words)
        
        # Get top words
        top_words = word_counts.most_common(20)
        return [(word, count) for word, count in top_words if len(word) > 3]
    
    result = {
        'positive': get_word_sentiment_association(positive_texts, 'positive'),
        'negative': get_word_sentiment_association(negative_texts, 'negative')
    }
    
    logger.info("Extracted sentiment-associated keywords")
    return result
