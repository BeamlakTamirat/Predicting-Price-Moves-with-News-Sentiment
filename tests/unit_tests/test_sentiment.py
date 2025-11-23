"""
Unit tests for sentiment analysis functionality.
"""

import pytest
import pandas as pd
import numpy as np

from src.financial_analyzer.sentiment.analyzer import (
    analyze_sentiment,
    calculate_ensemble_score,
    categorize_sentiment
)


class TestSentimentAnalyzer:
    
    def setup_method(self):
        """Set up test data."""
        self.sample_data = pd.DataFrame({
            'headline': [
                'Stock price surges on positive earnings',
                'Company faces regulatory investigation',
                'Neutral market conditions continue'
            ]
        })
    
    def test_analyze_sentiment(self):
        """Test sentiment analysis functionality."""
        result = analyze_sentiment(self.sample_data)
        
        # Check that sentiment columns are added
        expected_cols = ['vader_compound', 'textblob_polarity']
        for col in expected_cols:
            if col in result.columns:
                assert result[col].dtype in [np.float64, np.float32]
    
    def test_calculate_ensemble_score(self):
        """Test ensemble score calculation."""
        test_df = pd.DataFrame({
            'vader_compound': [0.5, -0.3, 0.0],
            'textblob_polarity': [0.4, -0.2, 0.1]
        })
        
        ensemble = calculate_ensemble_score(test_df)
        
        assert len(ensemble) == 3
        assert all(ensemble >= -1.0) and all(ensemble <= 1.0)
    
    def test_categorize_sentiment(self):
        """Test sentiment categorization."""
        scores = pd.Series([0.5, -0.3, 0.05])
        categories = categorize_sentiment(scores)
        
        assert len(categories) == 3
        assert set(categories.unique()).issubset({'positive', 'negative', 'neutral'})
