"""
Unit tests for data loading functionality.
"""

import pytest
import pandas as pd
from pathlib import Path
import tempfile
import os

from src.financial_analyzer.data_processing.data_loader import (
    load_news_data, 
    load_market_data, 
    validate_data_quality
)


class TestDataLoader:
    
    def setup_method(self):
        """Set up test data."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create sample news data
        self.sample_news = pd.DataFrame({
            'headline': ['Stock rises on earnings', 'Company announces merger'],
            'publisher': ['Reuters', 'Bloomberg'],
            'date': ['2023-01-01 10:00:00', '2023-01-02 14:30:00'],
            'stock': ['AAPL', 'MSFT']
        })
        
        # Create sample market data
        self.sample_market = pd.DataFrame({
            'Date': ['2023-01-01', '2023-01-02'],
            'Open': [100.0, 101.0],
            'High': [105.0, 106.0],
            'Low': [99.0, 100.0],
            'Close': [104.0, 105.0],
            'Volume': [1000000, 1200000]
        })
    
    def test_load_news_data_success(self):
        """Test successful news data loading."""
        # Save sample data to temp file
        news_file = Path(self.temp_dir) / "news.csv"
        self.sample_news.to_csv(news_file, index=False)
        
        # Load data
        result = load_news_data(news_file)
        
        assert len(result) == 2
        assert 'headline' in result.columns
        assert 'date' in result.columns
    
    def test_load_market_data_success(self):
        """Test successful market data loading."""
        # Save sample data to temp file
        market_file = Path(self.temp_dir) / "market.csv"
        self.sample_market.to_csv(market_file, index=False)
        
        # Load data
        result = load_market_data(market_file)
        
        assert len(result) == 2
        assert 'Close' in result.columns
        assert 'Volume' in result.columns
    
    def test_validate_data_quality(self):
        """Test data quality validation."""
        result = validate_data_quality(self.sample_news, "news")
        
        assert 'total_rows' in result
        assert result['total_rows'] == 2
        assert 'missing_values' in result
