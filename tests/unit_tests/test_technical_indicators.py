"""
Unit tests for technical indicators functionality.
"""

import pytest
import pandas as pd
import numpy as np

from src.financial_analyzer.indicators.technical_metrics import (
    calculate_moving_averages,
    calculate_rsi,
    calculate_macd,
    calculate_daily_returns
)


class TestTechnicalIndicators:
    
    def setup_method(self):
        """Set up test data."""
        dates = pd.date_range('2023-01-01', periods=50, freq='D')
        prices = 100 + np.cumsum(np.random.randn(50) * 0.5)
        
        self.sample_data = pd.DataFrame({
            'Date': dates,
            'Close': prices,
            'Volume': np.random.randint(1000000, 5000000, 50)
        })
    
    def test_calculate_moving_averages(self):
        """Test moving averages calculation."""
        result = calculate_moving_averages(self.sample_data)
        
        # Check that SMA and EMA columns are added
        assert 'SMA_5' in result.columns
        assert 'EMA_5' in result.columns
        assert 'SMA_20' in result.columns
        
        # Check that values are numeric
        assert result['SMA_5'].dtype in [np.float64, np.float32]
    
    def test_calculate_rsi(self):
        """Test RSI calculation."""
        result = calculate_rsi(self.sample_data)
        
        assert 'RSI' in result.columns
        
        # RSI should be between 0 and 100
        rsi_values = result['RSI'].dropna()
        assert all(rsi_values >= 0) and all(rsi_values <= 100)
    
    def test_calculate_macd(self):
        """Test MACD calculation."""
        result = calculate_macd(self.sample_data)
        
        expected_cols = ['MACD', 'MACD_Signal', 'MACD_Histogram']
        for col in expected_cols:
            assert col in result.columns
    
    def test_calculate_daily_returns(self):
        """Test daily returns calculation."""
        result = calculate_daily_returns(self.sample_data)
        
        assert 'Daily_Return' in result.columns
        assert 'Log_Return' in result.columns
        
        # Returns should be numeric
        assert result['Daily_Return'].dtype in [np.float64, np.float32]
