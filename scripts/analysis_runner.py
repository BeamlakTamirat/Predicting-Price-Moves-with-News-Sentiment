"""
Main analysis pipeline runner script.
"""

import sys
from pathlib import Path
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.financial_analyzer.data_processing import load_news_data, load_market_data
from src.financial_analyzer.sentiment import analyze_sentiment
from src.financial_analyzer.indicators import calculate_all_indicators
from src.financial_analyzer.statistics import calculate_sentiment_correlation
from src.financial_analyzer.logger_setup import setup_logger

logger = setup_logger(__name__)


def run_full_analysis():
    """Run the complete analysis pipeline."""
    logger.info("Starting full analysis pipeline...")
    
    try:
        # Load data
        news_df = load_news_data("data/newsData/raw_analyst_ratings.csv")
        
        # Analyze sentiment
        news_sentiment = analyze_sentiment(news_df)
        
        # Load market data
        market_files = [
            "data/yfinance_data/Data/AAPL.csv",
            "data/yfinance_data/Data/MSFT.csv",
            "data/yfinance_data/Data/GOOGL.csv"
        ]
        
        for file_path in market_files:
            if Path(file_path).exists():
                market_df = pd.read_csv(file_path)
                market_indicators = calculate_all_indicators(market_df)
                logger.info(f"Processed {file_path}")
        
        logger.info("Analysis pipeline completed successfully")
        
    except Exception as e:
        logger.error(f"Analysis pipeline failed: {e}")


if __name__ == "__main__":
    run_full_analysis()
