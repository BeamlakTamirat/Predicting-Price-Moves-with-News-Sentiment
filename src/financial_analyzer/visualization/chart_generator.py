"""
Chart generation utilities for financial data visualization.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional, List, Tuple
from ..logger_setup import setup_logger

logger = setup_logger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def create_sentiment_plots(
    df: pd.DataFrame,
    sentiment_col: str = "sentiment_score",
    date_col: str = "date",
    figsize: Tuple[int, int] = (15, 10)
) -> plt.Figure:
    """Create comprehensive sentiment analysis plots."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Sentiment Analysis Overview', fontsize=16, fontweight='bold')
    
    # Sentiment distribution
    axes[0, 0].hist(df[sentiment_col].dropna(), bins=50, alpha=0.7, color='skyblue')
    axes[0, 0].set_title('Sentiment Score Distribution')
    axes[0, 0].set_xlabel('Sentiment Score')
    axes[0, 0].set_ylabel('Frequency')
    
    # Sentiment over time
    if date_col in df.columns:
        daily_sentiment = df.groupby(df[date_col].dt.date)[sentiment_col].mean()
        axes[0, 1].plot(daily_sentiment.index, daily_sentiment.values, color='green')
        axes[0, 1].set_title('Average Daily Sentiment')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Average Sentiment')
        axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Sentiment categories
    categories = pd.cut(df[sentiment_col], bins=[-1, -0.1, 0.1, 1], labels=['Negative', 'Neutral', 'Positive'])
    category_counts = categories.value_counts()
    axes[1, 0].pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%')
    axes[1, 0].set_title('Sentiment Categories')
    
    # Box plot by sentiment
    axes[1, 1].boxplot([df[df[sentiment_col] < -0.1][sentiment_col].dropna(),
                       df[(df[sentiment_col] >= -0.1) & (df[sentiment_col] <= 0.1)][sentiment_col].dropna(),
                       df[df[sentiment_col] > 0.1][sentiment_col].dropna()],
                      labels=['Negative', 'Neutral', 'Positive'])
    axes[1, 1].set_title('Sentiment Distribution by Category')
    axes[1, 1].set_ylabel('Sentiment Score')
    
    plt.tight_layout()
    return fig


def create_correlation_plots(
    sentiment_data: pd.Series,
    returns_data: pd.Series,
    figsize: Tuple[int, int] = (12, 8)
) -> plt.Figure:
    """Create correlation analysis plots."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Sentiment-Returns Correlation Analysis', fontsize=16, fontweight='bold')
    
    # Scatter plot
    axes[0, 0].scatter(sentiment_data, returns_data, alpha=0.6, color='blue')
    axes[0, 0].set_xlabel('Sentiment Score')
    axes[0, 0].set_ylabel('Daily Returns')
    axes[0, 0].set_title('Sentiment vs Returns Scatter Plot')
    
    # Add trend line
    z = np.polyfit(sentiment_data.dropna(), returns_data.dropna(), 1)
    p = np.poly1d(z)
    axes[0, 0].plot(sentiment_data, p(sentiment_data), "r--", alpha=0.8)
    
    # Correlation heatmap
    corr_matrix = pd.DataFrame({'Sentiment': sentiment_data, 'Returns': returns_data}).corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0, 1])
    axes[0, 1].set_title('Correlation Matrix')
    
    # Rolling correlation
    rolling_corr = sentiment_data.rolling(30).corr(returns_data)
    axes[1, 0].plot(rolling_corr.index, rolling_corr.values, color='purple')
    axes[1, 0].set_title('30-Day Rolling Correlation')
    axes[1, 0].set_xlabel('Date')
    axes[1, 0].set_ylabel('Correlation')
    
    # Residuals plot
    from scipy import stats
    slope, intercept, r_value, p_value, std_err = stats.linregress(sentiment_data.dropna(), returns_data.dropna())
    predicted = slope * sentiment_data + intercept
    residuals = returns_data - predicted
    axes[1, 1].scatter(predicted, residuals, alpha=0.6, color='red')
    axes[1, 1].axhline(y=0, color='black', linestyle='--')
    axes[1, 1].set_xlabel('Predicted Returns')
    axes[1, 1].set_ylabel('Residuals')
    axes[1, 1].set_title('Residuals Plot')
    
    plt.tight_layout()
    return fig


def create_technical_plots(
    df: pd.DataFrame,
    price_col: str = "Close",
    volume_col: str = "Volume",
    figsize: Tuple[int, int] = (15, 12)
) -> plt.Figure:
    """Create technical analysis plots."""
    fig, axes = plt.subplots(3, 2, figsize=figsize)
    fig.suptitle('Technical Analysis Dashboard', fontsize=16, fontweight='bold')
    
    # Price and moving averages
    axes[0, 0].plot(df.index, df[price_col], label='Price', linewidth=1)
    if 'SMA_20' in df.columns:
        axes[0, 0].plot(df.index, df['SMA_20'], label='SMA 20', alpha=0.8)
    if 'EMA_20' in df.columns:
        axes[0, 0].plot(df.index, df['EMA_20'], label='EMA 20', alpha=0.8)
    axes[0, 0].set_title('Price and Moving Averages')
    axes[0, 0].legend()
    
    # RSI
    if 'RSI' in df.columns:
        axes[0, 1].plot(df.index, df['RSI'], color='orange')
        axes[0, 1].axhline(y=70, color='r', linestyle='--', alpha=0.7)
        axes[0, 1].axhline(y=30, color='g', linestyle='--', alpha=0.7)
        axes[0, 1].set_title('RSI (Relative Strength Index)')
        axes[0, 1].set_ylabel('RSI')
    
    # MACD
    if 'MACD' in df.columns:
        axes[1, 0].plot(df.index, df['MACD'], label='MACD', color='blue')
        if 'MACD_Signal' in df.columns:
            axes[1, 0].plot(df.index, df['MACD_Signal'], label='Signal', color='red')
        if 'MACD_Histogram' in df.columns:
            axes[1, 0].bar(df.index, df['MACD_Histogram'], alpha=0.3, color='gray')
        axes[1, 0].set_title('MACD')
        axes[1, 0].legend()
    
    # Volume
    if volume_col in df.columns:
        axes[1, 1].bar(df.index, df[volume_col], alpha=0.7, color='lightblue')
        axes[1, 1].set_title('Trading Volume')
        axes[1, 1].set_ylabel('Volume')
    
    # Bollinger Bands
    if all(col in df.columns for col in ['BB_Upper', 'BB_Lower', 'BB_Middle']):
        axes[2, 0].plot(df.index, df[price_col], label='Price', color='black')
        axes[2, 0].plot(df.index, df['BB_Upper'], label='Upper Band', color='red', alpha=0.7)
        axes[2, 0].plot(df.index, df['BB_Lower'], label='Lower Band', color='green', alpha=0.7)
        axes[2, 0].plot(df.index, df['BB_Middle'], label='Middle Band', color='blue', alpha=0.7)
        axes[2, 0].fill_between(df.index, df['BB_Upper'], df['BB_Lower'], alpha=0.1)
        axes[2, 0].set_title('Bollinger Bands')
        axes[2, 0].legend()
    
    # Daily Returns
    if 'Daily_Return' in df.columns:
        axes[2, 1].plot(df.index, df['Daily_Return'], color='purple', alpha=0.7)
        axes[2, 1].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[2, 1].set_title('Daily Returns')
        axes[2, 1].set_ylabel('Return (%)')
    
    plt.tight_layout()
    return fig
