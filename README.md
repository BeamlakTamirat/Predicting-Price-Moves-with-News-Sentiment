# Financial News Sentiment Analysis — Week 1 Project

Exploring the relationship between financial news sentiment and stock market movements to deliver strategic insights for Nova Financial Solutions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Business Context](#business-context)
- [Dataset Information](#dataset-information)
- [Project Structure](#project-structure)
- [Installation Guide](#installation-guide)
- [Implementation Progress](#implementation-progress)
- [Technology Stack](#technology-stack)
- [Key Findings](#key-findings)

---

## Project Overview

This comprehensive analysis project encompasses:

- In-depth Exploratory Data Analysis (EDA) of financial news content, publishers, and temporal patterns
- Advanced sentiment analysis of news headlines using multiple NLP approaches
- Technical indicator calculations leveraging TA-Lib and PyNance libraries
- Statistical correlation analysis between news sentiment and stock price fluctuations
- Professional development workflow utilizing Git branching and continuous integration

---

## Business Context

Nova Financial Solutions seeks to enhance its predictive analytics capabilities by integrating qualitative news sentiment with quantitative market data.

**Core Objectives:**
- Quantify sentiment patterns in financial news coverage
- Establish correlations between sentiment metrics and stock performance
- Generate actionable insights for investment decision-making strategies

---

## Dataset Information

**Financial News and Stock Price Integration Dataset (FNSPID)**:

| Field     | Description                        |
| --------- | ---------------------------------- |
| headline  | Article headline text              |
| url       | Direct link to source article      |
| publisher | News source or organization        |
| date      | Publication timestamp (UTC-4 zone) |
| stock     | Stock ticker identifier            |

**Market Data Components**:
- OHLC (Open, High, Low, Close) pricing
- Trading volume metrics
- Calculated daily return percentages

---

## Project Structure

```text
financial-news-sentiment-analysis/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Continuous integration pipeline
├── docs/                          # Documentation and reports
│   └── project_overview.md
├── notebooks/                     # Jupyter analysis notebooks
│   ├── news_eda.ipynb
│   ├── market_analysis.ipynb
│   └── sentiment_correlation.ipynb
├── src/                           # Core Python package
│   └── financial_analyzer/        # Main package directory
│       ├── __init__.py
│       ├── configuration.py       # Settings and constants
│       ├── logger_setup.py        # Logging configuration
│       ├── data_processing/       # Data ingestion and transformation
│       │   ├── __init__.py
│       │   ├── data_loader.py     # File loading utilities
│       │   ├── date_alignment.py  # Trading day synchronization
│       │   └── text_processor.py  # Text cleaning and preprocessing
│       ├── indicators/            # Technical analysis features
│       │   ├── __init__.py
│       │   ├── technical_metrics.py # TA-Lib wrapper functions
│       │   └── sentiment_metrics.py # Sentiment feature engineering
│       ├── sentiment/             # NLP and sentiment analysis
│       │   ├── __init__.py
│       │   ├── analyzer.py        # Sentiment scoring algorithms
│       │   └── topic_extraction.py # Topic modeling utilities
│       ├── statistics/            # Statistical analysis modules
│       │   ├── __init__.py
│       │   ├── correlations.py    # Correlation and lag analysis
│       │   └── statistical_tests.py # Hypothesis testing helpers
│       ├── visualization/         # Plotting and dashboard components
│       │   ├── __init__.py
│       │   ├── chart_generator.py # Reusable plotting functions
│       │   └── interactive_dash.py # Dashboard interfaces
│       └── utilities/             # Helper functions
│           ├── __init__.py
│           ├── file_operations.py # I/O utilities
│           └── time_helpers.py    # Date/time manipulation
├── scripts/                       # Execution and automation scripts
│   ├── data_download.py
│   ├── training_pipeline.py
│   └── analysis_runner.py
├── tests/                         # Testing framework
│   ├── unit_tests/
│   │   ├── test_data_loader.py
│   │   ├── test_sentiment.py
│   │   └── test_technical_indicators.py
│   └── integration_tests/
│       └── test_full_pipeline.py
├── data/                          # Sample and processed data
│   ├── samples/
│   └── processed/
├── config/                        # Configuration files
│   └── analysis_config.yaml
├── requirements.txt
├── setup.py
├── README.md
└── .gitignore
```

## Installation Guide

### Repository Setup:

```bash
git clone https://github.com/<your-username>/financial-news-sentiment-analysis.git
cd financial-news-sentiment-analysis
```

### Environment Configuration:

```bash
python -m venv venv
# Windows activation
venv\Scripts\activate
# Linux/Mac activation
source venv/bin/activate
```

### Dependency Installation:

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Notebook Launch:

```bash
jupyter notebook
```

## Implementation Progress

### Task 1: Development Environment & EDA

- ✅ Repository initialization with proper branching strategy
- ✅ Python environment configuration and dependency management
- ✅ Comprehensive Exploratory Data Analysis of news data, publisher patterns, and temporal distributions

### Task 2: Market Analysis & Technical Indicators

- ✅ Stock market data preprocessing and validation
- ✅ Technical indicator computation (Moving Averages, RSI, MACD)
- ✅ Market trend visualization and volume analysis

### Task 3: Sentiment Analysis & Market Correlation

- ✅ Multi-algorithm sentiment scoring of news headlines
- ✅ Daily stock return calculation and normalization
- ✅ Pearson correlation analysis with lag considerations
- ✅ Statistical significance testing and visualization

---

## Technology Stack

- **Core**: Python 3.x
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Financial Analysis**: TA-Lib, PyNance
- **NLP & Sentiment**: NLTK, TextBlob, VADER
- **Development**: Jupyter Notebook, Git, GitHub Actions
- **Testing**: Pytest, Coverage

---

## Key Findings

- **Sentiment Impact**: Negative sentiment in financial news demonstrates measurable correlation with short-term price volatility
- **Publisher Bias**: Distinct sentiment patterns emerge across different news sources and publishers
- **Predictive Enhancement**: Combining sentiment metrics with traditional technical indicators improves forecasting accuracy
- **Temporal Patterns**: News publication frequency aligns with significant market events and trading sessions
