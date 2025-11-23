"""
Financial Analyzer Package - Core modules for sentiment analysis and market correlation
"""

__version__ = "1.0.0"

# Core modules
from . import configuration
from . import logger_setup

# Sub-packages
from . import data_processing
from . import indicators
from . import sentiment
from . import statistics
from . import visualization
from . import utilities

__all__ = [
    "configuration",
    "logger_setup", 
    "data_processing",
    "indicators",
    "sentiment",
    "statistics",
    "visualization",
    "utilities",
]
