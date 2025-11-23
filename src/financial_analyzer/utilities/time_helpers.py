"""
Time and date manipulation utilities.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Optional
from ..logger_setup import setup_logger

logger = setup_logger(__name__)


def normalize_dates(
    dates: pd.Series,
    timezone: Optional[str] = None
) -> pd.Series:
    """
    Normalize dates to consistent format.
    
    Args:
        dates: Series of dates
        timezone: Target timezone
        
    Returns:
        Normalized date series
    """
    normalized = pd.to_datetime(dates, errors='coerce')
    
    if timezone:
        normalized = normalized.dt.tz_convert(timezone)
    
    return normalized.dt.normalize()


def get_trading_days(
    start_date: datetime,
    end_date: datetime,
    exclude_weekends: bool = True
) -> List[datetime]:
    """
    Generate list of trading days between dates.
    
    Args:
        start_date: Start date
        end_date: End date
        exclude_weekends: Whether to exclude weekends
        
    Returns:
        List of trading days
    """
    date_range = pd.date_range(start_date, end_date, freq='D')
    
    if exclude_weekends:
        # Exclude Saturday (5) and Sunday (6)
        trading_days = [d for d in date_range if d.weekday() < 5]
    else:
        trading_days = list(date_range)
    
    return trading_days
