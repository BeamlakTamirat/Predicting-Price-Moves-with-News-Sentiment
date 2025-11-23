"""
File I/O operations for saving and loading analysis results.
"""

import pandas as pd
import pickle
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union
from ..logger_setup import setup_logger
from ..configuration import PROCESSED_DATA_DIR

logger = setup_logger(__name__)


def save_results(
    data: Any,
    filename: str,
    file_format: str = "csv",
    output_dir: Optional[Path] = None
) -> bool:
    """
    Save analysis results to file.
    
    Args:
        data: Data to save
        filename: Output filename
        file_format: Format (csv, json, pickle)
        output_dir: Output directory
        
    Returns:
        Success status
    """
    if output_dir is None:
        output_dir = PROCESSED_DATA_DIR
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = output_dir / filename
    
    try:
        if file_format.lower() == "csv" and isinstance(data, pd.DataFrame):
            data.to_csv(filepath, index=False)
        elif file_format.lower() == "json":
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2, default=str)
        elif file_format.lower() == "pickle":
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
        else:
            logger.error(f"Unsupported format: {file_format}")
            return False
            
        logger.info(f"Saved results to {filepath}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to save {filename}: {e}")
        return False


def load_data_files(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load all CSV files from data directory."""
    data_files = {}
    
    for csv_file in data_dir.glob("*.csv"):
        try:
            df = pd.read_csv(csv_file)
            data_files[csv_file.stem] = df
            logger.info(f"Loaded {csv_file.name}: {len(df)} rows")
        except Exception as e:
            logger.error(f"Failed to load {csv_file.name}: {e}")
    
    return data_files
