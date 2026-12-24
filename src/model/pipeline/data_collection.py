"""
This module loads the data from locally saved .csv files that contains all
Formula 1 information from 1950 to now.
"""

from pathlib import Path

import pandas as pd
from loguru import logger


def load_data() -> tuple[pd.DataFrame, ...]:

    """
    Reads the six CSV files that will be used to form the dataset for the
    machine learning model.
    """

    logger.info('Loading raw data')

    raw_dir = Path(__file__).resolve().parents[1] / 'raw'
    results = pd.read_csv(raw_dir / 'results.csv')
    races = pd.read_csv(raw_dir / 'races.csv')
    drivers = pd.read_csv(raw_dir / 'drivers.csv')
    constructors = pd.read_csv(raw_dir / 'constructors.csv')
    status = pd.read_csv(raw_dir / 'status.csv')
    pre_f1_yoe = pd.read_csv(raw_dir / 'pre_f1_yoe.csv')

    return results, races, drivers, constructors, status, pre_f1_yoe
