"""Load the training inputs from a pinned F1DB release and local experience data."""

import sqlite3
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from loguru import logger


F1DB_VERSION = 'v2026.23.0'
F1DB_URL = (
    'https://github.com/f1db/f1db/releases/download/'
    f'{F1DB_VERSION}/f1db-sqlite.zip'
)


def _download_database(database: Path) -> None:
    logger.info('Downloading F1DB {}', F1DB_VERSION)
    database.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(F1DB_URL, timeout=60) as response:
        archive = BytesIO(response.read())

    with (
        TemporaryDirectory(dir=database.parent) as directory,
        ZipFile(archive) as release,
    ):
        extracted = release.extract('f1db.db', directory)
        Path(extracted).replace(database)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load race results and the local pre-F1 experience data."""

    logger.info('Loading raw data')

    raw_dir = Path(__file__).resolve().parents[1] / 'raw'
    database = Path.home() / '.cache' / 'f1_rating_model' / F1DB_VERSION / 'f1db.db'
    if not database.exists():
        _download_database(database)

    database_uri = f'{database.as_uri()}?mode=ro'
    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        results = pd.read_sql_query(
            """
            SELECT race.year, race.round, race.date, grand_prix.full_name AS race_name,
                   driver.first_name || ' ' || driver.last_name AS driver_name,
                   driver.date_of_birth AS dob,
                   race.year || ' ' || constructor.name AS constructor_year,
                   result.position_display_order AS positionOrder,
                   CASE
                       WHEN result.reason_retired IS NOT NULL THEN result.reason_retired
                       WHEN result.position_number IS NOT NULL THEN 'Finished'
                       ELSE result.position_text
                   END AS status,
                   COALESCE(result.laps, 0) AS laps
            FROM race_result AS result
            JOIN race ON result.race_id = race.id
            JOIN grand_prix ON race.grand_prix_id = grand_prix.id
            JOIN driver ON result.driver_id = driver.id
            JOIN constructor ON result.constructor_id = constructor.id
            WHERE grand_prix.full_name != 'Indianapolis 500'
            """,
            connection,
        )

    pre_f1_yoe = pd.read_csv(raw_dir / 'pre_f1_yoe.csv')
    return results, pre_f1_yoe
