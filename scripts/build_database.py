"""Build data/database.db from the Excel workbooks in data/raw/.

Every sheet becomes one table named ``<file>_<sheet>`` (Excel's " (2)" copy suffix is dropped);
existing tables are replaced.

    python -m pip install -e ".[scripts]"
    python scripts/build_database.py
"""
import re
import sqlite3
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "database.db"

warnings.filterwarnings("ignore", message="Cannot parse header or footer", module="openpyxl")


def table_name(workbook: Path, sheet_name: str) -> str:
    sheet_name = re.sub(r"\s*\(\d+\)$", "", sheet_name)   # "TransactionHistory (2)" -> "TransactionHistory"
    return f"{workbook.stem}_{sheet_name}".replace(" ", "_")


def main() -> None:
    workbooks = sorted(RAW_DIR.glob("*.xlsx"))
    if not workbooks:
        raise SystemExit(f"No .xlsx files found in {RAW_DIR}")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        for workbook in workbooks:
            for sheet_name, frame in pd.read_excel(workbook, sheet_name=None).items():
                name = table_name(workbook, sheet_name)
                frame.to_sql(name, conn, if_exists="replace", index=False)
                print(f"Imported {name}: {len(frame)} rows")
    print(f"\nDatabase created: {DB_PATH}")


if __name__ == "__main__":
    main()
