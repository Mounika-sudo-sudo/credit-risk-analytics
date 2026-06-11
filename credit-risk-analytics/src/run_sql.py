"""Load the portfolio into SQLite and run sql/queries.sql, printing results."""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "loan_portfolio.csv"
SQL = ROOT / "sql" / "queries.sql"


def main() -> None:
    if not DATA.exists():
        raise SystemExit("Run `python src/generate_data.py` first.")

    conn = sqlite3.connect(":memory:")
    pd.read_csv(DATA).to_sql("loans", conn, index=False)

    queries = [q.strip() for q in SQL.read_text().split(";") if q.strip()
               and not q.strip().startswith("--") or "SELECT" in q.upper()]
    # keep statements that actually contain a SELECT
    queries = [q for q in (s.strip() for s in SQL.read_text().split(";")) if "SELECT" in q.upper()]

    for i, q in enumerate(queries, 1):
        title = next((line.strip("- ").strip() for line in q.splitlines()
                      if line.strip().startswith("--")), f"Query {i}")
        print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
        print(pd.read_sql_query(q, conn).to_string(index=False))

    conn.close()


if __name__ == "__main__":
    main()
