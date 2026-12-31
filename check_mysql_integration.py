"""Read-only MySQL integration checker for the Crop Production project.

Run in the extracted project root. No credentials are stored in this script.
Use --connection-only to check login before the project database is created.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from getpass import getpass
import os
from pathlib import Path
import sys
from typing import Any, cast

BASE_DIR = Path(__file__).resolve().parent
HOST = "localhost"
PORT = 3306
DATABASE = "crop_production_db"
TABLE = "crop_production"
REQUIRED_COLUMNS = [
    "area",
    "item",
    "year",
    "area_harvested",
    "yield",
    "production",
    "productivity_ratio",
]
REPORT = BASE_DIR / "outputs" / "mysql_integration_check.txt"


class CheckReport:
    """Display and retain diagnostic results, never the submitted password."""

    # Start a fresh report with empty messages and zero pass/fail counts.
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.passed = 0
        self.failed = 0

    # Print each message and keep a copy in the integration report.
    def write(self, message: str = "") -> None:
        print(message)
        self.lines.append(message)

    # Record a pass or failure and include the check's supporting details.
    def result(self, label: str, ok: bool, detail: str = "") -> None:
        self.passed += int(ok)
        self.failed += int(not ok)
        self.write(f"[{'PASS' if ok else 'FAIL'}] {label}")
        if detail:
            self.write(f"       {detail}")

    # Write the completed integration report to disk.
    def save(self, path: Path = REPORT) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"\nReport saved: {path}")


# Return rows from a read-only query and always close the cursor.
def query_rows(connection: Any, sql: str, parameters: tuple = ()) -> list:
    """Run a read-only SQL statement and close its cursor."""
    # Return query results in a consistent form for the independent checks.
    cursor = connection.cursor()
    try:
        cursor.execute(sql, parameters)
        return list(cursor.fetchall())
    finally:
        cursor.close()


# Explain typical connection failures while masking the supplied password.
def error_guidance(error: Exception, password: str) -> str:
    """Explain common MySQL failures without exposing the password."""
    # Distinguish credential, connection and schema issues so the user knows which
    # setup step to check.
    error_code = getattr(error, "errno", None)
    advice = {
        1045: "Login rejected. Verify the MySQL username and password in Workbench.",
        1044: "This account lacks access to the project database.",
        1049: "Project database missing. Run SQL/setup_mysql.sql in MySQL Workbench.",
        1142: "This account lacks SELECT permission on the project table.",
        1146: (
            "Project table missing. "
            "Run SQL/sql_operations.py after creating the schema."
        ),
        2002: (
            "MySQL server unavailable. "
            "Check that the local MySQL service is running."
        ),
        2003: (
            "Cannot reach localhost:3306. "
            "Start the MySQL service and check its port."
        ),
        2005: "MySQL host cannot be resolved. Check the local server installation.",
    }
    if error_code in advice:
        return f"MySQL error {error_code}: {advice[error_code]}"
    if isinstance(error, ModuleNotFoundError):
        return "Missing dependency. Install the project requirements.txt and retry."
    if isinstance(error, AssertionError):
        return "Database values do not match the bundled analytical CSV. Review data."
    # Redact any accidental password from a connector exception.
    details = str(error).replace("\n", " ")
    if password:
        details = details.replace(password, "[redacted]")
    return f"{type(error).__name__}: {details[:500]}"


# Check the live database, SQL reports and dashboard loader without changing the data.
def check_integration(
    username: str,
    password: str,
    report: CheckReport,
    connection_only: bool = False,
    connector: Any = None,
) -> bool:
    """Check live connectivity, SQL queries and the actual dashboard data loader.

    This function does not create, insert, update or delete any database rows.
    """
    # Start with login; schema and row checks follow only for the full mode.
    connection = None
    previous_user = os.environ.get("MYSQL_USER")
    stage = "MySQL connector import"
    try:
        if connector is None:
            import mysql.connector as connector
        report.result(stage, True)

        stage = "MySQL server connection and login"
        # Connect without a database so a missing project schema is distinguished
        # from an invalid password or a stopped MySQL service.
        connection = connector.connect(
            host=HOST,
            port=PORT,
            user=username,
            password=password,
            charset="utf8mb4",
            connection_timeout=10,
            use_pure=True,
        )
        version = query_rows(connection, "SELECT VERSION()")[0][0]
        report.result(stage, True, f"Server {HOST}:{PORT}; version {version}")

        if connection_only:
            report.write("Connection-only check: project integration was not tested.")
            return True

        stage = "Project database"
        # The schema identifier is a fixed project constant, not user input.
        connection.database = DATABASE
        selected = query_rows(connection, "SELECT DATABASE()")[0][0]
        if selected != DATABASE:
            raise RuntimeError("The expected project database was not selected.")
        report.result(stage, True, DATABASE)

        stage = "Project table and required columns"
        columns = {
            row[0]
            for row in query_rows(
                connection,
                "SELECT COLUMN_NAME FROM information_schema.COLUMNS "
                "WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s",
                (DATABASE, TABLE),
            )
        }
        if not columns:
            raise RuntimeError(
                "The crop_production table is missing or not accessible. "
                "Run SQL/sql_operations.py after setting up the database."
            )
        missing = set(REQUIRED_COLUMNS) - columns
        if missing:
            raise RuntimeError("Missing columns: " + ", ".join(sorted(missing)))
        report.result(stage, True, f"{TABLE}; all seven required columns available")

        stage = "Project modules and analytical CSV"
        # Use the exact same project code that is exercised when the dashboard
        # uses MySQL. Imports here avoid loading Streamlit for login-only checks.
        os.environ["MYSQL_USER"] = username
        for folder in (BASE_DIR / "SQL", BASE_DIR / "Streamlit"):
            folder_str = str(folder)
            if folder_str not in sys.path:
                sys.path.insert(0, folder_str)
        import numpy as np
        from sql_operations import get_total_records, get_yearly_summary
        from streamlit_app import (
            load_crop_data,
            load_mysql_data,
            validate_crop_data,
            verify_source_data,
        )

        csv_data = load_crop_data(BASE_DIR / "outputs" / "analytical_crop_data.csv")
        validate_crop_data(csv_data)
        report.result(stage, True, f"{len(csv_data):,} valid CSV records")

        stage = "SQL record-count query"
        actual_count = int(cast(int, get_total_records(connection, TABLE).iloc[0, 0]))
        if actual_count != len(csv_data):
            raise RuntimeError(
                f"MySQL has {actual_count:,} rows; CSV has {len(csv_data):,}. "
                "The project table may not have been populated from this ZIP."
            )
        report.result(stage, True, f"{actual_count:,} rows match the CSV")

        stage = "SQL yearly production aggregation"
        sql_totals = get_yearly_summary(connection, TABLE, "year", "production")
        expected = csv_data.groupby("year")["production"].sum().sort_index()
        np.testing.assert_array_equal(
            sql_totals["year"].to_numpy(), expected.index.to_numpy()
        )
        np.testing.assert_allclose(
            sql_totals["summary_value"].to_numpy(dtype=float),
            expected.to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-6,
        )
        report.result(stage, True, f"{len(expected)} annual production totals match")

        stage = "Streamlit MySQL data loader"
        dashboard_data = load_mysql_data(password)
        report.result(stage, True, f"{len(dashboard_data):,} rows retrieved")

        stage = "Streamlit MySQL and CSV consistency"
        verify_source_data(dashboard_data, csv_data)
        report.result(
            stage,
            True,
            f"{len(dashboard_data):,} records, "
            f"{dashboard_data['area'].nunique()} geographical areas, "
            f"{dashboard_data['item'].nunique()} crops, no data mismatches",
        )
        return True
    except Exception as error:
        report.result(stage, False, error_guidance(error, password))
        report.write("Checks after this failure were not executed.")
        return False
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                report.write("Warning: the diagnostic connection could not be closed.")
        if previous_user is None:
            os.environ.pop("MYSQL_USER", None)
        else:
            os.environ["MYSQL_USER"] = previous_user


# Read the connection options, request the password securely and run the integration
# check.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", help="MySQL username; defaults to prompt/root")
    parser.add_argument(
        "--connection-only",
        action="store_true",
        help="Check server and credentials only, even if the database is missing",
    )
    args = parser.parse_args()
    report = CheckReport()
    report.write("CROP PRODUCTION - MYSQL INTEGRATION CHECK")
    report.write(
        f"Run time: {datetime.now().astimezone().isoformat(timespec='seconds')}"
    )
    report.write(f"Server: {HOST}:{PORT} | Database: {DATABASE} | Table: {TABLE}")
    report.write("Read-only checks. No database records will be modified.\n")
    try:
        default_user = os.environ.get("MYSQL_USER", "root") or "root"
        username = args.user or input(f"MySQL username [{default_user}]: ").strip()
        username = username or default_user
        password = os.environ.get("MYSQL_PASSWORD")
        if password is None:
            password = getpass("MySQL password (typing is hidden): ")
    except (KeyboardInterrupt, EOFError):
        print("\nCheck cancelled. Run this script in a PowerShell or VS Code terminal.")
        return 1
    ok = check_integration(username, password, report, args.connection_only)
    report.write()
    report.write(f"Checks passed: {report.passed} | Checks failed: {report.failed}")
    if ok and args.connection_only:
        report.write("MYSQL SERVER CONNECTION: PASS (full integration not checked)")
    elif ok:
        report.write("MYSQL INTEGRATION: PASS")
        report.write(
            "The Streamlit MySQL loader and SQL reports match the analytical CSV."
        )
    else:
        report.write(
            "MYSQL INTEGRATION: NOT VERIFIED - resolve the failure and run again."
        )
    try:
        report.save()
    except OSError as error:
        print(f"Could not save report: {error}")
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
