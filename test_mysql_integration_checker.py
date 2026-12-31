"""Offline regression tests for the MySQL checker; no real server is accessed."""

import os
import unittest
from unittest.mock import patch

import mysql.connector
import pandas as pd

from check_mysql_integration import (
    BASE_DIR,
    DATABASE,
    REQUIRED_COLUMNS,
    CheckReport,
    check_integration,
)


class FakeCursor:
    """Supply deterministic query results to the real SQL and dashboard loaders."""

    # Keep the fake cursor's connection and result rows.
    def __init__(self, connection):
        self.connection = connection
        self.rows = []
        self.description = []

    # Return the fake query result needed for each MySQL checker test.
    def execute(self, query, parameters=None):
        sql = " ".join(query.upper().replace("`", "").split())
        data = self.connection.data
        if sql == "SELECT VERSION()":
            self.rows = [("8.0.mock",)]
            columns = ["version"]
        elif sql == "SELECT DATABASE()":
            self.rows = [(self.connection.database,)]
            columns = ["database"]
        elif "INFORMATION_SCHEMA.COLUMNS" in sql:
            self.rows = [(column,) for column in self.connection.columns]
            columns = ["COLUMN_NAME"]
        elif "COUNT(*) AS TOTAL_RECORDS" in sql:
            self.rows = [(self.connection.count,)]
            columns = ["total_records"]
        elif "GROUP BY YEAR" in sql:
            production = data.groupby("year")["production"].sum()
            self.rows = list(production.items())
            columns = ["year", "summary_value"]
        elif sql.startswith("SELECT AREA, ITEM, YEAR"):
            self.rows = list(data[REQUIRED_COLUMNS].itertuples(index=False, name=None))
            columns = REQUIRED_COLUMNS
        else:
            raise AssertionError(f"Unexpected SQL: {query}")
        self.description = [(name,) for name in columns]

    # Return the rows prepared by the most recent simulated query.
    def fetchall(self):
        return self.rows

    # Provide the cursor cleanup method expected by the real checker.
    def close(self):
        pass


class FakeConnection:
    # Set up the simulated database records, table schema and connection state.
    def __init__(self, data, columns=None, count=None, missing_db=False):
        self.data = data
        self.columns = REQUIRED_COLUMNS if columns is None else columns
        self.count = len(data) if count is None else count
        self.missing_db = missing_db
        self._database = None
        self.closed = False

    # Return the fake connection's current database.
    @property
    def database(self):
        return self._database

    # Simulate selecting a database and raise the expected error if it is missing.
    @database.setter
    def database(self, value):
        if self.missing_db:
            raise mysql.connector.Error("Unknown database", errno=1049)
        self._database = value

    # Create a fake cursor connected to the sample records.
    def cursor(self):
        return FakeCursor(self)

    # Mark the simulated connection as closed for cleanup checks.
    def close(self):
        self.closed = True


class TestMySQLIntegrationChecker(unittest.TestCase):
    # Load the analytical CSV once for the integration checker tests.
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(BASE_DIR / "outputs" / "analytical_crop_data.csv")

    # Patch the real connector with simulated connections and return the check results.
    def run_check(self, servers, connection_only=False):
        # Replace the connector only for this test; no login to a real database should
        # occur.
        report = CheckReport()
        with patch("mysql.connector.connect", side_effect=servers) as connect:
            result = check_integration(
                "test_user", "test_password", report, connection_only
            )
        self.assertNotIn("test_password", "\n".join(report.lines))
        return result, report, connect

    # Check that connection-only mode succeeds without reading project tables.
    def test_connection_only(self):
        # A successful connection-only run must not be mistaken for the complete
        # integration check.
        conn = FakeConnection(self.data)
        result, report, connect = self.run_check([conn], connection_only=True)
        self.assertTrue(result)
        self.assertEqual(report.passed, 2)
        self.assertIsNone(conn.database)
        self.assertTrue(conn.closed)
        self.assertEqual(connect.call_count, 1)

    # Simulate a rejected MySQL login and check that the failure is reported.
    def test_rejected_login(self):
        error = mysql.connector.Error("Access denied", errno=1045)
        result, report, _ = self.run_check([error])
        self.assertFalse(result)
        self.assertIn("Login rejected", "\n".join(report.lines))

    # Simulate an unavailable project database and check the reported failure.
    def test_missing_database(self):
        conn = FakeConnection(self.data, missing_db=True)
        result, report, _ = self.run_check([conn])
        self.assertFalse(result)
        self.assertIn("setup_mysql.sql", "\n".join(report.lines))
        self.assertTrue(conn.closed)

    # Simulate a missing analytical table and check the integration result.
    def test_missing_table(self):
        conn = FakeConnection(self.data, columns=[])
        result, report, _ = self.run_check([conn])
        self.assertFalse(result)
        self.assertIn("table is missing", "\n".join(report.lines))
        self.assertTrue(conn.closed)

    # Use a mismatched database count to test the failure path.
    def test_incorrect_count(self):
        conn = FakeConnection(self.data, count=10)
        result, report, _ = self.run_check([conn])
        self.assertFalse(result)
        self.assertIn("MySQL has 10 rows", "\n".join(report.lines))

    # Use mock connections to exercise the checks and the dashboard data loader.
    def test_all_checks_and_dashboard_loader(self):
        # Use separate fake SQL and dashboard connections because the checker opens
        # both.
        sql_conn = FakeConnection(self.data)
        dashboard_conn = FakeConnection(self.data)
        before = os.environ.get("MYSQL_USER")
        result, report, connect = self.run_check([sql_conn, dashboard_conn])
        self.assertTrue(result)
        self.assertEqual(report.passed, 9)
        self.assertEqual(report.failed, 0)
        self.assertEqual(sql_conn.database, DATABASE)
        self.assertTrue(sql_conn.closed and dashboard_conn.closed)
        self.assertEqual(connect.call_args_list[1].kwargs["database"], DATABASE)
        self.assertEqual(connect.call_args_list[1].kwargs["user"], "test_user")
        self.assertEqual(before, os.environ.get("MYSQL_USER"))

    # Change a database record and verify the consistency failure is reported.
    def test_dashboard_mismatch(self):
        # Change a single record while leaving the row count intact; the full
        # consistency check must still fail.
        changed = self.data.copy()
        changed.loc[0, "production"] += 1
        changed.loc[0, "productivity_ratio"] = (
            changed.loc[0, "production"] / changed.loc[0, "area_harvested"]
        )
        result, report, _ = self.run_check(
            [FakeConnection(self.data), FakeConnection(changed)]
        )
        self.assertFalse(result)
        self.assertIn("do not match", "\n".join(report.lines))


if __name__ == "__main__":
    unittest.main()
