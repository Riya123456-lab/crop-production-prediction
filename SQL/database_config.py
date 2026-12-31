"""MySQL database configuration for the Crop Production Project."""

import os
from getpass import getpass

import mysql.connector
from mysql.connector.abstracts import MySQLConnectionAbstract

DB_HOST = "localhost"
DB_PORT = 3306
DB_USER = os.getenv("MYSQL_USER", "root")
DB_NAME = "crop_production_db"


# Read the password from the environment or prompt for it without displaying it.
def get_database_password() -> str:
    # Read the password at runtime rather than storing it in this source file.
    password = os.getenv("MYSQL_PASSWORD")

    if not password:
        password = getpass("Enter MySQL password: ")

    return password


# Open a MySQL connection using the configured database settings.
def get_connection() -> MySQLConnectionAbstract:
    # Use the project's configured schema and UTF-8-compatible connection for
    # geographical and crop labels.
    connection = mysql.connector.connect(
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=get_database_password(),
        database=DB_NAME,
        charset="utf8mb4",
        connection_timeout=10,
        use_pure=True,
    )

    if not isinstance(connection, MySQLConnectionAbstract):
        connection.close()
        raise TypeError("Expected a non-pooled MySQL connection.")

    return connection


# Try connecting with the configured login and close the connection when finished.
def test_connection() -> bool:
    connection = None

    try:
        connection = get_connection()

        if connection.is_connected():
            print("MySQL connection successful")
            print(f"Database: {DB_NAME}")
            print(f"Host: {DB_HOST}")
            print(f"Port: {DB_PORT}")

            return True

        return False

    except mysql.connector.Error as error:
        print(f"MySQL connection failed: {error}")
        return False

    finally:
        if connection is not None:
            connection.close()


# Run the standalone database connection test and return a failure status if login
# fails.
def main() -> None:
    print("MySQL Database Configuration")
    print("----------------------------")

    if test_connection():
        print("DATABASE CONNECTION TEST PASSED")
    else:
        print("DATABASE CONNECTION TEST FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
