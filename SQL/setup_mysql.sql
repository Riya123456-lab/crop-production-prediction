-- Run with MySQL 8+ as an authorized user able to create databases.
-- Create the schema only. The Python loader creates the table and inserts records.
CREATE DATABASE IF NOT EXISTS crop_production_db
  CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin;
-- Select the project schema without dropping existing data.
USE crop_production_db;
-- Next run: python SQL/sql_operations.py
-- It creates/populates crop_production and exports the analytical SQL reports.
