# Crop Production Project — quick start

The project is ready for dashboard verification using the included analytical CSV and trained Random Forest.
No database, API key, data cleaning or retraining is necessary for the default dashboard.

## Windows

1. Extract the complete ZIP into a fresh folder.
2. Double-click **RUN_STREAMLIT.bat**.
3. On the first run, wait for Python dependencies to install (internet required).
4. Select **Analytical CSV** in the left sidebar. All nine pages are available.

If you prefer VS Code/PowerShell, open the extracted folder, then run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run Streamlit/streamlit_app.py
```

If Python 3.13 is unavailable, use `py -3.12` instead. The current audit used 3.12.
Open the local URL printed by Streamlit (normally http://localhost:8501).
Do not upgrade scikit-learn independently: the bundled trained model requires **1.6.1**.

## Manual verification checklist

| Check | Expected |
| --- | --- |
| Overview (no filters) | 44,242 records, 199 geographical areas, 157 crops, 2019–2023 |
| Total production | 47,538,047,576 tonnes (rounded) |
| India + Rice + 2019–2022 filters | 4 records, 762,661,000 tonnes |
| Reset all filters | 44,242 records restored |
| Crop Analysis | Top and bottom crops, cultivation by hectares, weighted yields |
| Geographical Analysis | Area rankings and two choropleth maps; 199 ISO-resolved areas |
| Trend Analysis | Whole year labels, production, harvested area, yield, group growth comparisons |
| Advanced Analytics | Descriptive statistics, scatterplots, correlations, crop-specific IQR flags, yield review |
| Machine Learning | Three validation models, held-out test results, formula comparison |
| Crop Prediction | Select India and Rice, enter area 100 ha and yield 3,000 kg/ha: formula = 300 tonnes; model prediction also displays |
| Reports | View and download CSV, TXT, PNG, HTML files |
| Data Quality | Audit and historical reports, including readability_validation.txt and source_label_audit.csv |

**Maps:** chart data and mapping codes were verified; confirm browser rendering on your computer. Some Plotly map resources may need an internet connection.

For a repeatable automated CSV-mode check, also run `.\.venv\Scripts\python.exe verify_dashboard.py`
from the project folder. Expect nine pages to pass, including the filter/reset and prediction checks.
See `outputs/readability_validation.txt` for the latest validation.

## Optional MySQL verification

### Check MySQL integration first

Double-click **CHECK_MYSQL.bat** (after installing project dependencies), or run
from the extracted project root in your usual VS Code/PowerShell terminal:

```powershell
python check_mysql_integration.py
```

If the project virtual environment is not activated:

```powershell
.\.venv\Scripts\python.exe check_mysql_integration.py
```

Enter your MySQL username (press Enter for the configured username, normally
`root`), then enter the password you set when installing MySQL. Password
characters will not be displayed. **Do not share or commit your password.**
The checker is read-only and writes a diagnostic summary to
`outputs/mysql_integration_check.txt`. It tests login, the schema and table,
seven required columns, 44,242 records, SQL yearly production totals, the
actual Streamlit MySQL loader and every database row against the bundled CSV.

To test only your username/password before creating the database, use:

```powershell
python check_mysql_integration.py --connection-only
```

If login succeeds but the database or table is missing, follow the setup
instructions below. Then rerun the full checker. A connection-only PASS does
not mean the project integration has passed. A full PASS requires a live
MySQL server with the correct data.

For a non-root username, set your terminal variable before running the SQL
setup module or the dashboard (replace `your_mysql_username` with your own):

```powershell
$env:MYSQL_USER = "your_mysql_username"
```

The original project uses **MySQL 8+**, not SQLite. Create the database by running `SQL/setup_mysql.sql` in MySQL Workbench with authorized credentials. Then run:

```powershell
.\.venv\Scripts\python.exe SQL/sql_operations.py
```

This populates or refreshes the project's crop_production table, runs SQL queries and saves their reports. It does not require any credential to be written in source code. If your MySQL username is not root, set the MYSQL_USER environment variable to your username. Enter your password when prompted. Choose MySQL in Streamlit, provide the password and verify the CSV consistency message. Without setup, continue using Analytical CSV.

## Developer checks (optional)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe verify_dashboard.py
.\.venv\Scripts\python.exe "Machine Learning/model_verification.py"
```

The 34 live SQL integration cases skip unless RUN_MYSQL_TESTS=1 and MYSQL_PASSWORD is set in your environment.
Use a dedicated test database/server and an account authorized to create and drop isolated test tables.

See PROJECT_REQUIREMENTS_AUDIT.md for the requirement-by-requirement results and Readme.md for the full workflow.
