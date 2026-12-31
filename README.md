# Predicting Crop Production Based on Agricultural Data

## Start here — reviewed package (29 December 2026)

**No MySQL server, model retraining, API key or data processing is required to open the dashboard.**
The original analytical data, selected Random Forest (scikit-learn 1.6.1), evaluation tables and
visualizations are bundled. SQLite has been removed; the project uses CSV by default and retains
optional MySQL 8+ integration.

### Windows: easiest way

Extract the entire ZIP into a new folder and double-click **RUN_STREAMLIT.bat**. The first launch
creates a private virtual environment and installs the runtime dependencies (internet required).
Alternatively open PowerShell in the extracted project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run Streamlit/streamlit_app.py
```

Use `py -3.12` instead if Python 3.13 is unavailable. Python 3.12 was used for the fresh audit.
Choose **Analytical CSV** in the dashboard sidebar. Open the local URL printed in the terminal
(usually http://localhost:8501). For optional MySQL follow the setup steps below.
Install `requirements-dev.txt` only if running tests/static checks.

### Updated deliverables and audit

For the current submission, open `Presentation/Crop_Production_Project_26_Slide_Updated_Final.pptx`.
The 26-slide deck covers scope, workflow, challenges, formulas, findings, SQL, model results,
dashboard demonstration, limitations and recommendations. The updated project report is available
as `Project Report/Crop_Production_Project_Report_Updated_Final.pdf`.

The latest review uses more compact formatting, separates cleaning steps into readable
sections and explains the Unicode correction. See `outputs/readability_validation.txt` for the
latest verification results. The earlier `outputs/revision_validation.txt` remains available
for reference. Retest live MySQL on your computer after extracting this package.


See `PROJECT_REQUIREMENTS_AUDIT.md` and `outputs/fresh_project_validation.txt` for the actual
checks run on this updated package. The final report and presentation explain the current
implementation and results. The sole selected model is compressed internally under the
canonical filename `outputs/models/random_forest_model.pkl`; its predictions are unchanged.
`archive/legacy_model_results.csv` is historical only; use `model_validation_results.csv` and
`model_test_results.csv` for final results. `model_results.csv` is a current validation alias.

## 1. Project Overview

The Crop Production Project is an end-to-end data science application designed to analyse agricultural production, evaluate crop productivity, identify geographical and historical trends, and estimate crop production using machine learning regression models.

The project integrates data cleaning, exploratory data analysis, statistical analysis, data visualization, SQL database operations, machine learning and an interactive Streamlit dashboard.

## 2. Project Objectives

- Clean and preprocess agricultural data.
- Analyse crop production across geographical areas.
- Identify historical production and productivity trends.
- Compare crop yields and harvested areas.
- Examine relationships between agricultural input and output variables.
- Identify unusual production, yield and harvested area observations.
- Cross-verify reported yield against calculated productivity.
- Develop and evaluate regression models.
- Provide interactive crop production predictions.
- Generate analytical reports and actionable agricultural insights.

## 3. Dataset Description

Data source: FAOSTAT – Food and Agriculture Organization of the United Nations.

Original dataset: Data Set/FAOSTAT_data.xlsx

### Dataset Statistics

| Parameter | Value |
| --- | --- |
| Original records | 224,647 |
| Cleaned records | 44,842 |
| Analytical records | 44,242 |
| Analytical columns | 7 |
| Geographical areas | 199 |
| Crops | 157 |
| Year coverage | 2019–2023 |
| Missing analytical values | 0 |
| Duplicate analytical records | 0 |

### Analytical Dataset Columns

| Column | Description |
| --- | --- |
| area | Geographical area |
| item | Crop name |
| year | Observation year |
| area_harvested | Harvested area in hectares |
| yield | Reported yield in kilograms per hectare |
| production | Crop production in tonnes |
| productivity_ratio | Calculated production per hectare in tonnes |

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Plotly
- Scikit-learn
- MySQL
- Streamlit
- Pytest
- MyPy
- Black
- Flake8
- Visual Studio Code
- Google Colab

## 5. Project Folder Structure

```text
Crop_Production_Project/
├── Data Cleaning and Processing/
│   ├── data_cleaning_processing.py
│   ├── data_cleaning_unittest.py
│   └── dry_run_data_cleaning.py
├── Data Set/
│   └── FAOSTAT_data.xlsx
├── Data Visualization/
│   ├── data_visualization.py
│   ├── data_visualization_dry_run.py
│   └── data_visualization_unittest.py
├── Exploratory Data Analysis/
│   ├── exploratory_data_analysis.py
│   ├── dry_run_eda.py
│   └── eda_unittest.py
├── Machine Learning/
│   ├── model_building.py
│   ├── model_dry_run.py
│   ├── model_unittest.py
│   └── model_verification.py
├── SQL/
│   ├── database_config.py
│   ├── sql_operations.py
│   ├── sql_dry_run.py
│   ├── sql_unittest.py
│   └── sql_verification.py
├── Streamlit/
│   ├── streamlit_app.py
│   └── streamlit_unittest.py
├── outputs/
│   ├── cleaning_audit/
│   ├── models/
│   ├── visualizations/
│   ├── cleaned_crop_data.csv
│   ├── analytical_crop_data.csv
│   └── validation reports and analytical outputs
├── Presentation/
├── Project Report/
├── analysis_data.py
├── analysis_data_unittest.py
├── validate_analysis_data.py
├── validate_analysis_data.ps1
├── validate_environment.py
├── validate_mysql.py
├── validate_visualization.py
├── requirements.txt
├── mypy.ini
└── Readme.md
```

The structure excludes temporary cache directories and backup scripts for readability.

## 6. Installation and Environment Setup

Python 3.12 or 3.13 is recommended; the fresh audit used Python 3.12.

Open PowerShell from the project root directory.

Install the required dependencies:

```powershell
py -3.13 -m pip install -r requirements.txt
```

Validate the environment:

```powershell
py -3.13 ".\validate_environment.py"
```

MySQL must be installed and configured when using the MySQL data source.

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

For MySQL 8+, first open MySQL Workbench and run `SQL/setup_mysql.sql` with a user permitted
to create the schema. Set the MySQL username in your terminal if not root. Then run
`python SQL/sql_operations.py` from the configured environment and enter your password at the prompt.
The dashboard MySQL mode connects to localhost:3306 and verifies the loaded data against the CSV.
MySQL is **optional for the dashboard** but must be configured for live database verification.
Do not use SQLite.

Database credentials must not be published or committed to a public repository.

## 7. Project Execution

Execute the modules from the project root directory in the following order.

### 7.1 Data Cleaning and Processing

```powershell
py -3.13 ".\Data Cleaning and Processing\data_cleaning_processing.py"
```

The data cleaning module handles missing values, unsupported measurements, duplicate observations, incomplete records, invalid numerical values and productivity verification.

Output:

- outputs/cleaned_crop_data.csv
- outputs/cleaning_audit/

### 7.2 Analytical Data Preparation

```powershell
py -3.13 ".\analysis_data.py"
```

The analytical data preparation module standardizes geographical names and excludes overlapping China aggregate records to prevent double counting.

Output:

- outputs/analytical_crop_data.csv
- outputs/analytical_data_audit.csv

### 7.3 Exploratory Data Analysis

```powershell
py -3.13 ".\Exploratory Data Analysis\exploratory_data_analysis.py"
```

The EDA module includes:

- Descriptive statistics
- Crop distribution
- Geographical distribution
- Annual production trends
- Percentage growth analysis
- Weighted yield analysis
- Correlation analysis
- Crop-level outlier detection
- Reported and calculated yield comparison

Analytical reports are stored in the outputs directory.

### 7.4 Data Visualization

```powershell
py -3.13 ".\Data Visualization\data_visualization.py"
```

Use the analytical CSV by default; add `--source mysql` to explicitly verify the live MySQL source.

Visualizations include:

- Crop production rankings
- Geographical production distribution
- Annual production growth
- Harvested area trends
- Weighted yield trends
- Correlation heatmaps
- Scatterplots
- Outlier boxplots
- Interactive geographical maps

Output directory: outputs/visualizations/

### 7.5 SQL Database Operations

```powershell
py -3.13 ".\SQL\sql_operations.py"
```

The SQL module supports agricultural data storage, aggregation, production analysis, productivity comparisons and database validation.

MySQL validation:

```powershell
py -3.13 ".\validate_mysql.py"
```

SQL verification:

```powershell
py -3.13 ".\SQL\sql_verification.py"
```

### 7.6 Machine Learning

```powershell
py -3.13 ".\Machine Learning\model_building.py"
```

The machine learning module estimates crop production using regression techniques. It now trains from the analytical CSV by default; add `--source mysql` to explicitly train from verified MySQL data. The included model is already trained.

Input features include:

- Geographical area
- Crop
- Year
- Harvested area
- Yield

Target variable:

Production in tonnes

Regression evaluation includes:

- R-squared
- Mean Absolute Error
- Mean Squared Error
- Baseline comparison

Saved model artifacts and evaluation reports are available in the outputs directory.

Model verification (offline by default; add `--mysql` for the live database or `--dev` after installing development requirements):

```powershell
py -3.13 ".\Machine Learning\model_verification.py"
```

### 7.7 Streamlit Dashboard

```powershell
py -3.13 -m streamlit run ".\Streamlit\streamlit_app.py"
```

Open the local URL displayed in the terminal.

The dashboard supports Analytical CSV and MySQL data sources.

Dashboard navigation pages:

1. Overview
2. Crop Analysis
3. Geographical Analysis
4. Trend Analysis
5. Advanced Analytics
6. Machine Learning
7. Crop Prediction
8. Reports
9. Data Quality

Dashboard functionality includes geographical filters, crop filters, year range selection, reset filters, interactive charts, crop production estimation and downloadable reports.

## 8. Unit and Regression Testing

Install the optional development dependencies with `python -m pip install -r requirements-dev.txt`.
Run `python -m pytest -q` to execute the offline tests; live SQL tests skip by default. To run those,
configure MySQL and set `RUN_MYSQL_TESTS=1` plus `MYSQL_PASSWORD` securely in your local environment.
The historical test results below refer to the original project. Execute individual commands from
the project root if desired.

### Data Cleaning

```powershell
py -3.13 -m pytest ".\Data Cleaning and Processing\data_cleaning_unittest.py" -v
```

### Analytical Data

```powershell
py -3.13 -m pytest ".\analysis_data_unittest.py" -v
```

### Exploratory Data Analysis

```powershell
py -3.13 -m pytest ".\Exploratory Data Analysis\eda_unittest.py" -v
```

### Data Visualization

```powershell
py -3.13 -m pytest ".\Data Visualization\data_visualization_unittest.py" -v
```

### SQL

```powershell
py -3.13 -m pytest ".\SQL\sql_unittest.py" -v
```

### Machine Learning

```powershell
py -3.13 -m pytest ".\Machine Learning\model_unittest.py" -v
```

### Streamlit

```powershell
py -3.13 -m pytest ".\Streamlit\streamlit_unittest.py" -v
```

## 9. Code Quality and Validation

The project uses:

- MyPy for static type checking.
- Black for consistent code formatting.
- Flake8 for code quality checks.
- Pytest for unit, edge-case and regression testing.
- Dry-run scripts for individual module verification.
- Manual testing for dashboard functionality.

Google Colab was used where local Windows Application Control restrictions prevented static analysis tools from executing.

### Streamlit Final Validation Results

| Validation | Result |
| --- | --- |
| MyPy | PASS |
| Black | PASS |
| Flake8 | PASS |
| Google Colab unit testing | 128/128 PASS |
| VS Code regression testing | 128/128 PASS |
| Test pass rate | 100% |
| Application execution | PASS |
| Combined filtering | PASS |
| Year range slider | PASS |
| Reset filters | PASS |
| CSV export | PASS |
| Report display | PASS |

Detailed validation results are available in outputs/streamlit_validation_report.txt.

## 10. Key Analytical Findings

| Metric | Value |
| --- | --- |
| Analytical records | 44,242 |
| Total production | 47,538,047,576 tonnes |
| Cumulative harvested area | 7,288,692,614 hectares |
| Overall weighted yield | 6,522.16 kg/ha |
| Geographical areas | 199 |
| Crops | 157 |
| Observation period | 2019–2023 |

The production overview indicates an overall increase in annual crop production between 2019 and 2023.

Sugar cane is among the highest-producing crops in the analytical dataset.

Harvested area has a positive relationship with production. Yield and production relationships should also be examined at individual crop and geographical levels.

Weighted yield is calculated using total production and total harvested area rather than a simple average of individual yield observations.

## 11. Agricultural Applications

The project can support:

- Crop production monitoring
- Agricultural productivity comparisons
- Resource allocation planning
- Historical trend analysis
- Crop selection assessment
- Production scenario estimation
- Identification of unusual agricultural observations
- Data-driven agricultural decision support

## 12. Limitations

- The dataset covers only 2019–2023.
- The original FAOSTAT export contains the label `Mat� leaves` (15 analytical records). It is preserved rather than silently guessing the original spelling; see the source label audit.
- Environmental variables such as rainfall, temperature and soil conditions are unavailable.
- Fertilizer, irrigation and pesticide information is unavailable.
- Statistical relationships do not establish causation.
- Outliers are not necessarily data errors.
- Harvested area totals represent cumulative observations rather than unique physical land area.
- Production is mathematically related to harvested area and yield.
- High regression accuracy may reflect this mathematical relationship rather than independent forecasting ability.
- Future production estimation requires assumptions about future harvested area and yield.
- Some charts display fractional year labels.
- Three VS Code Problems indicators remain to be investigated.
- Successful testing does not guarantee the absence of all possible defects.

## 13. Project Deliverables

- Original agricultural dataset
- Cleaned agricultural dataset
- Validated analytical dataset
- Python source code
- SQL database operations
- Exploratory data analysis reports
- Statistical visualizations
- Interactive geographical maps
- Machine learning models
- Model evaluation reports
- Streamlit dashboard
- Unit and regression testing scripts
- Validation reports
- Updated project report (PDF)
- Updated project presentation (26 slides)

## 14. Conclusion

The Crop Production Project demonstrates an integrated data science workflow covering agricultural data preparation, statistical analysis, visualization, database operations, machine learning and interactive dashboard development.

The application provides tools for understanding historical crop production, comparing agricultural productivity and estimating production under supplied input conditions.

The Streamlit application has successfully passed all 128 unit and edge-case tests in Google Colab and VS Code, together with the completed manual regression checks.

The project supports agricultural decision-making while acknowledging the limitations of the available dataset and prediction methodology.

## 15. Data Source

Food and Agriculture Organization of the United Nations (FAO).

FAOSTAT:
https://www.fao.org/faostat/
