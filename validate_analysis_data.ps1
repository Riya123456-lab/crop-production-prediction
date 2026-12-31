# Validate the analytical data preparation module.

# Stop on errors so later checks cannot be reported as successful after a failed step.
$ErrorActionPreference = "Stop"

# Resolve dataset and report paths relative to this script.
Set-Location $PSScriptRoot

$OutputFolder = Join-Path $PSScriptRoot "outputs"
$ReportFile = Join-Path $OutputFolder "analysis_validation_report.txt"

New-Item -Path $OutputFolder -ItemType Directory -Force | Out-Null

# Run a Python validation command.
function Run-Check {
    param(
        [string]$Name,
        [string[]]$Arguments
    )

    Write-Host "`n$Name" -ForegroundColor Cyan

    & py -3.13 @Arguments

    if ($LASTEXITCODE -ne 0) {
        throw "$Name FAILED"
    }

    Write-Host "$Name PASSED" -ForegroundColor Green
}

# Verify an analytical audit value.
function Check-Audit {
    param(
        [string]$Metric,
        [int]$Expected
    )

    if (-not $Audit.ContainsKey($Metric)) {
        throw "Missing audit metric: $Metric"
    }

    $Actual = [int]$Audit[$Metric]

    if ($Actual -ne $Expected) {
        throw "$Metric FAILED. Expected: $Expected Actual: $Actual"
    }

    Write-Host "PASS: $Metric = $Actual" -ForegroundColor Green
}

Start-Transcript -Path $ReportFile -Force

try {
    Write-Host "`n=============================================="
    Write-Host "ANALYTICAL DATA MODULE VALIDATION"
    Write-Host "=============================================="

    # Record the original cleaned dataset hash.
    $OriginalHash = (
        Get-FileHash ".\outputs\cleaned_crop_data.csv"
    ).Hash

    # Check Python syntax.
    Run-Check "1. SYNTAX VALIDATION" @(
        "-m", "py_compile",
        ".\analysis_data.py",
        ".\analysis_data_unittest.py"
    )

    # Format both Python files.
    Run-Check "2. BLACK FORMATTING" @(
        "-m", "black",
        ".\analysis_data.py",
        ".\analysis_data_unittest.py"
    )

    # Check Python type annotations.
    Run-Check "3. MYPY VALIDATION" @(
        "-m", "mypy",
        ".\analysis_data.py",
        ".\analysis_data_unittest.py"
    )

    # Check Python coding standards.
    Run-Check "4. FLAKE8 VALIDATION" @(
        "-m", "flake8",
        ".\analysis_data.py",
        ".\analysis_data_unittest.py",
        "--max-line-length=88",
        "--extend-ignore=E203"
    )

    # Run all unit and edge-case tests.
    Run-Check "5. UNIT AND EDGE-CASE TESTING" @(
        "-m", "pytest",
        ".\analysis_data_unittest.py",
        "-v"
    )

    # Execute the analytical data module.
    Run-Check "6. ACTUAL EXECUTION" @(
        ".\analysis_data.py"
    )

    # Verify generated output files.
    Write-Host "`n7. OUTPUT FILE VERIFICATION" -ForegroundColor Cyan

    $Files = @(
        ".\outputs\analytical_crop_data.csv",
        ".\outputs\analytical_data_audit.csv"
    )

    foreach ($File in $Files) {
        if (-not (Test-Path $File -PathType Leaf)) {
            throw "Missing output file: $File"
        }

        if ((Get-Item $File).Length -eq 0) {
            throw "Empty output file: $File"
        }

        Write-Host "PASS: $File" -ForegroundColor Green
    }

    # Load the analytical audit report.
    Write-Host "`n8. ANALYTICAL AUDIT VERIFICATION" -ForegroundColor Cyan

    $Audit = @{}

    Import-Csv ".\outputs\analytical_data_audit.csv" |
        ForEach-Object {
            $Audit[$_.metric] = $_.value
        }

    Check-Audit "original_records" 44842
    Check-Audit "original_geographical_areas" 200
    Check-Audit "china_aggregate_records_excluded" 600
    Check-Audit "geographical_names_corrected" 275
    Check-Audit "analytical_records" 44242
    Check-Audit "analytical_geographical_areas" 199
    Check-Audit "analytical_columns" 7
    Check-Audit "missing_values" 0
    Check-Audit "duplicate_records" 0
    Check-Audit "remaining_china_aggregate_records" 0
    Check-Audit "zero_production_records" 16

    # Verify the generated analytical CSV independently.
    Write-Host "`n9. CSV RECORD VERIFICATION" -ForegroundColor Cyan

    $Data = Import-Csv ".\outputs\analytical_crop_data.csv"

    if ($Data.Count -ne 44242) {
        throw "Incorrect analytical CSV record count"
    }

    $Areas = @($Data.area | Sort-Object -Unique)

    if ($Areas.Count -ne 199) {
        throw "Incorrect geographical area count"
    }

    if ($Data.area -contains "China") {
        throw "China aggregate records still exist"
    }

    Write-Host "PASS: CSV contains 44,242 records" -ForegroundColor Green
    Write-Host "PASS: CSV contains 199 areas" -ForegroundColor Green
    Write-Host "PASS: No China aggregate records" -ForegroundColor Green

    # Confirm the original cleaned dataset was not modified.
    Write-Host "`n10. ORIGINAL DATA PRESERVATION" -ForegroundColor Cyan

    $FinalHash = (
        Get-FileHash ".\outputs\cleaned_crop_data.csv"
    ).Hash

    if ($OriginalHash -ne $FinalHash) {
        throw "Original cleaned dataset was modified"
    }

    Write-Host "PASS: Original cleaned dataset unchanged" -ForegroundColor Green

    # Display the complete analytical audit.
    Write-Host "`n11. FINAL AUDIT SUMMARY" -ForegroundColor Cyan

    Import-Csv ".\outputs\analytical_data_audit.csv" |
        Format-Table -AutoSize

    Write-Host "`n=============================================="
    Write-Host "ALL ANALYTICAL DATA VALIDATION CHECKS PASSED" -ForegroundColor Green
    Write-Host "=============================================="

    Write-Host "`nValidation report: $ReportFile"

}
catch {
    Write-Host "`nVALIDATION FAILED" -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
finally {
    Stop-Transcript
}