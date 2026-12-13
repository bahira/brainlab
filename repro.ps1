# One-command reproduction of the brainlab checks.
# Runs the fast, model-free steps in order and stops on the first failure.
# Usage: powershell -ExecutionPolicy Bypass -File repro.ps1
$ErrorActionPreference = 'Stop'
$passed = @()

function Step([string]$name, [scriptblock]$cmd) {
    Write-Host "=== $name ==="
    & $cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $name (exit $LASTEXITCODE)" -ForegroundColor Red
        Write-Host "Passed before failure: $($passed -join ', ')"
        exit $LASTEXITCODE
    }
    $script:passed += $name
}

Step 'tests_artifacts.py'             { python tests_artifacts.py }
Step 'gate.py --demo'                 { python gate.py --demo }
Step 'report.py --out docs/REPORT.md' { python report.py --out docs/REPORT.md }

Write-Host ""
Write-Host "All steps passed: $($passed -join ', ')" -ForegroundColor Green
