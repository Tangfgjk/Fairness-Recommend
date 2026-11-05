param(
    [string]$Python = 'C:\Users\21709\.conda\envs\rtx5060\python.exe',
    [string]$RunId = 'bias_origin_amplification_seed2024_20261027',
    [switch]$Plan
)
$ErrorActionPreference = 'Stop'
$taskRepo = Split-Path -Parent $PSScriptRoot
$taskStage = if ($Plan) { 'plan' } else { 'run' }
$taskPreviousConsoleEncoding = [Console]::OutputEncoding
$taskPreviousOutputEncoding = $OutputEncoding
$taskPreviousPythonEncoding = $env:PYTHONIOENCODING
Push-Location -LiteralPath $taskRepo
try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $env:PYTHONIOENCODING = 'utf-8'
    & $Python -u (Join-Path $PSScriptRoot 'run_exploratory_bias_diagnostics.py') --stage $taskStage --run-id $RunId
    if ($LASTEXITCODE -ne 0) { throw 'Exploratory analysis stopped. Inspect the error and rerun the same command.' }
} finally {
    [Console]::OutputEncoding = $taskPreviousConsoleEncoding
    $OutputEncoding = $taskPreviousOutputEncoding
    if ($null -eq $taskPreviousPythonEncoding) { Remove-Item Env:PYTHONIOENCODING -ErrorAction SilentlyContinue }
    else { $env:PYTHONIOENCODING = $taskPreviousPythonEncoding }
    Pop-Location
}
