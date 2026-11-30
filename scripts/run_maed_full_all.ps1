param(
    [string]$Python = 'C:\Users\21709\.conda\envs\rtx5060\python.exe',
    [string]$RunId = 'maed_metapath_qde_seed2024_20261130',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [ValidateSet('Eedi','algebra2005','XES3G5M-sub-small')]
    [string[]]$Dataset = @('Eedi','algebra2005','XES3G5M-sub-small'),
    [ValidateSet('A0','A2','A3','A4','A5')][string[]]$Arm = @('A0','A5','A3','A4','A2'),
    [string]$Archive,
    [string]$ReferenceDataRoot,
    [switch]$AblationOnly,
    [switch]$PrepareOnly,
    [switch]$Plan
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

function Invoke-MaedFullPython([string[]]$CommandArgs) {
    if ($Plan) { Write-Host ($Python + ' ' + ($CommandArgs -join ' ')); return }
    & $Python @CommandArgs
    if ($LASTEXITCODE -ne 0) { throw 'MAED full-model command failed. After resolving the error, rerun the same command to resume.' }
}

$entry = Join-Path $PSScriptRoot 'run_maed_full.py'
$common = @('--run-id',$RunId,'--device',$Device)
$fullSuite = @('A0','A2','A3','A4','A5' | Where-Object { $_ -notin $Arm }).Count -eq 0
$report = @('-u',(Join-Path $PSScriptRoot 'report_maed_full.py'),'--run-id',$RunId,'--dataset') + $Dataset
if ($Archive) { $report += @('--archive',$Archive) }
if ($ReferenceDataRoot) { $report += @('--reference-data-root',$ReferenceDataRoot) }
if ($fullSuite -and !$AblationOnly -and !$PrepareOnly) {
    Invoke-MaedFullPython ($report + '--check-archive')
}
Invoke-MaedFullPython (@('-u',$entry,'--stage','prepare','--run-id',($RunId + '_engineering'),'--device',$Device,'--dataset') + $Dataset)
if ($PrepareOnly) { return }
Invoke-MaedFullPython (@('-u',$entry,'--stage','run') + $common + @('--dataset') + $Dataset + @('--arm') + $Arm)
if ($fullSuite) {
    if ($AblationOnly) { $report += '--ablation-only' }
    Invoke-MaedFullPython $report
}
