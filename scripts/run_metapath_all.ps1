param(
    [string]$Python = 'C:\Users\21709\.conda\envs\rtx5060\python.exe',
    [string]$RunId = 'metapath_compgcn_seed2024_20261122',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [switch]$Plan
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
if (!$Plan) {
    & $Python -m unittest discover -s tests -p 'test_metapath_*.py' -v
    if ($LASTEXITCODE -ne 0) { throw 'Meta-path engineering tests failed' }
    & $Python -c "import torch; print('CUDA:',torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
    if ($LASTEXITCODE -ne 0) { throw 'Environment check failed' }
}
foreach ($dataset in @('Eedi','algebra2005','XES3G5M-sub-small')) {
    foreach ($arm in @('MP0','MP1','MP2')) {
        $arguments = @('-u',(Join-Path $PSScriptRoot 'run_metapath.py'),'--dataset',$dataset,'--arm',$arm,'--seed','2024','--device',$Device,'--run-id',$RunId,'--stage','prepare')
        if ($Plan) { Write-Host ('PREPARE: ' + ($arguments -join ' ')); continue }
        & $Python @arguments
        if ($LASTEXITCODE -ne 0) { throw "Input checks failed: $dataset $arm" }
    }
    $engineering = @('-u',(Join-Path $PSScriptRoot 'check_metapath_engineering.py'),'--dataset',$dataset,'--device',$Device,'--run-id',$RunId)
    if ($Plan) { Write-Host ('ENGINEERING (not formal training): ' + ($engineering -join ' ')) }
    else {
        & $Python @engineering
        if ($LASTEXITCODE -ne 0) { throw "Real-data engineering check failed: $dataset" }
    }
    foreach ($arm in @('MP0','MP1','MP2')) {
        $arguments = @('-u',(Join-Path $PSScriptRoot 'run_metapath.py'),'--dataset',$dataset,'--arm',$arm,'--seed','2024','--device',$Device,'--run-id',$RunId,'--stage','run')
        if ($Plan) { Write-Host ('TRAIN/RESUME: ' + ($arguments -join ' ')); continue }
        & $Python @arguments
        if ($LASTEXITCODE -ne 0) { throw "Interrupted: $dataset $arm. Rerun the same command to resume." }
    }
}
if (!$Plan) {
    & $Python (Join-Path $PSScriptRoot 'report_metapath.py') --run-id $RunId
    if ($LASTEXITCODE -ne 0) { throw 'Paper report failed; completed models are retained' }
}
