param(
    [string]$Python = 'C:\Users\21709\.conda\envs\rtx5060\python.exe',
    [string]$RunId = 'rich_graph_seed2024_20261113',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [switch]$Plan
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
if (!$Plan) {
    & $Python -m unittest discover -s tests -p test_rich_graph.py -v
    if ($LASTEXITCODE -ne 0) { throw 'Rich graph tests failed' }
    & $Python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
    if ($LASTEXITCODE -ne 0) { throw 'Environment check failed' }
}
foreach ($dataset in @('Eedi','algebra2005','XES3G5M-sub-small')) {
    foreach ($arm in @('R0','R1','R2','R3','R4','R5')) {
        $arguments = @('-u',(Join-Path $PSScriptRoot 'run_rich_graph.py'),'--dataset',$dataset,'--arm',$arm,'--seed','2024','--device',$Device,'--run-id',$RunId)
        Write-Host "$dataset | $arm | seed2024"
        if ($Plan) { Write-Host ($arguments -join ' '); continue }
        & $Python @arguments --prepare
        if ($LASTEXITCODE -ne 0) { throw "Preflight failed: $dataset $arm" }
        & $Python @arguments
        if ($LASTEXITCODE -ne 0) { throw "Training/evaluation interrupted: $dataset $arm. Rerun this command to resume." }
    }
}
if (!$Plan) {
    & $Python (Join-Path $PSScriptRoot 'report_rich_graph.py') --run-id $RunId
    if ($LASTEXITCODE -ne 0) { throw 'Report failed' }
}
