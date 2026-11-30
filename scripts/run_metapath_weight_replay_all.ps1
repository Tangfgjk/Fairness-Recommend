param(
    [string]$Python = 'C:\Users\21709\.conda\envs\rtx5060\python.exe',
    [ValidateSet('cuda','cpu')][string]$Device = 'cuda',
    [string[]]$Datasets = @('Eedi','algebra2005','XES3G5M-sub-small'),
    [string]$RunId = 'metapath_weight_replay_seed2024_20261125',
    [ValidateSet('train','test-cohort')][string]$MeanSource = 'train'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
& $Python -m unittest discover -s tests -p 'test_metapath*replay*.py' -v
if ($LASTEXITCODE -ne 0) { throw 'Frozen replay engineering tests failed' }
$arguments = @('-u', (Join-Path $PSScriptRoot 'run_metapath_weight_replay.py'), '--device', $Device,
    '--run-id', $RunId, '--mean-source', $MeanSource, '--datasets') + $Datasets
& $Python @arguments
if ($LASTEXITCODE -ne 0) { throw 'Replay interrupted; inspect error and rerun the same command to resume completed queries' }
