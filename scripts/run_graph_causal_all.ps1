param(
    [ValidateSet('Eedi', 'algebra2005', 'XES3G5M-sub-small')]
    [string]$Dataset = 'Eedi',
    [ValidateSet('G1', 'G2', 'G3')]
    [string]$SelectedGraph = 'G3',
    [ValidateSet('cuda', 'cpu')]
    [string]$Device = 'cuda',
    [uint32]$Seed = 2024,
    [ValidatePattern('^[A-Za-z0-9_-]+$')]
    [string]$RunId = 'graph_causal_20261105',
    [string]$Python = 'C:\Users\21709\.conda\envs\rtx5060\python.exe',
    [string]$Reference,
    [switch]$Plan
)

$ErrorActionPreference = 'Stop'
$runner = Join-Path $PSScriptRoot 'run_graph_causal_debias.py'
$commonArgs = @('--dataset', $Dataset, '--device', $Device, '--seed', "$Seed", '--run-id', $RunId)
if ($Reference) {
    $commonArgs += @('--reference', $Reference)
}

$stages = @('audit', 'G0', 'G1', 'G2', 'G3', 'F0', 'F1')
Write-Host "Dataset: $Dataset | Seed: $Seed | F1 graph fixed before training: $SelectedGraph"
Write-Host "Output: $(Join-Path (Split-Path -Parent $PSScriptRoot) "runs/$RunId/$Dataset")"

for ($i = 0; $i -lt $stages.Count; $i++) {
    $stage = $stages[$i]
    $stageArgs = $commonArgs + @('--arm', $stage)
    if ($stage -eq 'F1') {
        $stageArgs += @('--selected-graph', $SelectedGraph)
    }
    Write-Host "[$($i + 1)/$($stages.Count)] $stage"
    if ($Plan) {
        Write-Host ($stageArgs -join ' ')
        continue
    }
    & $Python -u $runner @stageArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Stage $stage failed (exit code $LASTEXITCODE). Fix the error and rerun the same command to resume."
    }
}

if (!$Plan) {
    Write-Host 'A0-A3 and G0-G3/F0-F1 completed.'
}
