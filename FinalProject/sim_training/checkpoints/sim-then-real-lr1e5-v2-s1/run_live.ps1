param(
    [Parameter(Mandatory = $true)]
    [int]$Camera,

    [int]$Group = 6,

    [ValidateSet('auto', 'red', 'blue', 'mixed')]
    [string]$Color = 'mixed',

    [double]$Cbf = 0.00,

    [int]$TrackerMissLimit = 10,

    [switch]$Filter
)

$filterArgs = @()
if ($Filter) {
    $filterArgs = @('--filter', '--eval-out', 'runs/real/pole-flow-filter')
}

$project = Resolve-Path (Join-Path $PSScriptRoot '..\..\..')
Push-Location $project
try {
    & '.\.venv\Scripts\python.exe' -m sim_training.live_v2 live `
        --model 'sim_training/checkpoints/sim-then-real-lr1e5-v2-s1/model.pt' `
        --rules plain --cbf $Cbf --color $Color --group $Group --camera $Camera `
        --tracker-miss-limit $TrackerMissLimit --tracker-match-radius 0.10 @filterArgs
    $runnerExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $runnerExitCode
