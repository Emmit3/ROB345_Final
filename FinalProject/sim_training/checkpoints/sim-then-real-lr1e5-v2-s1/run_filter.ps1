param(
    [Parameter(Mandatory = $true)]
    [int]$Camera,

    [int]$Group,

    [ValidateSet('auto', 'red', 'blue', 'mixed')]
    [string]$Color,

    [double]$Cbf,

    [int]$TrackerMissLimit
)

& (Join-Path $PSScriptRoot 'run_live.ps1') @PSBoundParameters -Filter
exit $LASTEXITCODE
