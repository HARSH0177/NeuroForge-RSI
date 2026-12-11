# Requires PowerShell 7. Run from any directory.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot

function Read-ResearchJson($relativePath) {
    Get-Content -LiteralPath (Join-Path $root $relativePath) -Raw |
        ConvertFrom-Json -AsHashtable
}

$manifest = Import-Csv (Join-Path $root 'results/artifact-manifest.csv')
foreach ($file in $manifest) {
    $hash = Get-FileHash -LiteralPath (Join-Path $root $file.path)
    if ($hash.Hash -ne $file.staged_sha256) { throw "Hash mismatch for $($file.path)" }
}

$v24 = Read-ResearchJson 'results/archive/V2_4_GPU_Results/aggregate.json'
$v24TrialCount = 0
foreach ($replicate in $v24.primary_table) {
    $v24TrialCount += (Read-ResearchJson "results/archive/V2_4_GPU_Results/replicate_$($replicate.replicate)/ledger.json").Count
    if ($replicate.adaptive -ne $replicate.fixed) { throw 'V2.4 editor comparison mismatch' }
}
if ($v24.total_neural_trials -ne 244 -or $v24.total_updates -ne 146400 -or $v24TrialCount -ne 244) {
    throw 'V2.4 aggregate mismatch'
}

$checkpoint = 'results/archive/V2_5C_GPU_Results'
$protocol = Read-ResearchJson "$checkpoint/protocol.json"
$input = Get-FileHash (Join-Path $root 'data/NeuroForge_RSI_TrackA_Phase3C_GPU_Results.zip')
if ($input.Hash -ne $protocol.source_graph_sha256) { throw 'Phase 3C input hash mismatch' }
foreach ($source in $protocol.source_files_sha256.GetEnumerator()) {
    $hash = Get-FileHash (Join-Path $root "src/V2_5C_GPU_Results/$($source.Key)")
    if ($hash.Hash -ne $source.Value) { throw "V2.5C source hash mismatch for $($source.Key)" }
}
$records = Read-ResearchJson "$checkpoint/records.json"
$searches = Read-ResearchJson "$checkpoint/searches.json"
$summary = Read-ResearchJson "$checkpoint/summary.json"
if ($summary.complete -or $records.Count -ne 158) { throw 'Unexpected V2.5C checkpoint status' }

function Measure-HoldoutQ($ruleHash) {
    $rows = @($records | Where-Object {
        $_.rule_sha256 -eq $ruleHash -and
        $_.graph -eq $protocol.config.graph -and
        $_.block -in $protocol.config.holdout_blocks -and
        $_.profile -in $protocol.config.profiles
    })
    $expected = $protocol.config.holdout_blocks.Count * $protocol.config.profiles.Count
    $unique = @($rows | Group-Object -Property block, profile)
    if ($rows.Count -ne $expected -or $unique.Count -ne $expected) {
        throw "Missing or duplicate holdout trials for $ruleHash"
    }
    foreach ($row in $rows) {
        if ($row.completed_updates -ne $protocol.config.horizon) { throw 'Incomplete holdout trial' }
    }
    ($rows.Q | Measure-Object -Average).Average
}

$deltas = foreach ($row in Import-Csv (Join-Path $root 'results/v25c-primary.csv')) {
    $arms = $searches.proposal_searches[$row.search_seed]
    $editor = Measure-HoldoutQ $arms.inherited_gen2.selected_rule_hash
    $control = Measure-HoldoutQ $arms.preselected_control.rule_hash
    $delta = $editor - $control
    if ([Math]::Round($editor, 5) -ne [double]$row.editor_holdout_q -or
        [Math]::Round($control, 5) -ne [double]$row.control_holdout_q -or
        [Math]::Round($delta, 5) -ne [double]$row.editor_minus_control_q) {
        throw "V2.5C table mismatch for seed $($row.search_seed)"
    }
    $delta
}
$mean = ($deltas | Measure-Object -Average).Average
if ([Math]::Round($mean, 5) -ne -0.16875 -or @($deltas | Where-Object { $_ -gt 0 }).Count -ne 1) {
    throw 'V2.5C primary comparison mismatch'
}
'Artifact hashes, V2.4 ledgers and V2.5C primary holdout comparison verified.'
