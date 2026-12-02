<#
  Verify the work on the three local branches, then (optionally) push them.

  Run from PowerShell on the Windows machine:
      cd G:\GAIA\AI\SLAI
      .\verify_and_push.ps1                 # run every test, write results to .\verify_results\, change nothing in git
      .\verify_and_push.ps1 -Push           # same, and push the three branches only if every gating check passed
      .\verify_and_push.ps1 -SkipNode       # skip the TypeScript / e2e suites (they need node_modules)

  It never pushes main, never force-pushes, and never stages or commits anything.
  Activate your Python venv first (the one that has scipy, shapely, manifold3d, trimesh, jsonschema, Pillow, pypdfium2).
  Check out each branch before running if you want its committed state tested (see the branch lines printed first).
#>
param([switch]$Push, [switch]$SkipNode)

$ErrorActionPreference = "Continue"
$root = (Resolve-Path $PSScriptRoot).Path
$out = Join-Path $root "verify_results"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$results = @()

function Step([string]$name, [string]$dir, [scriptblock]$cmd, [bool]$gate = $true, [string]$failIfFound = "") {
    Write-Host "`n=== $name" -ForegroundColor Cyan
    Push-Location $dir
    $log = Join-Path $out (($name -replace '[^A-Za-z0-9]+', '_') + ".log")
    $lines = @(& $cmd *>&1 | ForEach-Object { "$_" })
    $code = $LASTEXITCODE
    $lines | Set-Content -Path $log -Encoding UTF8
    $lines | Select-Object -Last 8
    if ($code -eq 0 -and $failIfFound -ne "" -and ($lines -match $failIfFound)) { Write-Host "(output says the step could not do its job: counted as FAIL)" -ForegroundColor Yellow; $code = 1 }
    Pop-Location
    $script:results += [pscustomobject]@{ Step = $name; ExitCode = $code; Gate = $gate; Log = $log }
}

Write-Host "Python:" (python --version) "  Node:" (node --version 2>$null)
python -c "import scipy, shapely, manifold3d, trimesh, jsonschema, PIL; print('optional geometry/IO dependencies present')"
if ($LASTEXITCODE -ne 0) { Write-Warning "Some optional dependencies are missing: tests that need them will fail or skip. Install requirements first." }

$repos = @(@{n="SLAI"; p=$root; b="claude/exact-box-split"},
           @{n="SPADRA"; p="$root\applications\SPADRA"; b="claude/layered-validation-benchmark"},
           @{n="slai_writer"; p="$root\applications\slai_writer"; b="claude/housekeeping-integration-gate"})
foreach ($r in $repos) { Write-Host ("{0,-12} on branch {1}  (work is on {2})" -f $r.n, (git -C $r.p branch --show-current), $r.b) }

# the three tests named in the original task
Step "orig-failures: animation_authoring + parametric_workflow + ModifierPreview" $root {
    python -m unittest applications.SPADRA.tests.test_animation_authoring applications.SPADRA.tests.test_parametric_workflow applications.SPADRA.tests.test_api.ModifierPreview -v
}

# SLAI kernel
Step "SLAI: SGEO box split" $root { python -m unittest tests.spatial_formats.test_box_split -v }
Step "SLAI: all spatial_formats tests" $root {
    $mods = Get-ChildItem "tests\spatial_formats" -Filter "test_*.py" | ForEach-Object { "tests.spatial_formats." + $_.BaseName }
    python -m unittest @mods
}

# SPADRA
Step "SPADRA: layered validation" $root { python -m unittest applications.SPADRA.tests.test_validation_layers -v }
Step "SPADRA: benchmark suite (60 tasks)" $root { python -m applications.SPADRA.tests.benchmark_suite --json "$out\parametric_benchmark_suite.windows.json" }
Step "SPADRA: full Python suite" "$root\applications\SPADRA" { python -m unittest discover -s tests -t ../.. }
Step "SPADRA: reconstruction evaluation (confidence calibration numbers)" $root { python -m applications.SPADRA.tests.evaluate_reconstruction } $false "failed: \['"

# SLAI Writer
Step "Writer: housekeeping" $root { python -m unittest applications.slai_writer.tests.test_housekeeping -v }
Step "Writer: full Python suite" "$root\applications\slai_writer" { python -m unittest discover -s tests -t ../.. }

# TypeScript / browser suites (need node_modules; not run anywhere yet)
if (-not $SkipNode) {
    Step "SPADRA: typecheck" "$root\applications\SPADRA" { npm run typecheck } $false
    Step "SPADRA: TS unit" "$root\applications\SPADRA" { npm test } $false
    Step "SPADRA: e2e" "$root\applications\SPADRA" { npm run test:e2e } $false
    Step "Writer: typecheck" "$root\applications\slai_writer" { npm run typecheck } $false
    Step "Writer: TS unit" "$root\applications\slai_writer" { npm test } $false
    Step "Writer: e2e" "$root\applications\slai_writer" { npm run test:e2e } $false
}

Write-Host "`n================ SUMMARY ================" -ForegroundColor Cyan
$results | ForEach-Object { "{0,-5} {1} {2}" -f $(if ($_.ExitCode -eq 0) {"PASS"} else {"FAIL"}), $_.Step, $(if ($_.Gate) {""} else {"(informational)"}) }
$results | ConvertTo-Json | Set-Content (Join-Path $out "summary.json")
$failedGates = @($results | Where-Object { $_.Gate -and $_.ExitCode -ne 0 })

if ($Push) {
    if ($failedGates.Count -gt 0) { Write-Warning "Not pushing: $($failedGates.Count) gating step(s) failed. See $out" }
    else { foreach ($r in $repos) { git -C $r.p push -u origin $r.b } }
} else {
    Write-Host "`nNothing was pushed. Re-run with -Push, or push by hand:"
    foreach ($r in $repos) { Write-Host "  git -C `"$($r.p)`" push -u origin $($r.b)" }
}
exit $failedGates.Count
