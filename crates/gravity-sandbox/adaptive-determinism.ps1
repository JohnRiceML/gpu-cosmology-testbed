# Adaptive-step run-to-run determinism check (complements --determinism-test, which uses fixed
# steps): runs the control settings (base experiment: --base-norm, 6144^2 lattice, mesh 4096,
# eps 0.026042, eta 0.025, dln a floor 0.001, seed 1, CDM) with ADAPTIVE CFL steps from a_init to
# a = 0.1 twice and requires byte-identical snap_a0.100.bin and pk.csv.  Exit code 0 = identical.
#
#   powershell -File adaptive-determinism.ps1 [-Exe <gravity_sandbox.exe>] [-Scratch <dir>] [-AFinal 0.1]
param(
  [string]$Exe = 'D:\cargo-target\rustgames\release\gravity_sandbox.exe',
  [string]$Scratch = 'C:\cosmo-scratch\determinism-adaptive',
  [string]$AFinal = '0.1'
)
$ErrorActionPreference = 'Stop'
$wd = $PSScriptRoot
$hashes = @()
foreach ($r in 1, 2) {
  $dir = Join-Path $Scratch "run$r"
  if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
  New-Item -ItemType Directory -Force $dir | Out-Null
  $simArgs = "--experiment --background --exp-models cdm --base-norm --exp-dir `"$dir`" --pair-id determinism-adaptive --a-final $AFinal"
  $t0 = Get-Date
  $p = Start-Process -FilePath $Exe -ArgumentList $simArgs -WorkingDirectory $wd -RedirectStandardOutput "$dir.out.txt" -RedirectStandardError "$dir.err.txt" -PassThru
  $null = $p.Handle
  $p.WaitForExit()
  $m = Join-Path $dir 'cdm'
  if (-not (Test-Path (Join-Path $m 'COMPLETE'))) { Write-Output "run $r did not complete (exit $($p.ExitCode)); see $dir.out.txt"; exit 2 }
  $sum = (Get-Content (Join-Path $m 'run.log') | Where-Object { $_ -match 'summary:' } | Select-Object -Last 1)
  $snap = Get-ChildItem $m -Filter 'snap_*.bin'
  $h = [ordered]@{}
  foreach ($f in @($snap) + @(Get-Item (Join-Path $m 'pk.csv'))) { $h[$f.Name] = (Get-FileHash $f.FullName -Algorithm SHA256).Hash }
  $hashes += , $h
  Write-Output ("run {0}: {1:F1} min; {2}" -f $r, ((Get-Date) - $t0).TotalMinutes, $sum)
  foreach ($k in $h.Keys) { Write-Output "  $k $($h[$k])" }
}
$same = ($hashes[0].Count -eq $hashes[1].Count) -and ($hashes[0].Count -ge 2)
foreach ($k in $hashes[0].Keys) { if ($hashes[0][$k] -ne $hashes[1][$k]) { $same = $false; Write-Output "DIFFERS: $k" } }
if ($same) { Write-Output "adaptive determinism: snapshots and pk.csv byte-identical"; exit 0 }
Write-Output "adaptive determinism: FAILED"; exit 1
