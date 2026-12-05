# Samples system CPU utilisation, the finder's CPU use and GPU utilisation every $Interval
# seconds into a CSV (for the CPU/GPU overlap report). Stops when $StopFile exists.
param(
    [string]$Out = "C:\cosmo-runs\exp-3d\analysis_3d\util_log.csv",
    [int]$Interval = 10,
    [string]$StopFile = "C:\cosmo-scratch\3d\STOP_FINDER"
)
New-Item -ItemType Directory -Force (Split-Path $Out) | Out-Null
if (-not (Test-Path $Out)) { "unix_time,cpu_total_pct,finder_cpu_pct,finder_running,sim_running,gpu_util_pct,gpu_mem_mib" | Out-File -Encoding ascii $Out }
$ncores = [Environment]::ProcessorCount
$prev = $null
while (-not (Test-Path $StopFile)) {
    $t = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
    $cpu = ""
    try { $cpu = [math]::Round((Get-Counter '\Processor(_Total)\% Processor Time' -ErrorAction Stop).CounterSamples[0].CookedValue, 1) } catch {}
    $f = Get-Process subfind3d -ErrorAction SilentlyContinue | Select-Object -First 1
    $fcpu = ""
    if ($f) {
        $now = @{ t = $t; c = $f.TotalProcessorTime.TotalSeconds }
        if ($prev -and $now.t -gt $prev.t) { $fcpu = [math]::Round(100.0 * ($now.c - $prev.c) / (($now.t - $prev.t) * $ncores), 1) }
        $prev = $now
    } else { $prev = $null }
    $sim = [int]([bool](Get-Process cosmo3d -ErrorAction SilentlyContinue))
    $g = ""; $gm = ""
    try {
        $q = (& nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        if ($q) { $p = $q.Split(","); $g = $p[0].Trim(); $gm = $p[1].Trim() }
    } catch {}
    "$t,$cpu,$fcpu,$([int][bool]$f),$sim,$g,$gm" | Out-File -Append -Encoding ascii $Out
    Start-Sleep -Seconds $Interval
}
