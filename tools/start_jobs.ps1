# Start the visco training jobs (1 Nov 2026), detached: created through WMI, they run in session 0, so closing the
# terminal or the editor does not stop them; a reboot does.
# First tools\run_nb.py eq (loads branch A, visco\nn_flow\saved\eq_AB_Aseries.pkl, in nn_flow and semiclosed_flow;
# under a minute), then tools\queue_jobs.py with the jobs.
# Jobs already running are skipped; a job whose schedule is complete only loads its checkpoint and ends.
# usage: powershell -ExecutionPolicy Bypass -File tools\start_jobs.ps1 [-Max 16] [JOB ...]
#        (defaults: at most 16 jobs at once; every training job)
# Logs: tools\headless_out\eq.log, queue.log and one <job>.log per job.
param([int]$Max = 16, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Jobs)

$proj = Split-Path -Parent $PSScriptRoot
$py = (Get-Command python -ErrorAction Stop).Source
if (Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'queue_jobs\.py' }) {
    Write-Error "A queue_jobs.py process is already running: end it first or wait for it (it would start the same jobs twice)."
    exit 1
}
if (-not $Jobs) {
    # longest first (tools\queue_jobs.py keeps these at normal priority); then the shorter ones
    $s2 = "current_powerlaw", "simple_powerlaw", "simple_powerlaw_f1", "B_linpow__C_statepow", "B_full__C_nonlinear"
    $Jobs = @("nn_flow_AB+a_plus_b", "branch", "semi:B_taupow__C_statepow:AB", "nn_flow_NODE", "fd",
              "semi:B_taupow__C_statepow:NODE", "semi:split_B_linear_C_nonlinear:AB", "semi:split_B_linear_C_nonlinear:NODE",
              "nn_flow_gd:2e-05", "nn_flow_gd:0.0002", "nn_flow_gd:0.002") + ($s2 | ForEach-Object { "semi:${_}:AB" })
}
New-Item -ItemType Directory -Force (Join-Path $proj "tools\headless_out") | Out-Null
$cmd = "cmd.exe /c `"`"$py`" -u tools\run_nb.py eq >> tools\headless_out\eq.log 2>&1 && " +
       "`"$py`" -u tools\queue_jobs.py $Max $($Jobs -join ' ') >> tools\headless_out\queue.log 2>&1`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $proj }
if ($r.ReturnValue -ne 0) { Write-Error "Win32_Process.Create returned $($r.ReturnValue)"; exit 1 }
"started (cmd pid {0}): eq, then at most {1} jobs at once: {2}" -f $r.ProcessId, $Max, ($Jobs -join ', ')
