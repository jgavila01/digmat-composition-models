"""Start queued tools/run_nb.py jobs as slots free up (25 Oct 2026). Windows (the process listing uses PowerShell).
usage: python tools/queue_jobs.py MAX JOB [JOB ...]

Every 2 minutes counts the running run_nb.py jobs; while fewer than MAX run, starts the next queued job (skipped if a
process for that job already runs: never two for the same job). Each job writes tools/headless_out/<job>.log
(":" -> "__", appended). Exits when the queue is empty. Start it detached so that it survives the terminal, e.g.
through WMI as tools/start_jobs.ps1 does. Memory: about 2.5 GB of RAM per job.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
# The longest jobs keep the normal priority. The others run below normal, which their kernels inherit, so that on a
# CPU with performance and efficiency cores Windows gives the performance cores to the longest jobs first. Power
# throttling must be off for python.exe (powercfg /powerthrottling list), or every job stays on the efficiency cores.
# Measured on 2 Nov 2026 on a 24-core workstation (8 performance cores) with 16 jobs: nn_flow_NODE 156 epochs/h,
# branch 189, the two semi NODE runs about 65 at below-normal priority (the critical path), the AB runs 100-375.
# The three GD jobs (1000 epochs each, 8.5-9.1 h each when run alone) are among the longest jobs (since 4 Nov 2026).
LONGEST = ("nn_flow_AB+a_plus_b", "branch", "semi:B_taupow__C_statepow:AB", "nn_flow_NODE", "fd",
           "semi:B_taupow__C_statepow:NODE", "semi:split_B_linear_C_nonlinear:NODE",
           "nn_flow_gd:2e-05", "nn_flow_gd:0.0002", "nn_flow_gd:0.002")
PS = ("@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
      "Where-Object { $_.CommandLine -match 'run_nb\\.py' } | ForEach-Object { $_.CommandLine })")


def running_cmdlines():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", PS], capture_output=True, text=True, check=True)
    return [line for line in out.stdout.splitlines() if line.strip()]


def is_running(job, cmdlines):
    return any(line.rstrip().endswith(f"run_nb.py {job}") or f"run_nb.py {job} " in line for line in cmdlines)


def start(job):
    log = PROJ / "tools" / "headless_out" / (job.replace(":", "__") + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as handle:
        # "A+B" runs the jobs A and B one after the other in one process (B needs A finished)
        subprocess.Popen([sys.executable, "tools/run_nb.py", *job.split("+")], cwd=PROJ, stdout=handle, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                         creationflags=subprocess.CREATE_NO_WINDOW
                         | (0 if job in LONGEST else subprocess.BELOW_NORMAL_PRIORITY_CLASS))


if __name__ == "__main__":
    limit, queue = int(sys.argv[1]), list(sys.argv[2:])
    while queue:
        cmdlines = running_cmdlines()
        if len(cmdlines) < limit:
            job = queue.pop(0)
            if is_running(job, cmdlines):
                print(f"[{time.strftime('%Y-%m-%d %H:%M')}] {job}: already running, skipped", flush=True)
            else:
                start(job)
                print(f"[{time.strftime('%Y-%m-%d %H:%M')}] {job}: started ({len(cmdlines) + 1} running)", flush=True)
            time.sleep(20)
            continue
        time.sleep(120)
    print(f"[{time.strftime('%Y-%m-%d %H:%M')}] queue empty", flush=True)
