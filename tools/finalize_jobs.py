"""Final runs of the visco notebooks after training (2 Nov 2026). Windows; start it detached (WMI) like queue_jobs.py.
usage: python tools/finalize_jobs.py ["YYYY-MM-DD HH:MM"]   (training round start; default: now)

Every 2 minutes reads the job logs in tools/headless_out ("[date] JOB: start / OK / FAILED", written by run_nb.py) and
starts each final run (tools/run_nb.py runall:NAME) once every job it reads has finished OK in this round (log lines
from the given time on). A FAILED job blocks the final runs that need it. Exits when every final run has ended or is
blocked; its log, tools/headless_out/finalize.log, then ends with "finalize: done".
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "tools" / "headless_out"
SEMI = ["semi:B_taupow__C_statepow:AB", "semi:B_taupow__C_statepow:NODE", "semi:split_B_linear_C_nonlinear:AB",
        "semi:split_B_linear_C_nonlinear:NODE"] + [f"semi:{f}:AB" for f in ("current_powerlaw", "simple_powerlaw",
                                                                            "simple_powerlaw_f1", "B_linpow__C_statepow",
                                                                            "B_full__C_nonlinear")]
GD = ["nn_flow_gd:2e-05", "nn_flow_gd:0.0002", "nn_flow_gd:0.002"]
# final run: the jobs it needs (order of tools/run_nb.py: AB_branch_barrier before nn_flow before nn_flow_A_plus_B)
FINAL = {
    "runall:barrier_function": [],
    "runall:FD_branches": ["fd"],
    "runall:AB_branch_barrier": ["branch"],
    "runall:semiclosed_flow": SEMI,
    "runall:nn_flow": ["nn_flow_NODE", "nn_flow_AB", *GD, "runall:AB_branch_barrier"],
    "runall:nn_flow_A_plus_B": ["a_plus_b", "runall:nn_flow"],
}
LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d)\] (\S+): (start|OK|FAILED)\b")   # not "started" (queue logs)


def states(since):
    """{job: "start" | "OK" | "FAILED"}: the last state of each job logged from since on."""
    last = {}
    for log in OUT.glob("*.log"):
        for k, line in enumerate(log.read_text(encoding="utf-8", errors="replace").splitlines()):
            m = LINE.match(line)
            if m and m.group(1) >= since and (m.group(2) not in last or (m.group(1), k) > last[m.group(2)][0]):
                last[m.group(2)] = ((m.group(1), k), m.group(3))
    return {job: state for job, (_, state) in last.items()}


def start(job):
    log = OUT / (job.replace(":", "__") + ".log")
    with open(log, "a", encoding="utf-8") as handle:
        subprocess.Popen([sys.executable, "-u", "tools/run_nb.py", job], cwd=PROJ, stdout=handle, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                         creationflags=subprocess.CREATE_NO_WINDOW)


if __name__ == "__main__":
    since = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%Y-%m-%d %H:%M")
    print(f"[{time.strftime('%Y-%m-%d %H:%M')}] finalize: waiting for the training jobs logged since {since}", flush=True)
    started = set()
    while True:
        st = states(since)
        blocked = set()
        for _ in FINAL:   # a FAILED job blocks its dependents, and theirs
            blocked |= {j for j, needs in FINAL.items() if any(st.get(n) == "FAILED" or n in blocked for n in needs)}
        for job, needs in FINAL.items():
            if job not in started and job not in st and job not in blocked and all(st.get(n) == "OK" for n in needs):
                start(job)
                started.add(job)
                print(f"[{time.strftime('%Y-%m-%d %H:%M')}] {job}: started", flush=True)
        if all(st.get(j) in ("OK", "FAILED") or j in blocked for j in FINAL):
            for j in FINAL:
                print(f"    {j}: {'blocked by a failed job' if j in blocked else st.get(j)}", flush=True)
            print(f"[{time.strftime('%Y-%m-%d %H:%M')}] finalize: done", flush=True)
            break
        time.sleep(120)
