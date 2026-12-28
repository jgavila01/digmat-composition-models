"""Headless runs of the visco notebooks (1 Nov 2026). usage: python tools/run_nb.py JOB [JOB ...]   (one after the other)

TRAINING JOBS (a trimmed copy of the notebook: its setup cells and the training cells)
  eq              loads A, visco/nn_flow/saved/eq_AB_Aseries.pkl, in visco/nn_flow/nn_flow.ipynb, then in
                  visco/semiclosed_flow/semiclosed_flow.ipynb (setup up to A6); it stops if the file is missing or was
                  trained with other settings. Every other job reads this file. 27 Dec 2026: the notebooks only read A
                  (EQ_READ_ONLY = True). To retrain it, set EQ_READ_ONLY = False (cell A0.1) and RETRAIN_EQ = True
                  (cell A6) in nn_flow.ipynb; the retraining keeps the published embeddings frozen (the B/C checkpoints
                  check their md5).
  nn_flow_NODE    nn_flow.ipynb: setup + A9.config / A9.preflight / A9.new / A9.run_to_target, energy NODE
  nn_flow_AB      the same with ALPHA_MODE_B = ALPHA_MODE_C = "AB"
  nn_flow_gd      nn_flow.ipynb: setup + the learning-rate sweep of Fig. S-D1 B (cell GD.LR-SWEEP-LOSS-ABLATION), all
                  9 runs one after the other, then the comparison files
  nn_flow_gd:LR   the three runs of one learning rate (2e-05, 0.0002 or 0.002); the three jobs run in parallel and the
                  comparison is written later by the notebook's own run (runall:nn_flow), which reuses the runs
  a_plus_b        nn_flow_A_plus_B.ipynb: the A + B-only training (B1-B3, TRAIN_BONLY = True). Needs nn_flow_AB finished.
  semi            semiclosed_flow.ipynb: setup + A9.config / A9.new / A9.run_all_families (every run of FAMILY_RUNS)
  semi:FAMILY:ENERGY   one family and one energy (AB or NODE), e.g. semi:split_B_linear_C_nonlinear:AB; different
                  families/energies write different files, so several can run at the same time (never the same twice).
  branch, fd      AB_branch_barrier.ipynb / FD_branches.ipynb: setup + controls + training cells (up to "TRAIN / RESUME")
FINAL RUNS (the whole notebook in its folder; on success the executed notebook replaces the original)
  runall:NAME     NAME = nn_flow, nn_flow_A_plus_B, AB_branch_barrier, FD_branches, barrier_function (visco/nn_flow),
                  semiclosed_flow (visco/semiclosed_flow), multimatNODE_training or LMO_Aseries_Ponly_fair_5fold_ready
                  (hyper/multimatNODE_BoyceData_Josue: they load their saved models, nothing is retrained), or
                  convert_equilibrium_curves (writes hyper/DataConverted, read by the two hyper notebooks: run it
                  first). Order: AB_branch_barrier before nn_flow (its A60 metrics CSV is read by the nn_flow bar
                  charts), nn_flow before nn_flow_A_plus_B. Every run writes its paper figures to paper_figures/.

Every training job resumes: the schedules are absolute epoch targets read from the histories, so an interrupted job
continues from its last checkpoint when it is started again. Executed copies go to tools/headless_out/.
Memory: about 1.5-2.5 GB per job.
"""
import copy
import shutil
import sys
import time
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "tools" / "headless_out"
NN = PROJ / "visco" / "nn_flow"
SC = PROJ / "visco" / "semiclosed_flow"
NN_FLOW = NN / "nn_flow.ipynb"
A_PLUS_B = NN / "nn_flow_A_plus_B.ipynb"
SEMI = SC / "semiclosed_flow.ipynb"
SIDE = {"branch": NN / "AB_branch_barrier.ipynb", "fd": NN / "FD_branches.ipynb"}
HYPER = PROJ / "hyper" / "multimatNODE_BoyceData_Josue"
RUNALL = {p.stem: p for p in (NN_FLOW, A_PLUS_B, SIDE["branch"], SIDE["fd"], NN / "barrier_function.ipynb", SEMI,
                              HYPER / "multimatNODE_training.ipynb", HYPER / "LMO_Aseries_Ponly_fair_5fold_ready.ipynb",
                              HYPER / "convert_equilibrium_curves.ipynb")}
SEMI_FAMILIES = ("split_B_linear_C_nonlinear", "B_taupow__C_statepow", "current_powerlaw", "simple_powerlaw",
                 "simple_powerlaw_f1", "B_linpow__C_statepow", "B_full__C_nonlinear")
A9_HEADS = ["# === Cell A9.config", "# === Cell A9.preflight", "# === Cell A9.new", "# === Cell A9.run_to_target"]


def starts(c, head):
    return c.source.lstrip().startswith(head)


def trimmed(path, heads_after, setup):
    nb = nbf.read(path, as_version=4)
    keep = [copy.deepcopy(nb.cells[i]) for i in setup]
    for head in heads_after:
        hits = [c for c in nb.cells if starts(c, head)]
        assert len(hits) == 1, (head, len(hits))
        keep.append(copy.deepcopy(hits[0]))
    nb.cells = keep
    return nb


def setup_cells(path, stop, skip=(), inclusive=False, start=2):
    """Indices start .. the first cell that starts with stop (or holds it in its first 300 characters), without the
    cells that start with one of skip. Found by title, not by index."""
    cells = nbf.read(path, as_version=4).cells
    end = next(i for i, c in enumerate(cells) if starts(c, stop) or stop in c.source[:300])
    return [i for i in range(start, end + (1 if inclusive else 0)) if not starts(cells[i], tuple(skip))]


def set_mode(nb, mode):
    cfg = next(c for c in nb.cells if starts(c, "# === Cell A7.config"))
    old = 'ALPHA_MODE_B = "NODE"\nALPHA_MODE_C = "NODE"'
    assert old in cfg.source
    cfg.source = cfg.source.replace(old, f'ALPHA_MODE_B = "{mode}"\nALPHA_MODE_C = "{mode}"', 1)


def build(job):
    """(notebooks to execute in turn: [(nb, working folder)], file the executed notebook replaces on success or None)"""
    if job == "eq":
        return [(trimmed(p, [], setup_cells(p, "# === Cell A6.check" if p == NN_FLOW else "# === Cell A6.b", inclusive=False)), p.parent)
                for p in (NN_FLOW, SEMI)], None
    if job in ("nn_flow_NODE", "nn_flow_AB"):
        nb = trimmed(NN_FLOW, A9_HEADS, setup_cells(NN_FLOW, "# %% [Cell GD.LR-SWEEP"))
        set_mode(nb, job.split("_")[-1])
        return [(nb, NN)], None
    if job == "nn_flow_gd" or job.startswith("nn_flow_gd:"):
        nb = trimmed(NN_FLOW, ["# %% [Cell GD.LR-SWEEP"], setup_cells(NN_FLOW, "# %% [Cell GD.LR-SWEEP"))
        if job != "nn_flow_gd":   # one learning rate: its three runs (the comparison is written by the full run)
            nb.cells.insert(0, nbf.v4.new_code_cell(f"GD_RUN_LEARNING_RATES = ({float(job.split(':', 1)[1])!r},)"))
        return [(nb, NN)], None
    if job == "a_plus_b":
        nb = trimmed(A_PLUS_B, ["# === Cell A9.config", "# === Cell A9.preflight", "# === Cell A9.new", "# === Cell B1.config",
                                "# === Cell B2.core", "# === Cell B3.train"],
                     setup_cells(A_PLUS_B, "# %% [Cell GD.LR-SWEEP", start=1))   # cell 1: the switches S0
        nb.cells.insert(0, nbf.v4.new_code_cell("TRAIN_BONLY = True   # tools/run_nb.py a_plus_b: train the A + B-only model"))
        return [(nb, NN)], None
    if job == "semi" or job.startswith("semi:"):
        nb = trimmed(SEMI, ["# === Cell A9.config", "# === Cell A9.new", "# === Cell A9.run_all_families"],
                     setup_cells(SEMI, "# === Cell A8.2_diag_bb3", ("# === Cell A6.b",)))
        if job != "semi":
            _, family, mode = job.split(":")
            if family not in SEMI_FAMILIES or mode not in ("AB", "NODE"):
                raise ValueError(f"{job}: family one of {SEMI_FAMILIES}, energy AB or NODE")
            exp0 = next(c for c in nb.cells if starts(c, "# === Cell EXP.0"))
            old = "\napply_bb3_experiment(EXPERIMENTS_BB3[4])\n"
            assert exp0.source.count(old) == 1
            exp0.source = exp0.source.replace(old, f'\napply_bb3_experiment(EXPERIMENTS_BB3_BY_NAME["{family}"])\n')
            exp0.source += (f'\n# tools/run_nb.py {job}: this family and energy only\n'
                            f'RUN_ALPHA_MODE = "{mode}"\nFAMILY_RUNS = [("{family}", "{mode}")]\n')
        return [(nb, SC)], None
    if job in SIDE:
        p = SIDE[job]
        return [(trimmed(p, [], setup_cells(p, "TRAIN / RESUME", inclusive=True)), NN)], None
    if job.startswith("runall:"):
        p = RUNALL[job.split(":", 1)[1]]
        return [(nbf.read(p, as_version=4), p.parent)], p
    raise ValueError(job)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for job in sys.argv[1:]:
        runs, replace = build(job)
        t0 = time.time()
        print(f"[{time.strftime('%Y-%m-%d %H:%M')}] {job}: start", flush=True)
        status = "OK"
        for k, (nb, cwd) in enumerate(runs):
            out = OUT / f"{job.replace(':', '__')}{'_' + str(k) if len(runs) > 1 else ''}_out.ipynb"
            try:
                ExecutePreprocessor(timeout=None, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(cwd)}})
            except Exception as e:  # keep the partial notebook for inspection
                status = f"FAILED: {type(e).__name__}: {str(e)[-3000:]}"
            nbf.write(nb, out)
            if status != "OK":
                break
        if replace is not None and status == "OK":
            shutil.copy2(out, replace)
            status += f" (executed notebook written to {replace.relative_to(PROJ)})"
        print(f"[{time.strftime('%Y-%m-%d %H:%M')}] {job}: {status} | {(time.time() - t0) / 3600:.2f} h", flush=True)
