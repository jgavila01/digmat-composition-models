"""Paths of the certificate. Every path is relative to the project root: the first folder at or above this file that
holds hyper/ and visco/ (the rule of the notebooks)."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _project_root(start):
    for p in (start, *start.parents):
        if (p / "hyper").is_dir() and (p / "visco").is_dir():
            return p
    raise RuntimeError(f"no folder at or above {start} holds hyper/ and visco/")


ROOT = _project_root(HERE)
VISCO = ROOT / "visco"
INTEGRATOR = VISCO / "bc_integrator.py"        # the code under test
DATA = ROOT / "data_visco" / "training" / "UC_visco_ALL_AgVe_MULTI_physical_time.npz"
REFS = HERE / "refs"                           # reference solutions (generated, git-ignored)
RUNS = HERE / "runs"                           # integrator outputs and full test records (generated, git-ignored)
RESULTS = HERE / "results"                     # summaries of the last run (committed)


def rel(path):
    """Project-relative POSIX form of a path, as recorded in logs and results."""
    return Path(path).resolve().relative_to(ROOT).as_posix()


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()
