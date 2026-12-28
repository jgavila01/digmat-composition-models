"""Registry of the 14 certified visco models (checkpoints read only, no jax) -> model_ref branch objects.

    MODELS[key] = {"family": "semi" | "nnflow", "ckpt": checkpoint path relative to the project root,
                   "pkey": key of the parameter tree in the pickle, "mode_B", "mode_C": spring ("AB" | "NODE" | "FD"),
                   "kinetics": semi flow-law family or None, "use_C": bool}
    build(key, material) -> dict(eq=EqBranch, B=branch, C=branch or ZeroBranch, family=...)
        material: a training material or A60 Black (held out of training; 27 Dec 2026: every branch at its P,
        model_ref.p_of)

Twelve of the models were checked pointwise against the notebooks' own JAX evaluation (max relative difference
1.4e-11); nn_flow NODE and AB_branch_barrier ("Barrier-B only": nn_flow AB trained with a barrier penalty, same forward
model) complete the 14.
"""
import os

import ckpt_np
import model_ref as M
from paths import ROOT, md5

SEMI_DIR = "visco/semiclosed_flow/saved/"
NN_DIR = "visco/nn_flow/saved/"
# Branch A (27 Dec 2026): every family reads the A of nn_flow, the P_z head that the semiclosed notebook reads too
# (until then each family read its own copy of the former head)
EQ_PATH = NN_DIR + "eq_AB_Aseries.pkl"
EQ_CKPT = {"semi": EQ_PATH, "nnflow": EQ_PATH}

MODELS = {}
for _kin in M.SEMI_KINETICS:
    MODELS[f"semi_AB__{_kin}"] = {"family": "semi", "ckpt": SEMI_DIR + f"BB3_3branch_AB__{_kin}.pkl", "pkey": "bb3_params",
                                  "mode_B": "AB", "mode_C": "AB", "kinetics": _kin, "use_C": True}
for _kin in ("split_B_linear_C_nonlinear", "B_taupow__C_statepow"):
    MODELS[f"semi_NODE__{_kin}"] = {"family": "semi", "ckpt": SEMI_DIR + f"BB3_3branch_NODE__{_kin}.pkl",
                                    "pkey": "bb3_params", "mode_B": "NODE", "mode_C": "NODE", "kinetics": _kin,
                                    "use_C": True}
MODELS["nnflow_AB"] = {"family": "nnflow", "ckpt": NN_DIR + "BB3_3branch_AB_legacyseq_Aseries__PonlyMasked6D.pkl",
                       "pkey": "bb3_params", "mode_B": "AB", "mode_C": "AB", "kinetics": None, "use_C": True}
MODELS["AplusB_AB"] = {"family": "nnflow", "ckpt": NN_DIR + "BB2_EQplusB_AB_legacyseq_Aseries__PonlyMasked6D.pkl",
                       "pkey": "bb3_params_bonly", "mode_B": "AB", "mode_C": None, "kinetics": None, "use_C": False}
MODELS["FD_BC"] = {"family": "nnflow", "ckpt": "visco/nn_flow/FD_branches/FD_BRANCH_PARAMS.pkl", "pkey": "FD-B+C",
                   "mode_B": "FD", "mode_C": "FD", "kinetics": None, "use_C": True}
MODELS["nnflow_NODE"] = {"family": "nnflow", "ckpt": NN_DIR + "BB3_3branch_NODE_legacyseq_Aseries__PonlyMasked6D.pkl",
                         "pkey": "bb3_params", "mode_B": "NODE", "mode_C": "NODE", "kinetics": None, "use_C": True}
MODELS["barrier_AB"] = {"family": "nnflow", "ckpt": "visco/nn_flow/AB_branch_barrier/BRANCH_BARRIER_PARAMS.pkl",
                        "pkey": "Barrier-B only", "mode_B": "AB", "mode_C": "AB", "kinetics": None, "use_C": True}

SEMI_KEYS = [k for k in MODELS if k.startswith("semi_")]
NN_KEYS = ["nnflow_AB", "AplusB_AB", "FD_BC", "nnflow_NODE", "barrier_AB"]

_CACHE = {}


def ckpt_path(key):
    return ROOT / MODELS[key]["ckpt"]


def ckpt_md5(key):
    return md5(ckpt_path(key))


def load_params(key):
    if key not in _CACHE:
        spec = MODELS[key]
        path = ckpt_path(key)
        obj = ckpt_np.load(path)
        meta = obj.get("meta", {}) if isinstance(obj, dict) else {}
        _CACHE[key] = (obj[spec["pkey"]], meta, os.path.getmtime(path))
    return _CACHE[key]


_EQ = {}


def load_eq(family):
    path = ROOT / EQ_CKPT[family]
    if path not in _EQ:
        _EQ[path] = ckpt_np.load(path)
    return _EQ[path]


def eq_ckpt_md5(key):
    """md5 of the branch-A checkpoint of a model (refs/<model>.json, checked by score.ref_info; 27 Dec 2026)."""
    return md5(ROOT / EQ_CKPT[MODELS[key]["family"]])


def _spring(mode, branch, params, Z, family):
    p = params.__dict__
    if mode == "AB":
        return M.SpringAB(p["mlp_eq" + branch], Z)
    if mode == "FD":
        return M.SpringFD(p["mlp_eq" + branch], Z)
    if mode == "NODE":
        cls = M.SpringNODEsemi if family == "semi" else M.SpringNODEnn
        return cls(p["mlp_alpha_flow_" + branch], p["mlp_alpha_" + branch], Z)
    raise ValueError(mode)


def build(key, material):
    spec = MODELS[key]
    params, meta, _ = load_params(key)
    Z = M.zhat_visco(M.p_of(material))
    out = {"family": spec["family"], "eq": M.EqBranch(load_eq(spec["family"]), material), "key": key}
    for br in ("B", "C"):
        mode = spec["mode_" + br]
        if br == "C" and not spec["use_C"]:
            out[br] = M.ZeroBranch()
            continue
        spring = _spring(mode, br, params, Z, spec["family"])
        if spec["family"] == "semi":
            out[br] = M.SemiBranch(br, spring, M.SemiFlow(spec["kinetics"], br, params, Z))
        else:
            out[br] = M.NNFlowBranch(br, spring, params.__dict__["mlp_flow_" + br], Z)
    return out
