"""The published viscoelastic model (A + B + C; checkpoints in visco/nn_flow/saved) under any diagonal (principal)
deformation, for loading scenarios other than the uniaxial compression it was trained on. NumPy float64, no jax;
checkpoints are only read. Also the pieces that ls_node.py shares (branches, kinematics, clock, integrator).

Model
  A     Arruda-Boyce spring whose mu_A, N_A come from an MLP 1-8-2 (tanh) of the standardized composition
        P_z = (P - P_CENTER) / P_SPREAD, the descriptor of B and C (27 Dec 2026; N = 1.6 + softplus, no tail),
        visco/nn_flow/saved/eq_AB_Aseries.pkl;
  B, C  the three-branch model of visco/nn_flow (checkpoint key bb3_params) with Arruda-Boyce springs,
        visco/nn_flow/saved/BB3_3branch_AB_legacyseq_Aseries__PonlyMasked6D.pkl;
  P = soft-phase (Agilus) percentage reported by Shen & Boyce (A70: 81.9); physical time (its training curves have
  |d lam / dt| = rate).
  A60 Black, held out of training, is evaluated like any composition: every branch at its P = 86.8 (p_of).
  Time integration: Radau on each sample interval, the reference the certified SDIRK2 is checked against.

Three-dimensional form. Every branch has sigma_dev = alpha(I1) dev(b), with I1 of the total stretch (A) or of the
elastic stretch (B, C):
  A     s_i = alpha_A(I1) (lam_i^2 - I1 / 3)
  B, C  F = F_e F_v, coaxial and diagonal: lam_e,i = lam_i / lam_v,i, s_i = alpha(I1e) (lam_e,i^2 - I1e / 3);
        tau = sqrt(s:s / 2); gdot = tau_f softplus(clip(g([tau_f, I1v, 0, 0, Z]), -13.8, 6)), tau_f = min(tau, cap);
        d ln lam_v,i / dt = gdot s_i / (sqrt(2) tau)   (uniaxial: sqrt(2/3) gdot sign(s), the notebooks' rule)
  Stress with sigma_3 = 0 (free face): sigma_11 = sum over the branches of (s_1 - s_3), P11 = sigma_11 / lam_1.
The uniaxial code fixes the springs' I1 dependence; the J2 coaxial flow and the absence of an I2 dependence are the
assumptions of the extension. With lam = (l, l^-1/2, l^-1/2) and lam_v,2 = lam_v,3 this is exactly the uniaxial
model (checked against the certified references of visco/certificate: ls_node.py, check 2, results/node_checks.txt).
The bound lam_v in [0.2, 1.5] of the notebooks acts on the loading direction (lam_v,1); it is never reached in
compression.
"""
from __future__ import annotations

import hashlib
import io
import math
import pickle
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]                      # the repository root
SAVED = ROOT / "visco" / "nn_flow" / "saved"
NEW_EQ = SAVED / "eq_AB_Aseries.pkl"
NEW_BC = SAVED / "BB3_3branch_AB_legacyseq_Aseries__PonlyMasked6D.pkl"

# constants of the visco notebooks (visco/certificate/model_ref.py)
SQRT2, SQRT3 = math.sqrt(2.0), math.sqrt(3.0)
P_SCALE = 225.0                       # soft tanh cap of the B, C stresses and of tau, MPa
P_CENTER, P_SPREAD = 81.822, 12.62479686965299   # z-score of P in B, C (as trained, nn_flow.ipynb)
N_MIN_BC = 1.00001
XCHAIN_MAX = 1.0 - 1e-4
LINV_EPS = 1e-6
G_MIN, G_MAX = -13.8, 6.0
TAU_TOL = 1e-12
X_LO, X_HI = math.log(0.2), math.log(1.5)

# materials: Shore A value and embeddings; P = soft-phase percentage reported by Shen & Boyce
MATERIALS = {"A30 Black": (30.0, "AgBlack", "X"), "A50 Black": (50.0, "AgBlack", "VeroWhite"),
             "A70 Black": (70.0, "AgBlack", "VeroWhite"), "A85 Grey": (85.0, "AgBlack", "VeroWhite"),
             "A95 Grey": (95.0, "AgBlack", "VeroWhite")}
P_NEW = {"A30 Black": 100.0, "A50 Black": 91.7, "A70 Black": 81.9, "A85 Grey": 74.7, "A95 Grey": 63.8}
P_HELD_OUT = {"A60 Black": 86.8}     # held out of training (phi_V = 13.2 %, Table 2 of the paper)


def p_of(material):
    """P of a trained or held-out material."""
    return {**P_NEW, **P_HELD_OUT}[material]


# ---- checkpoint reading (no jax: jax arrays -> numpy, notebook classes -> attribute stubs) ---------------------------
class _Stub:
    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            state = {**(state[0] or {}), **state[1]}
        self.__dict__.update(state if isinstance(state, dict) else {"_state": state})


def _reconstruct_array(fun, args, arr_state, aval_state):
    v = fun(*args)
    v.__setstate__(arr_state)
    return np.asarray(v)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "jax._src.array" and name == "_reconstruct_array":
            return _reconstruct_array
        if module.startswith("jax"):
            raise pickle.UnpicklingError(f"unexpected jax global {module}.{name}")
        if module in ("__main__", "multimatNODE_visco") or name in ("BB3Params", "EmbeddingParams", "BB2Params"):
            return type(name, (_Stub,), {})
        return super().find_class(module, name)


def load_ckpt(path, sha256=None):
    raw = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"sha256 mismatch: {path}")
    return _Unpickler(io.BytesIO(raw)).load()


# ---- small pieces -----------------------------------------------------------------------------------------------------
def softplus(x):
    return float(np.log1p(np.exp(-abs(x))) + max(x, 0.0))


def inv_langevin(x):
    x = min(max(x, -1.0 + LINV_EPS), 1.0 - LINV_EPS)
    return x * (3.0 - x * x) / (1.0 - x * x)


class Head:
    """tanh MLP (linear output). With `fixed`, the inputs are [n_var variables, fixed]: the fixed part is folded into
    the first bias."""

    def __init__(self, head, fixed=None, n_var=None):
        Ws = [np.asarray(W, np.float64) for W in head["Ws"]]
        bs = [np.asarray(b, np.float64) for b in head["bs"]]
        if fixed is None:
            self.W0, self.b0 = Ws[0], bs[0]
        else:
            self.W0 = Ws[0][:n_var]
            self.b0 = bs[0] + np.asarray(fixed, np.float64) @ Ws[0][n_var:]
        self.rest = list(zip(Ws[1:], bs[1:]))

    def __call__(self, v):
        h = np.asarray(v, np.float64) @ self.W0 + self.b0
        for W, b in self.rest:
            h = np.tanh(h) @ W + b
        return h


def z_bc(P):
    return np.array([0.0, (P - P_CENTER) / P_SPREAD, 0.0, 0.0, 0.0, 0.0])


def z_a(P):
    """Input of the branch-A head: the standardized P (27 Dec 2026)."""
    return np.array([(P - P_CENTER) / P_SPREAD])


# ---- branch A ----------------------------------------------------------------------------------------------------------
class BranchA:
    """Equilibrium Arruda-Boyce branch of the visco model: mu_A, N_A from the MLP 1-8-2 of P_z (27 Dec 2026).
    BranchA(ck, P), or BranchA(ck, material, P) as before (the material is not used)."""
    SETTINGS = {"n_min": 1.6, "loss": "per-material range", "n_epochs": 3000, "n_starts": 8, "descriptor": "P_z",
                "layers": [1, 8, 2]}

    def __init__(self, ck, *args):
        if ck.get("settings") != self.SETTINGS:
            raise ValueError(f"branch-A checkpoint settings {ck.get('settings')} are not those of the P_z head "
                             f"{self.SETTINGS}")
        P = float(args[-1])
        raw = Head(ck["eq_net"]["head"])(z_a(P))
        self.P = P
        self.mu = softplus(raw[0]) + 1e-6
        self.N = 1.6 + softplus(raw[1])

    def alpha(self, I1):
        lc = math.sqrt(I1 / 3.0)
        sqrtN = math.sqrt(max(self.N, 1.0))
        return (self.mu / 3.0) * (sqrtN / lc) * inv_langevin(lc / sqrtN)

    def P11(self, lam):
        I1 = float(lam @ lam)
        return self.alpha(I1) * (lam[0] ** 2 - lam[2] ** 2) / lam[0]

    def P22(self, lam):
        I1 = float(lam @ lam)
        return self.alpha(I1) * (lam[1] ** 2 - lam[2] ** 2) / lam[1]


# ---- springs and branches B, C -----------------------------------------------------------------------------------------
class SpringAB:
    def __init__(self, head_eq, Z):
        raw = Head(head_eq)(Z)
        self.mu = softplus(raw[0]) + 1e-6
        self.N = N_MIN_BC + softplus(raw[1])
        self.sqrtN = math.sqrt(max(self.N, 1.0))

    def alpha(self, I1e):
        lc = math.sqrt(I1e / 3.0)
        xc = min(max(lc / self.sqrtN, 0.0), XCHAIN_MAX)
        return (self.mu / 3.0) * (self.sqrtN / lc) * inv_langevin(xc)


class BranchBC:
    def __init__(self, spring, head_flow, Z):
        self.spring = spring
        self.g = Head(head_flow, fixed=Z, n_var=4)

    def P22(self, lam, x):
        """P22 of the branch (sigma_3 = 0)."""
        lv = np.exp(np.array([x[0], x[1], -x[0] - x[1]]))
        le = lam / lv
        I1e = float(le @ le)
        s = self.spring.alpha(I1e) * (le * le - I1e / 3.0)
        return P_SCALE * math.tanh(((s[1] - s[2]) / lam[1]) / P_SCALE)

    def evaluate(self, lam, x):
        """(P11 of the branch, d x / dt, gdot) at total stretches lam (3,) and x = (ln lam_v1, ln lam_v2)."""
        lv = np.exp(np.array([x[0], x[1], -x[0] - x[1]]))
        le = lam / lv
        I1e = float(le @ le)
        a = self.spring.alpha(I1e)
        s = a * (le * le - I1e / 3.0)
        P11 = P_SCALE * math.tanh(((s[0] - s[2]) / lam[0]) / P_SCALE)
        tau = math.sqrt(0.5 * float(s @ s))
        if tau <= TAU_TOL:
            return P11, np.zeros(2), 0.0
        tf = min(tau, lam[0] * P_SCALE / SQRT3)
        gr = float(self.g([tf, float(lv @ lv), 0.0, 0.0])[0])     # flow-network inputs [tau_f, I1v, 0, 0]
        gdot = tf * softplus(min(max(gr, G_MIN), G_MAX))
        return P11, gdot * s[:2] / (SQRT2 * tau), gdot


class Model:
    """The published visco model with Arruda-Boyce springs in B and C, at one material."""

    def __init__(self, material):
        self.material, self.P = material, p_of(material)
        eq, bc = load_ckpt(NEW_EQ), load_ckpt(NEW_BC)["bb3_params"].__dict__
        z = z_bc(self.P)
        self.A = BranchA(eq, self.P)
        self.B = BranchBC(SpringAB(bc["mlp_eqB"], z), bc["mlp_flow_B"], z)
        self.C = BranchBC(SpringAB(bc["mlp_eqC"], z), bc["mlp_flow_C"], z)


# ---- kinematics and clock ----------------------------------------------------------------------------------------------
def stretches(l1, mode, l2=None):
    """Total principal stretches for a loading-direction stretch l1 (incompressible); mode "biaxial" takes the second
    in-plane stretch l2 too (lam_3 = 1 / (l1 l2), free face sigma_3 = 0)."""
    if mode == "biaxial":
        return np.array([l1, l2, 1.0 / (l1 * l2)])
    if mode == "plane_strain":          # lam_2 = 1 (constrained), lam_3 = 1 / lam (free, sigma_3 = 0)
        return np.array([l1, 1.0, 1.0 / l1])
    if mode == "uniaxial":
        r = l1 ** -0.5
        return np.array([l1, r, r])
    if mode == "equibiaxial":           # lam_1 = lam_2 = lam, lam_3 = lam^-2 (free thickness, sigma_3 = 0)
        return np.array([l1, l1, l1 ** -2.0])
    raise ValueError(mode)


def clock(lam1, rate):
    """Physical time of a test at constant crosshead speed: |d lam / dt| = rate."""
    return np.concatenate([[0.0], np.cumsum(np.abs(np.diff(lam1))) / rate])


def _project(x, r):
    if (x[0] >= X_HI and r[0] > 0.0) or (x[0] <= X_LO and r[0] < 0.0):
        r = r.copy()
        r[0] = 0.0
    return r


def simulate(model, lam1, t, mode, rtol=1e-9, atol=1e-11, lam2=None):
    """P11 and P22 of A, B, C and the totals along a path lam1(t) (and lam2(t) in mode "biaxial"; both linear in t
    between samples), Radau on each sample interval, the stress at the end of each step; bound_hits counts the steps
    at the lam_v,1 bound."""
    lam1, t = np.asarray(lam1, float), np.asarray(t, float)
    lam2 = np.asarray(lam2, float) if lam2 is not None else np.full_like(lam1, np.nan)
    n = len(lam1)
    x0 = np.log(stretches(lam1[0], mode, lam2[0])[:2])
    xb, xc = x0.copy(), x0.copy()
    out = {k: np.zeros(n) for k in ("P_A", "P_B", "P_C", "P22_A", "P22_B", "P22_C", "lamv1_B", "lamv1_C")}
    bound = 0
    for i in range(n):
        if i > 0 and t[i] > t[i - 1]:
            ta, tb, la, lb, ma, mb = t[i - 1], t[i], lam1[i - 1], lam1[i], lam2[i - 1], lam2[i]

            def rhs(tt, X):
                f = (tt - ta) / (tb - ta)
                L = stretches(la + f * (lb - la), mode, ma + f * (mb - ma))
                return np.concatenate([_project(X[:2], model.B.evaluate(L, X[:2])[1]),
                                       _project(X[2:], model.C.evaluate(L, X[2:])[1])])

            sol = solve_ivp(rhs, (ta, tb), np.concatenate([xb, xc]), method="Radau", rtol=rtol, atol=atol)
            if not sol.success:
                raise RuntimeError(f"Radau failed at sample {i}: {sol.message}")
            xb, xc = sol.y[:2, -1].copy(), sol.y[2:, -1].copy()
            for x in (xb, xc):
                if x[0] >= X_HI - 1e-9 or x[0] <= X_LO + 1e-9:
                    bound += 1
                    x[0] = min(max(x[0], X_LO), X_HI)
        L = stretches(lam1[i], mode, lam2[i])
        out["P_A"][i] = model.A.P11(L)
        out["P_B"][i] = model.B.evaluate(L, xb)[0]
        out["P_C"][i] = model.C.evaluate(L, xc)[0]
        out["P22_A"][i], out["P22_B"][i], out["P22_C"][i] = model.A.P22(L), model.B.P22(L, xb), model.C.P22(L, xc)
        out["lamv1_B"][i], out["lamv1_C"][i] = math.exp(xb[0]), math.exp(xc[0])
    out["P_total"] = out["P_A"] + out["P_B"] + out["P_C"]
    out["P22_total"] = out["P22_A"] + out["P22_B"] + out["P22_C"]
    out["bound_hits"] = bound
    return out


def nrmse(P_model, P_data):
    """The visco notebooks' NRMSE: rmse / data range."""
    P_data = np.asarray(P_data, float)
    rng = max(float(np.ptp(P_data)), 1e-8)
    return float(np.sqrt(np.mean((np.asarray(P_model, float) - P_data) ** 2)) / rng)
