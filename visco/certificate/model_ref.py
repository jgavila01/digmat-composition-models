"""Float64 NumPy replica of the B/C branches (and the equilibrium branch A) of the visco notebooks, written from the
notebook cells listed below. No jax import: checkpoints are read with ckpt_np (read-only).

Two families of B/C models:
  "semi"   visco/semiclosed_flow/semiclosed_flow.ipynb, cells A7_core, A7.6 (7 flow laws), A7.1
  "nnflow" visco/nn_flow/{nn_flow, nn_flow_A_plus_B, AB_branch_barrier, FD_branches}.ipynb, cells A7_core, A7.1
Springs: "AB" (Arruda-Boyce, both families), "NODE" (two different NODE springs: semi and nnflow), "FD" (nnflow only).
Branch A (cells A3, A4 of every notebook; 27 Dec 2026): Arruda-Boyce with mu_A, N_A from an MLP 1-8-2 (tanh) of the
standardized composition P_z = (P - P_VISCO_CENTER) / P_VISCO_SCALE, the descriptor of B and C; both families read it
from visco/nn_flow/saved/eq_AB_Aseries.pkl (models.py). A60 Black, held out of training, is evaluated like any
composition: every branch at its P (p_of).

A branch object exposes, at a macro-step context (loading flag, sign_macro) fixed per data step:
  rate(lam, x)            dx/dt, x = ln lam_v  (the exact right-hand side of the model, with the model's own
                          projections / clips of the RHS evaluation: floor + lam_v clip (semi), FLOW_CAP, x_chain clamp,
                          tau_flow cap and G clip (nnflow), ...)
  stress(lam, x)          branch P11 at (lam, lam_v = e^x), as the notebook reports it (end-of-step state)
  diag(lam, x)            dict with every intermediate quantity and the activity of each clip
"""
import math

import numpy as np

from paths import DATA  # data_visco/training/UC_visco_ALL_AgVe_MULTI_physical_time.npz

SQRT2_3 = math.sqrt(2.0 / 3.0)
SQRT3 = math.sqrt(3.0)

# ---- constants of the notebooks (identical in every notebook unless stated) -------------------------------------
LAMV_MIN, LAMV_MAX = 0.2, 1.5
X_LO, X_HI = math.log(LAMV_MIN), math.log(LAMV_MAX)
DT_TOL = 1e-10          # semi: dt > DT_TOL integrates; dlam_dt threshold for loading / sign (both families)
TAU_TOL = 1e-12
P_SCALE = 225.0         # semi: cell A0.2; nnflow: A0.2 "auto" = 25 ceil(max(100, 1.5 max|P11|) / 25) = 225
FLOW_CAP = 5.0          # semi only (A7.6 _clip_gamma); nnflow defines it but never uses it in A7.1
X_EPS, EXP_CAP, TAU_REF, F_MIN = 1e-12, 60.0, 1.0, 1e-6
C_CLIP = 30.0
XCHAIN_MAX = 1.0 - 1e-4  # AB x_chain clamp (both families)
LINV_EPS = 1e-6
N_MIN_AB = 1.00001       # N_MIN_AB_B = N_MIN_AB_C, every notebook (meta n_min_ab_B/C of every checkpoint)
G_CLIP_MIN, G_CLIP_MAX = -13.8, 6.0   # nnflow flow head
NODE_STEPS = {"semi": 12, "nnflow": 16}
FD_EPS, FD_EXP_ARG_CAP = 1e-6, 40.0
EQ_N_MIN = 1.6
EQ_DESCRIPTOR, EQ_LAYERS = "P_z", (1, 8, 2)   # branch-A head (27 Dec 2026), checked against the checkpoint
P_VISCO_CENTER, P_VISCO_SCALE = 81.822, 12.62479686965299

MATERIALS = ["A30 Black", "A50 Black", "A70 Black", "A85 Grey", "A95 Grey"]
RATES = ["0p001ps", "0p01ps", "0p1ps", "0p5ps"]
# P = soft-phase (Agilus) percentage reported by Shen & Boyce, the only material input of every branch (27 Dec 2026:
# the Shore A value and the q1/q2 embedding names, inputs of the former branch-A head, removed)
MATERIAL_META = {
    "A30 Black": {"P": 100.00},
    "A50 Black": {"P": 91.70},
    "A70 Black": {"P": 81.90},
    "A85 Grey": {"P": 74.70},
    "A95 Grey": {"P": 63.80},
}
P_HELD_OUT = {"A60 Black": 86.8}     # held out of training (phi_V = 13.2 %, Table 2 of the paper)


def p_of(material):
    """P of a training material (MATERIAL_META) or of a held-out one (P_HELD_OUT)."""
    if material in MATERIAL_META:
        return MATERIAL_META[material]["P"]
    return P_HELD_OUT[material]


# ---- scalar helpers ------------------------------------------------------------------------------------------------
def softplus(x):
    x = float(x)
    return math.log1p(math.exp(-abs(x))) + max(x, 0.0)


def softplus_np(x):
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def lam_chain(l):
    return math.sqrt((l * l + 2.0 / l) / 3.0)


def inv_langevin(x):
    x = min(max(x, -1.0 + LINV_EPS), 1.0 - LINV_EPS)
    return x * (3.0 - x * x) / (1.0 - x * x)


def pzp(x, p):
    """_pow_pos_zero_preserving of A7.6: exp(clip(p ln(max(x,0) + 1e-12))) - exp(clip(p ln 1e-12))."""
    x = max(x, 0.0)
    a = min(max(p * math.log(x + X_EPS), -EXP_CAP), EXP_CAP)
    b = min(max(p * math.log(X_EPS), -EXP_CAP), EXP_CAP)
    return math.exp(a) - math.exp(b)


def pzp_info(x, p):
    x = max(x, 0.0)
    a_raw = p * math.log(x + X_EPS)
    return a_raw > EXP_CAP or a_raw < -EXP_CAP


def mlp_np(head, x):
    h = np.asarray(x, dtype=np.float64)
    Ws, bs = head["Ws"], head["bs"]
    for i, (W, b) in enumerate(zip(Ws, bs)):
        h = h @ np.asarray(W, dtype=np.float64) + np.asarray(b, dtype=np.float64)
        if i < len(Ws) - 1:
            h = np.tanh(h)
    return h


class ScalarMLP:
    """tanh MLP head with n_var scalar inputs in front and a fixed tail (precomputed into the first bias)."""

    def __init__(self, head, n_var, fixed=None):
        Ws = [np.asarray(W, dtype=np.float64) for W in head["Ws"]]
        bs = [np.asarray(b, dtype=np.float64) for b in head["bs"]]
        self.Wv = [Ws[0][i].copy() for i in range(n_var)]
        b1 = bs[0].copy()
        if fixed is not None and Ws[0].shape[0] > n_var:
            b1 = b1 + np.asarray(fixed, dtype=np.float64) @ Ws[0][n_var:]
        self.b1 = b1
        self.rest = list(zip(Ws[1:], bs[1:]))

    def __call__(self, *v):
        h = self.b1
        for vi, w in zip(v, self.Wv):
            h = h + vi * w
        n = len(self.rest)
        for i, (W, b) in enumerate(self.rest):
            h = np.tanh(h)
            h = h @ W + b
        return float(h[0])


def zhat_visco(P):
    return np.array([0.0, (P - P_VISCO_CENTER) / P_VISCO_SCALE, 0.0, 0.0, 0.0, 0.0])


def zhat_eq(P):
    """Input of the branch-A head (27 Dec 2026): [P_z], the standardized P of zhat_visco."""
    return np.array([(P - P_VISCO_CENTER) / P_VISCO_SCALE])


# ---- springs ---------------------------------------------------------------------------------------------------------
class SpringAB:
    """alpha_AB_from_features_branch (use_tail False): (mu/3)(sqrtN/lc) Linv(clip(lc/sqrtN, 0, 1-1e-4))."""
    kind = "AB"

    def __init__(self, head_eq, Z, n_min=N_MIN_AB):
        raw = mlp_np(head_eq, Z)
        self.mu = softplus(raw[0]) + 1e-6
        self.N = n_min + softplus(raw[1])
        self.sqrtN = math.sqrt(max(self.N, 1.0))

    def alpha(self, lam_e):
        lc = lam_chain(lam_e)
        xr = lc / self.sqrtN
        xc = min(max(xr, 0.0), XCHAIN_MAX)
        return (self.mu / 3.0) * (self.sqrtN / lc) * inv_langevin(xc)

    def info(self, lam_e):
        xr = lam_chain(lam_e) / self.sqrtN
        return {"x_chain": xr, "xchain_clamp": xr > XCHAIN_MAX}

    def params(self):
        return {"mu": self.mu, "N": self.N}


class SpringNODEsemi:
    """semiclosed A7_core: alpha = 2 (y(1) + softplus(E(Z))) + 1e-6, y' = g y with g = 10 tanh(f(y, Z)/10),
    12 explicit Euler steps, y(0) = max(I1e - 3, 0) + 1e-12, y clipped to [1e-12, 1e6] after each step."""
    kind = "NODE"

    def __init__(self, head_flow, head_off, Z, n_steps=NODE_STEPS["semi"]):
        self.f = ScalarMLP(head_flow, 1, Z)
        self.c = softplus(mlp_np(head_off, Z)[0])
        self.n = n_steps
        self.h = 1.0 / float(n_steps)

    def y1(self, I1e):
        y = max(I1e - 3.0, 0.0) + 1e-12
        clipped = False
        for _ in range(self.n):
            g = 10.0 * math.tanh(self.f(y) / 10.0)
            yn = y + self.h * (g * y)
            if yn < 1e-12 or yn > 1e6:
                clipped = True
            y = min(max(yn, 1e-12), 1e6)
        return y, clipped

    def alpha(self, lam_e):
        I1e = lam_e * lam_e + 2.0 / lam_e
        return 2.0 * (self.y1(I1e)[0] + self.c) + 1e-6

    def info(self, lam_e):
        I1e = lam_e * lam_e + 2.0 / lam_e
        return {"node_yclip": self.y1(I1e)[1]}

    def params(self):
        return {"c": self.c}


class SpringNODEnn:
    """nn_flow A7_core: alpha = 2 (y(1) + softplus(E(Z))) + 1e-6, y <- y exp(h f(y, Z)), 16 steps, y(0) = I1e - 3."""
    kind = "NODE"

    def __init__(self, head_flow, head_off, Z, n_steps=NODE_STEPS["nnflow"]):
        self.f = ScalarMLP(head_flow, 1, Z)
        self.c = softplus(mlp_np(head_off, Z)[0])
        self.n = n_steps
        self.h = 1.0 / float(n_steps)

    def alpha(self, lam_e):
        y = lam_e * lam_e + 2.0 / lam_e - 3.0
        for _ in range(self.n):
            y = y * math.exp(self.h * self.f(y))
        return 2.0 * (y + self.c) + 1e-6

    def info(self, lam_e):
        return {}

    def params(self):
        return {"c": self.c}


class SpringFD:
    """FD_branches A7_core: alpha = mu exp(min(b max(I1e - 3, 0), 40)), mu, b = softplus(raw) + 1e-6."""
    kind = "FD"

    def __init__(self, head_eq, Z):
        raw = mlp_np(head_eq, Z)
        self.mu = softplus(raw[0]) + FD_EPS
        self.b = softplus(raw[1]) + FD_EPS

    def alpha(self, lam_e):
        J1 = max(lam_e * lam_e + 2.0 / lam_e - 3.0, 0.0)
        return self.mu * math.exp(min(self.b * J1, FD_EXP_ARG_CAP))

    def info(self, lam_e):
        J1 = max(lam_e * lam_e + 2.0 / lam_e - 3.0, 0.0)
        return {"fd_expcap": self.b * J1 > FD_EXP_ARG_CAP}

    def params(self):
        return {"mu": self.mu, "b": self.b}


# ---- flow laws of the semiclosed notebook (A7.6) --------------------------------------------------------------------
SEMI_KINETICS = ("current_powerlaw", "split_B_linear_C_nonlinear", "simple_powerlaw", "simple_powerlaw_f1",
                 "B_taupow__C_statepow", "B_linpow__C_statepow", "B_full__C_nonlinear")


def C123(head_pow, Z):
    raw = np.clip(mlp_np(head_pow, Z), -C_CLIP, C_CLIP)
    return softplus(raw[0]) + 1e-12, softplus(raw[1]), softplus(raw[2])


class SemiFlow:
    """gamma_dot_branch_X(tau_eff, lam_chain_v_used) of A7.6 for one branch; returns (gamma clipped to [0, FLOW_CAP],
    gamma_raw). u = sqrt((lam_chain_v - 1)^2 + 1e-12); f = 1 + softplus(MLP(u)) + 1e-6 (enforce_pos True)."""

    def __init__(self, mode, branch, params, Z):
        if mode not in SEMI_KINETICS:
            raise ValueError(mode)
        self.mode, self.branch = mode, branch
        head_pow = params.__dict__["mlp_pow_" + branch]
        self.C1, self.C2, self.C3 = C123(head_pow, Z)
        self.f1 = ScalarMLP(params.__dict__["mlp_f1_" + branch], 1)
        self.f2 = ScalarMLP(params.__dict__["mlp_f2_" + branch], 1)
        # which law this branch uses
        if mode == "current_powerlaw":
            self.law = "full"
        elif mode == "split_B_linear_C_nonlinear":
            self.law = "lin_f1" if branch == "B" else "pow_f2"
        elif mode == "simple_powerlaw":
            self.law = "simple"
        elif mode == "simple_powerlaw_f1":
            self.law = "simple_f1"
        elif mode == "B_taupow__C_statepow":
            self.law = "taupow" if branch == "B" else "pow_f2"
        elif mode == "B_linpow__C_statepow":
            self.law = "linpow" if branch == "B" else "pow_f2"
        elif mode == "B_full__C_nonlinear":
            self.law = "full" if branch == "B" else "pow_f2"

    def fval(self, mlp, u):
        return 1.0 + (softplus(mlp(u)) + F_MIN)

    def gamma_raw(self, tau_eff, lamc_v):
        tau = max(tau_eff, 0.0)
        law = self.law
        if law == "taupow":
            return self.C1 * pzp(tau / TAU_REF, self.C3)
        if law == "linpow":
            return self.C1 * tau + self.C2 * pzp(tau / TAU_REF, self.C3)
        u = math.sqrt((lamc_v - 1.0) ** 2 + 1e-12)
        if law == "pow_f2":
            return self.C2 * pzp((tau / TAU_REF) / self.fval(self.f2, u), self.C3)
        if law == "lin_f1":
            return self.C1 * (tau / self.fval(self.f1, u))
        if law == "full":
            return self.C1 * (tau / self.fval(self.f1, u)) + self.C2 * pzp(tau / self.fval(self.f2, u), self.C3)
        if law == "simple":
            return self.C1 * pzp(u, self.C2) * pzp(tau / TAU_REF, self.C3)
        if law == "simple_f1":
            return self.C1 * pzp(u * self.fval(self.f1, u), self.C2) * pzp(tau / TAU_REF, self.C3)
        raise ValueError(law)

    def params(self):
        return {"law": self.law, "C1": self.C1, "C2": self.C2, "C3": self.C3}


class SemiBranch:
    """One B/C branch of the semiclosed model (cell A7.1 eval_branch_X_used + flow)."""
    family = "semi"

    def __init__(self, branch, spring, flow):
        self.branch, self.spring, self.flow = branch, spring, flow

    @staticmethod
    def x0(lam0):
        return 0.0                      # lam_v_B = lam_v_C = 1 at the first sample

    def used_lv(self, lam, x, loading):
        lv = math.exp(x)
        if loading:
            lv = max(lv, min(lam, 1.0))
        return min(max(lv, LAMV_MIN), LAMV_MAX)

    def rate(self, lam, x, loading, sign_macro):
        lv = self.used_lv(lam, x, loading)
        lam_e = lam / lv
        s = lam_e * lam_e - 1.0 / lam_e
        tau = self.spring.alpha(lam_e) / SQRT3 * s
        teff = abs(tau)
        g = min(max(self.flow.gamma_raw(teff, lam_chain(lv)), 0.0), FLOW_CAP)
        sd = math.copysign(1.0, tau) if (teff > TAU_TOL and tau != 0.0) else sign_macro
        if sd == 0.0:
            sd = 1.0
        return SQRT2_3 * g * sd

    def stress(self, lam, x, loading, sign_macro=None):
        lv = self.used_lv(lam, x, loading)
        lam_e = lam / lv
        s = lam_e * lam_e - 1.0 / lam_e
        tau = self.spring.alpha(lam_e) / SQRT3 * s
        return P_SCALE * math.tanh((tau / lam) / P_SCALE)

    def diag(self, lam, x, loading, sign_macro):
        lv_raw = math.exp(x)
        lv = self.used_lv(lam, x, loading)
        lam_e = lam / lv
        s = lam_e * lam_e - 1.0 / lam_e
        a = self.spring.alpha(lam_e)
        tau = a / SQRT3 * s
        teff = abs(tau)
        graw = self.flow.gamma_raw(teff, lam_chain(lv))
        d = {"lam_v": lv_raw, "lam_v_used": lv, "lam_e": lam_e, "alpha": a, "tau": tau, "gamma_raw": graw,
             "gamma": min(max(graw, 0.0), FLOW_CAP), "P11": P_SCALE * math.tanh((tau / lam) / P_SCALE),
             "floor_active": bool(loading and lv_raw < min(lam, 1.0)),
             "lamv_clip": bool(lv_raw < LAMV_MIN or lv_raw > LAMV_MAX),
             "flowcap": bool(graw > FLOW_CAP), "tanh_arg": (tau / lam) / P_SCALE}
        d.update(self.spring.info(lam_e))
        return d


class NNFlowBranch:
    """One B/C branch of the nn_flow model (cell A7.1 evaluate()): gdot = tau_flow softplus(clip(MLP([tau_flow,
    I1v, 0, 0, Z]), -13.8, 6)), tau_flow = min(tau_eff, lam P_SCALE / sqrt3); P11 = P_SCALE tanh(alpha s / lam / P_SCALE)."""
    family = "nnflow"

    def __init__(self, branch, spring, head_flow, Z):
        self.branch, self.spring = branch, spring
        self.g = ScalarMLP(head_flow, 4, Z)     # inputs [tau_flow, I1v, 0, 0] + Z (the zeros multiply rows 2, 3)

    @staticmethod
    def x0(lam0):
        return math.log(lam0)           # lam_v_B = lam_v_C = lam_seq[0] at the first sample

    def rate(self, lam, x, loading, sign_macro):
        lv = math.exp(x)
        lam_e = lam / lv
        s = lam_e * lam_e - 1.0 / lam_e
        a = self.spring.alpha(lam_e)
        tau_signed = a / SQRT3 * s
        teff = a / SQRT3 * abs(s)
        sd = math.copysign(1.0, tau_signed) if (teff > TAU_TOL and tau_signed != 0.0) else sign_macro
        if sd == 0.0:
            sd = 1.0
        tf = min(teff, lam * P_SCALE / SQRT3)
        I1v = lv * lv + 2.0 / lv
        graw = self.g(tf, I1v, 0.0, 0.0)
        gdot = tf * softplus(min(max(graw, G_CLIP_MIN), G_CLIP_MAX))
        return SQRT2_3 * gdot * sd

    def stress(self, lam, x, loading=None, sign_macro=None):
        lv = math.exp(x)
        lam_e = lam / lv
        s = lam_e * lam_e - 1.0 / lam_e
        a = self.spring.alpha(lam_e)
        return P_SCALE * math.tanh((a * s / lam) / P_SCALE)

    def diag(self, lam, x, loading, sign_macro):
        lv = math.exp(x)
        lam_e = lam / lv
        s = lam_e * lam_e - 1.0 / lam_e
        a = self.spring.alpha(lam_e)
        teff = a / SQRT3 * abs(s)
        tcap = lam * P_SCALE / SQRT3
        tf = min(teff, tcap)
        I1v = lv * lv + 2.0 / lv
        graw = self.g(tf, I1v, 0.0, 0.0)
        d = {"lam_v": lv, "lam_e": lam_e, "alpha": a, "tau": a / SQRT3 * s, "g_raw": graw,
             "gdot": tf * softplus(min(max(graw, G_CLIP_MIN), G_CLIP_MAX)),
             "P11": P_SCALE * math.tanh((a * s / lam) / P_SCALE),
             "lamv_clip": bool(x < X_LO or x > X_HI), "taucap": bool(teff > tcap),
             "gclip": bool(graw < G_CLIP_MIN or graw > G_CLIP_MAX), "tanh_arg": (a * s / lam) / P_SCALE}
        d.update(self.spring.info(lam_e))
        return d


class ZeroBranch:
    """use_C = False (A + B notebook): P11_C = 0, lam_v_C frozen."""
    family = "nnflow"
    branch = "C"

    @staticmethod
    def x0(lam0):
        return math.log(lam0)

    def rate(self, lam, x, loading, sign_macro):
        return 0.0

    def stress(self, lam, x, loading=None, sign_macro=None):
        return 0.0

    def diag(self, lam, x, loading, sign_macro):
        return {"P11": 0.0}


# ---- equilibrium branch A (cells A2, A3, A4; checkpoint visco/nn_flow/saved/eq_AB_Aseries.pkl) ----------------------
class EqBranch:
    """Arruda-Boyce branch A (cell A3, P11_A_uniaxial): mu_A = softplus(raw0) + 1e-6, N_A = 1.6 + softplus(raw1), with
    (raw0, raw1) = MLP 1-8-2 (tanh) of [P_z] (cell A4, eqA_params_from_features).
    27 Dec 2026: the head reads P_z only (before: the raw [Shore A, P, emb_q1, emb_q2] through an MLP 6-32-32-2). The
    checkpoint must hold that head: settings descriptor "P_z" and n_min 1.6, weights 1-8-2. The embedding tables of
    eq_net are not used.
        EqBranch(eq_ckpt, material)     at the P of a training or held-out material (p_of)
        EqBranch(eq_ckpt, P=value)      at any P
    """

    def __init__(self, eq_ckpt, material=None, P=None):
        st = eq_ckpt.get("settings") or {}
        head = eq_ckpt["eq_net"]["head"]
        shapes = [np.asarray(W).shape for W in head["Ws"]]
        layers = tuple([shapes[0][0]] + [s[1] for s in shapes])
        if st.get("descriptor") != EQ_DESCRIPTOR or st.get("n_min") != EQ_N_MIN or layers != EQ_LAYERS:
            raise ValueError(f"branch-A checkpoint with settings {st} and layers {layers}: this replica needs the head "
                             f"of descriptor {EQ_DESCRIPTOR!r}, n_min {EQ_N_MIN}, layers {EQ_LAYERS}")
        if P is None:
            if material is None:
                raise TypeError("EqBranch needs a material or P")
            P = p_of(material)
        self.material, self.P = material, float(P)
        raw = mlp_np(head, zhat_eq(self.P))
        self.mu = softplus(raw[0]) + 1e-6
        self.N = EQ_N_MIN + softplus(raw[1])

    def P11(self, lam):
        lam = np.asarray(lam, dtype=np.float64)
        lc = np.sqrt((lam ** 2 + 2.0 / lam) / 3.0)
        sqrtN = math.sqrt(max(self.N, 1.0))
        x = np.clip(lc / sqrtN, -1.0 + LINV_EPS, 1.0 - LINV_EPS)
        beta = x * (3.0 - x ** 2) / (1.0 - x ** 2)
        return (self.mu / 3.0) * (sqrtN / lc) * beta * (lam - lam ** (-2.0))


# ---- data (cells A0, A8, A8.target_3branch) ---------------------------------------------------------------------------
_CURVES = None


def load_curves():
    """The 20 curves in the order of curves_train_3branch (materials x rates), each sorted by time (stable)."""
    global _CURVES
    if _CURVES is None:
        import pandas as pd
        d = np.load(DATA, allow_pickle=True)
        df = pd.DataFrame({k: d[k] for k in ("Material", "rate", "time", "F11", "P11")})
        df["Material"] = df["Material"].astype(str)
        df["rate"] = df["rate"].astype(str)
        df = df.sort_values(["Material", "rate", "time"], kind="mergesort").reset_index(drop=True)
        out = []
        for m in MATERIALS:
            for r in RATES:
                g = df[(df.Material == m) & (df.rate == r)]
                t = g["time"].to_numpy(np.float64)
                lam = g["F11"].to_numpy(np.float64)
                P = g["P11"].to_numpy(np.float64)
                out.append({"key": f"{m.replace(' ', '_')}__{r}", "material": m, "rate": r, "t": t, "lam": lam,
                            "P11": P, "P": MATERIAL_META[m]["P"], "iE": int(np.argmin(lam))})
        _CURVES = out
    return _CURVES


def get_curve(material, rate):
    for c in load_curves():
        if c["material"] == material and c["rate"] == rate:
            return c
    raise KeyError((material, rate))


def step_context(t, lam, family):
    """Per data step i: dt, dlam, loading flag, sign_macro (the notebook rules; sign memory starts at -1 (semi) or
    +1 (nnflow)), and whether the step integrates (semi: dt > 1e-10; nnflow: dt > 0)."""
    n = len(t)
    dt = np.diff(t, prepend=t[0])
    dlam = np.diff(lam, prepend=lam[0])
    sign_prev = -1.0 if family == "semi" else 1.0
    loading = np.zeros(n, bool)
    sign = np.zeros(n)
    flows = np.zeros(n, bool)
    for i in range(n):
        if family == "semi":
            dldt = dlam[i] / dt[i] if dt[i] > DT_TOL else 0.0
            flows[i] = dt[i] > DT_TOL
        else:
            dldt = dlam[i] / dt[i] if dt[i] > 0.0 else 0.0
            flows[i] = dt[i] > 0.0
        loading[i] = dldt < -DT_TOL
        sm = math.copysign(1.0, dldt) if abs(dldt) > DT_TOL else sign_prev
        if sm == 0.0:
            sm = sign_prev
        sign[i] = sm
        sign_prev = sm
    if family != "semi":
        loading[:] = False              # nnflow has no loading-dependent projection
    return dt, dlam, loading, sign, flows
