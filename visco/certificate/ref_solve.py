"""Exact (to solver tolerance) float64 reference of the B/C branches: scipy Radau / BDF on the per-branch scalar ODE.

For each branch X and data step i (t_{i-1} -> t_i, lam linear in t, loading flag and sign_macro of the step):
    dx/dt = F(t, x) = model_ref branch.rate(lam(t), x, loading_i, sign_i)        x = ln lam_v
with the model's own RHS projections (floor + lam_v clip inside the semi RHS), and
  * RHS kinks located as events, integration stopped and restarted at each one (each segment is smooth):
        tau = 0 (flow reversal), FLOW_CAP (semi), x_chain = 1 - 1e-4 (AB), tau_flow cap, G clip (nn_flow),
        FD exponent cap;
  * state constraints handled as a projected (sweeping) ODE: floor x >= ln min(lam, 1) during semi loading steps,
    x in [ln 0.2, ln 1.5]: on contact with the flow pushing outwards, x slides on the bound until the flow turns
    inwards (release located by root finding);
  * dt = 0 steps: no flow (semi: dt <= 1e-10).
The stress is evaluated at the end state of each data step (branch.stress, with the semi floor projection).

API
    solve_branch(branch, family, t, lam, method, rtol, atol) -> dict(x, P, diag arrays, events, active times, nfev)
    solve_model(model_key, curve, method, rtol, atol) -> dict(P_total, P_eq, P_B, P_C, x_B, x_C, branch dicts)
"""
import math
import time as _time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

import model_ref as M
import models

STATE_SW = ("floor", "lv_lo", "lv_hi")
MAX_EVENTS_PER_STEP = 400
NFEV_MAX_STEP = 40000      # RHS evaluations per data step before the quasi-steady fallback is tried
QSS_TAU_MAX = 1e-6         # MPa: the quasi-steady state is used only on the zero-stress manifold (|tau| <= 1e-6)
QSS_LDT_MIN = 1e6          # and only where the relaxation is >= 1e6 times faster than the remaining time


class StepTooHard(RuntimeError):
    pass


# ---- switching functions: value > 0 = clip inactive / constraint satisfied ------------------------------------------
def switches(branch, lam, x, loading):
    out = {}
    if isinstance(branch, M.SemiBranch):
        lv = branch.used_lv(lam, x, loading)
        lam_e = lam / lv
        s = lam_e * lam_e - 1.0 / lam_e
        tau = branch.spring.alpha(lam_e) / M.SQRT3 * s
        graw = branch.flow.gamma_raw(abs(tau), M.lam_chain(lv))
        out["tband"] = abs(tau) - M.TAU_TOL
        out["flowcap"] = M.FLOW_CAP - graw
        if loading:
            out["floor"] = x - math.log(min(lam, 1.0))
    else:
        lv = math.exp(x)
        lam_e = lam / lv
        s = lam_e * lam_e - 1.0 / lam_e
        a = branch.spring.alpha(lam_e)
        teff = a / M.SQRT3 * abs(s)
        tcap = lam * M.P_SCALE / M.SQRT3
        tf = min(teff, tcap)
        graw = branch.g(tf, lv * lv + 2.0 / lv, 0.0, 0.0)
        out["tband"] = teff - M.TAU_TOL
        out["taucap"] = tcap - teff
        out["gclip_lo"] = graw - M.G_CLIP_MIN
        out["gclip_hi"] = M.G_CLIP_MAX - graw
    sp = branch.spring
    if isinstance(sp, M.SpringAB):
        out["xchain"] = M.XCHAIN_MAX - M.lam_chain(lam_e) / sp.sqrtN
    elif isinstance(sp, M.SpringFD):
        out["fdcap"] = M.FD_EXP_ARG_CAP - sp.b * max(lam_e * lam_e + 2.0 / lam_e - 3.0, 0.0)
    out["lv_lo"] = x - M.X_LO
    out["lv_hi"] = M.X_HI - x
    return out


def end_diag(branch, lam, x, loading, sign):
    """Quantities reported per data point (end state)."""
    d = branch.diag(lam, x, loading, sign)
    sp = branch.spring
    r = {"P11": d["P11"], "lam_e": d["lam_e"], "tau": d["tau"], "alpha": d["alpha"]}
    if isinstance(branch, M.SemiBranch):
        r["gamma_raw"] = d["gamma_raw"]
        r["flowcap"] = float(d["flowcap"])
        r["floor_active"] = float(d["floor_active"])
        r["node_yclip"] = float(d.get("node_yclip", False))
    else:
        r["g_raw"] = d["g_raw"]
        r["gdot"] = d["gdot"]
        r["taucap"] = float(d["taucap"])
        r["gclip"] = float(d["gclip"])
    if isinstance(sp, M.SpringAB):
        r["x_chain"] = d["x_chain"]
    if isinstance(sp, M.SpringFD):
        r["fd_arg"] = sp.b * max(d["lam_e"] ** 2 + 2.0 / d["lam_e"] - 3.0, 0.0)
    r["tanh_arg"] = d["tanh_arg"]
    return r


class StepODE:
    """The branch ODE on one data step."""

    def __init__(self, branch, t0, t1, lam0, lam1, loading, sign):
        self.b, self.t0, self.t1, self.lam0, self.lam1 = branch, t0, t1, lam0, lam1
        self.slope = (lam1 - lam0) / (t1 - t0)
        self.loading, self.sign = loading, sign
        self.nfev = 0
        self._ck = None
        self._cv = None

    def lam(self, t):
        return self.lam0 + (t - self.t0) * self.slope

    def F(self, t, x):
        self.nfev += 1
        if self.nfev > NFEV_MAX_STEP:
            raise StepTooHard(f"more than {NFEV_MAX_STEP} RHS evaluations on one data step")
        return self.b.rate(self.lam(t), x, self.loading, self.sign)

    # ---- the TAU_TOL band: |tau| <= 1e-12, flow direction = sign_macro there (A7.1 sign rule) --------------------
    def tau(self, t, x):
        return switches(self.b, self.lam(t), x, self.loading)["tband"] + M.TAU_TOL   # = |tau|

    def g_edge(self, t):
        """|dx/dt| the flow delivers at the band edge |tau| = TAU_TOL with lam_v = lam (largest rate inside the band
        and the half-width of the Filippov hull of the edge where the direction jumps)."""
        lam = self.lam(t)
        b = self.b
        if isinstance(b, M.SemiBranch):
            lv = b.used_lv(lam, math.log(lam), self.loading)
            g = min(max(b.flow.gamma_raw(M.TAU_TOL, M.lam_chain(lv)), 0.0), M.FLOW_CAP)
            return M.SQRT2_3 * g
        tf = min(M.TAU_TOL, lam * M.P_SCALE / M.SQRT3)
        g = b.g(tf, lam * lam + 2.0 / lam, 0.0, 0.0)
        return M.SQRT2_3 * tf * M.softplus(min(max(g, M.G_CLIP_MIN), M.G_CLIP_MAX))

    def v_mid(self, t):
        """velocity of the band centre x = ln lam(t) (tau = 0)."""
        return self.slope / self.lam(t)

    def qss(self, t):
        """Quasi-steady state on the zero-stress manifold: the stable root x_s of F(t, x) = d ln lam / dt next to
        x = ln lam(t), with |tau|, the local stiffness L = -dF/dx and the root; None if there is no such root."""
        m, v = math.log(self.lam(t)), self.v_mid(t)
        if v == 0.0:
            return None
        d = -1.0 if v > 0.0 else 1.0
        G = lambda dd: self.F(t, m + d * dd) - v
        lo, glo = 0.0, G(0.0)
        if glo * (-d) >= 0.0:          # the root must lie on the side d of the centre
            pass
        dd = 1e-16
        while dd < 1.0:
            g = G(dd)
            if (g > 0.0) != (glo > 0.0):
                break
            lo, glo = dd, g
            dd *= 2.0
        else:
            return None
        r = brentq(G, lo, dd, xtol=1e-300, rtol=1e-15, maxiter=400)
        xs = m + d * r
        h = max(1e-15, 1e-3 * r)
        L = -(self.F(t, xs + h) - self.F(t, xs - h)) / (2.0 * h)
        return {"x": xs, "tau": self.tau(t, xs), "L": L}

    def sustain(self, t):
        """>= 0: the band can carry the driving, the solution stays within |tau| <= TAU_TOL."""
        return self.g_edge(t) - abs(self.v_mid(t))

    def f_ivp(self, t, y):
        return [self.F(t, y[0])]

    def sw(self, t, x):
        k = (t, x)
        if k != self._ck:
            self._ck, self._cv = k, switches(self.b, self.lam(t), x, self.loading)
        return self._cv

    # state-constraint boundaries x_b(t), their time derivative, and the inward direction (+1: x must stay above)
    def bound(self, name, t):
        if name == "floor":
            lam = self.lam(t)
            if lam < 1.0:
                return math.log(lam), self.slope / lam, 1.0
            return 0.0, 0.0, 1.0
        if name == "lv_lo":
            return M.X_LO, 0.0, 1.0
        return M.X_HI, 0.0, -1.0

    def push_in(self, name, t):
        """> 0 when the flow on the bound points inwards relative to the moving bound."""
        xb, dxb, inward = self.bound(name, t)
        return (self.F(t, xb) - dxb) * inward


def _side(v):
    return 1.0 if v > 0.0 else (-1.0 if v < 0.0 else 0.0)


def integrate_step(ode, x0, method, rtol, atol, rec):
    """Integrate one data step with event location / restarts. rec: dict accumulating events and active times."""
    t, x, t1 = ode.t0, x0, ode.t1
    span = t1 - ode.t0
    sw0 = ode.sw(t, x)
    names = list(sw0)
    side = {}
    for n in names:
        s = _side(sw0[n])
        if s == 0.0:   # exactly on a switching surface: look a little ahead along the flow
            tp = t + 1e-9 * span
            s = _side(ode.sw(tp, x + ode.F(t, x) * (tp - t))[n]) or 1.0
        side[n] = s
    sliding = None
    band = ode.tau(t, x) <= M.TAU_TOL and ode.sustain(t) >= 0.0
    if not band and rec.get("prev_qss") and ode.tau(t, x) <= QSS_TAU_MAX:
        q = ode.qss(t1)
        if q is not None and q["tau"] <= QSS_TAU_MAX and q["L"] * (t1 - t) >= 100 * QSS_LDT_MIN:
            rec["active_time"]["qss"] = rec["active_time"].get("qss", 0.0) + (t1 - t)
            rec["events"]["qss_direct"] = rec["events"].get("qss_direct", 0) + 1
            rec["qss_min_LdT"] = min(rec.get("qss_min_LdT", np.inf), q["L"] * (t1 - t))
            rec["qss_max_tau"] = max(rec.get("qss_max_tau", 0.0), q["tau"])
            return q["x"]
    rec["prev_qss"] = False
    for n in STATE_SW:
        if n in side and side[n] < 0.0:            # starts outside a state bound (cannot happen in the model)
            rec["start_outside"] = rec.get("start_outside", 0) + 1
    n_ev = 0
    while t1 - t > 1e-14 * max(1.0, abs(t1)):
        seg0 = t
        if band:
            # within the TAU_TOL band (|tau| <= 1e-12, stress <= 1e-12 / lam): x = ln lam(t) to within the band
            # half-width, until the band can no longer carry the driving velocity
            ts = np.linspace(t, t1, 33)
            sv = [ode.sustain(tt) for tt in ts]
            k = next((j for j in range(1, len(ts)) if sv[j] < 0.0), None)
            t_new = t1 if k is None else brentq(ode.sustain, ts[k - 1], ts[k], xtol=1e-15 * max(1, abs(t1)),
                                                rtol=1e-15)
            rec["active_time"]["band"] = rec["active_time"].get("band", 0.0) + (t_new - t)
            if k is not None:
                rec["events"]["band_exit"] = rec["events"].get("band_exit", 0) + 1
            t = t_new
            x = math.log(ode.lam(t))
            band = k is None
            if not band:
                sw_ = ode.sw(t, x)
                for n in names:
                    if n in sw_:
                        side[n] = _side(sw_[n]) or 1.0
                side["tband"] = 1.0
            continue
        if sliding is not None:
            # on a state bound: x = x_b(t) until the flow points inwards again
            name = sliding
            ts = np.linspace(t, t1, 65)
            h = [ode.push_in(name, tt) for tt in ts]
            rel = next((k for k in range(1, len(ts)) if h[k] > 0.0), None)
            if rel is None:
                t_new = t1
            else:
                t_new = brentq(lambda tt: ode.push_in(name, tt), ts[rel - 1], ts[rel], xtol=1e-15 * max(1, abs(t1)),
                               rtol=1e-15)
            rec["active_time"][name] = rec["active_time"].get(name, 0.0) + (t_new - t)
            rec["events"][name + "_release"] = rec["events"].get(name + "_release", 0) + (rel is not None)
            t = t_new
            x = ode.bound(name, t)[0]
            sliding = None if rel is not None else name
            side[name] = 1.0
            continue
        evs = []
        for n in names:
            s = side[n]

            def ev(tt, yy, n=n, s=s):
                return ode.sw(tt, yy[0])[n] * s

            ev.terminal = True
            ev.direction = -1
            evs.append(ev)
        if n_ev >= MAX_EVENTS_PER_STEP:
            evs = []
            rec["event_overflow"] = rec.get("event_overflow", 0) + 1
        try:
            try:
                sol = solve_ivp(ode.f_ivp, (t, t1), [x], method=method, rtol=rtol, atol=atol, events=evs or None)
            except ValueError as e:
                # scipy event location: a switching function ~0 at the segment start changes sign between the
                # solver state and its dense output (brentq "f(a) and f(b) must have different signs"); restart a
                # hair later (explicit Euler over 1e-10 of the step, error ~1e-20) with the sides re-read there
                if "different signs" not in str(e):
                    raise
                rec["events"]["event_retry"] = rec["events"].get("event_retry", 0) + 1
                tn = t + 1e-10 * span
                x = x + ode.F(t, x) * (tn - t)
                t = tn
                swn = ode.sw(t, x)
                for n in names:
                    if n not in STATE_SW:
                        side[n] = _side(swn[n]) or side[n]
                evs = []
                for n in names:
                    def ev(tt, yy, n=n, s=side[n]):
                        return ode.sw(tt, yy[0])[n] * s
                    ev.terminal = True
                    ev.direction = -1
                    evs.append(ev)
                try:
                    sol = solve_ivp(ode.f_ivp, (t, t1), [x], method=method, rtol=rtol, atol=atol, events=evs)
                except ValueError as e2:
                    if "different signs" not in str(e2):
                        raise
                    rec["events"]["events_off_segment"] = rec["events"].get("events_off_segment", 0) + 1
                    evs = []
                    sol = solve_ivp(ode.f_ivp, (t, t1), [x], method=method, rtol=rtol, atol=atol)
        except StepTooHard:
            # super-stiff on the zero-stress manifold (flow laws with C3 << 1): quasi-steady state, checked
            ode.nfev = 0
            q = ode.qss(t1)
            ok = (q is not None and ode.tau(t, x) <= QSS_TAU_MAX and q["tau"] <= QSS_TAU_MAX
                  and q["L"] * (t1 - t) >= QSS_LDT_MIN)
            if not ok:
                raise
            rec["active_time"]["qss"] = rec["active_time"].get("qss", 0.0) + (t1 - t)
            rec["events"]["qss_fallback"] = rec["events"].get("qss_fallback", 0) + 1
            rec["qss_min_LdT"] = min(rec.get("qss_min_LdT", np.inf), q["L"] * (t1 - t))
            rec["qss_max_tau"] = max(rec.get("qss_max_tau", 0.0), q["tau"])
            rec["prev_qss"] = True
            x, t = q["x"], t1
            break
        if not sol.success:
            raise RuntimeError(f"solve_ivp failed: {sol.message} at t={t}")
        rec["nsteps"] += len(sol.t) - 1
        if sol.status == 0 or not evs:
            for n in names:   # active time of the RHS clips on this segment
                if side[n] < 0.0:
                    rec["active_time"][n] = rec["active_time"].get(n, 0.0) + (t1 - seg0)
            x = float(sol.y[0, -1])
            t = t1
            break
        # earliest event
        k_best, te = None, None
        for k, tev in enumerate(sol.t_events):
            if len(tev) and (te is None or tev[0] < te):
                k_best, te = k, float(tev[0])
        name = names[k_best]
        xe = float(sol.y_events[k_best][0][0])
        n_ev += 1
        for n in names:
            if side[n] < 0.0:
                rec["active_time"][n] = rec["active_time"].get(n, 0.0) + (te - seg0)
        rec["events"][name] = rec["events"].get(name, 0) + 1
        t, x = te, xe
        if name == "tband" and side["tband"] > 0.0 and ode.sustain(t) >= 0.0:
            band = True
            rec["events"]["band_enter"] = rec["events"].get("band_enter", 0) + 1
            continue
        if name in STATE_SW:
            if ode.push_in(name, t) < 0.0:
                sliding = name
                rec["events"][name + "_slide"] = rec["events"].get(name + "_slide", 0) + 1
                x = ode.bound(name, t)[0]
            else:
                side[name] = 1.0   # grazing contact
            continue
        # RHS kink crossed: new side from a short look-ahead, else the opposite of the old one
        tp = min(t + 1e-9 * span, t1)
        v = ode.sw(tp, x + ode.F(t, x) * (tp - t))[name]
        side[name] = _side(v) if v != 0.0 else -side[name]
        if side[name] == 0.0:
            side[name] = 1.0
    return x


def solve_branch(branch, family, t, lam, method="Radau", rtol=1e-10, atol=1e-12, want_diag=True):
    n = len(t)
    dt, dlam, loading, sign, flows = M.step_context(t, lam, family)
    x = np.zeros(n)
    x[0] = branch.x0(lam[0])
    rec = {"events": {}, "active_time": {}, "nsteps": 0, "nfev": 0, "steps_with_events": 0}
    T0 = _time.perf_counter()
    for i in range(1, n):
        if not flows[i] or isinstance(branch, M.ZeroBranch):
            x[i] = x[i - 1]
            continue
        ode = StepODE(branch, t[i - 1], t[i], lam[i - 1], lam[i], bool(loading[i]), float(sign[i]))
        ne0 = sum(rec["events"].values())
        x[i] = integrate_step(ode, x[i - 1], method, rtol, atol, rec)
        rec["nfev"] += ode.nfev
        if sum(rec["events"].values()) > ne0:
            rec["steps_with_events"] += 1
    rec["seconds"] = _time.perf_counter() - T0
    P = np.array([0.0 if isinstance(branch, M.ZeroBranch) else branch.stress(lam[i], x[i], bool(loading[i]))
                  for i in range(n)])
    out = {"x": x, "P": P, "rec": rec}
    if want_diag and not isinstance(branch, M.ZeroBranch):
        rows = [end_diag(branch, lam[i], x[i], bool(loading[i]), float(sign[i])) for i in range(n)]
        out["diag"] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return out


def solve_model(model_key, curve, method="Radau", rtol=1e-10, atol=1e-12, want_diag=True):
    mdl = models.build(model_key, curve["material"])
    t, lam = curve["t"], curve["lam"]
    res = {"P_eq": mdl["eq"].P11(lam)}
    for br in ("B", "C"):
        r = solve_branch(mdl[br], mdl["family"], t, lam, method, rtol, atol, want_diag)
        res["x_" + br], res["P_" + br], res["rec_" + br] = r["x"], r["P"], r["rec"]
        if "diag" in r:
            res["diag_" + br] = r["diag"]
    res["P_total"] = res["P_eq"] + res["P_B"] + res["P_C"]
    return res
