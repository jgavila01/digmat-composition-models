"""Curve metrics shared by run_refs.py and score.py.

nrmse        the notebooks' definition (semiclosed A9.new, nn_flow A9.new, FD, A+B B2.core):
             rng = max(ptp(P_data), 1e-8); P = clip(nan_to_num(P_model), -10 rng, 10 rng); rmse(P - P_data) / rng
load_reversals  sign changes of the slope dP between successive points of the loading branch (indices 0 .. iE,
             iE = argmin lam = first point of the reversal), steps with |dP| <= 1e-9 * max(1, max|P|) ignored
excess_tv    total variation of the loading branch minus |P[iE] - P[0]| (0 for a monotone loading branch), MPa
"""
import numpy as np


def nrmse(P_model, P_data):
    P_data = np.asarray(P_data, float)
    rng = max(float(np.max(P_data) - np.min(P_data)), 1e-8)
    P = np.clip(np.nan_to_num(np.asarray(P_model, float), nan=0.0, posinf=0.0, neginf=0.0), -10 * rng, 10 * rng)
    return float(np.sqrt(np.mean((P - P_data) ** 2)) / rng)


def load_reversals(P, iE):
    P = np.asarray(P, float)[: int(iE) + 1]
    d = np.diff(P)
    d = d[np.abs(d) > 1e-9 * max(1.0, float(np.max(np.abs(P))))]
    return int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))


def excess_tv(P, iE):
    P = np.asarray(P, float)[: int(iE) + 1]
    return float(np.sum(np.abs(np.diff(P))) - abs(P[-1] - P[0]))
