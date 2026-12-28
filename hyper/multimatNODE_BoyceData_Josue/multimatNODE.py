# ============================================================
# Multi-material I1-only NODE with categorical embeddings
# dPsidI1(I1, Z) >= 0 by construction
# Incompressible, plane-stress mapping retained
# ============================================================

from dataclasses import dataclass
from typing import Sequence, Tuple, Dict
import jax
import jax.numpy as jnp
from jax import jit, vmap, random, lax
from functools import partial
from jax import config as jax_config
jax_config.update("jax_enable_x64", True)

# ---------------------------
# Utilities: simple MLP block
# ---------------------------
def xavier_init(key, in_dim, out_dim):
    fan_in = in_dim
    scale = jnp.sqrt(2.0 / fan_in)
    W_key, _ = random.split(key)
    return scale * random.normal(W_key, (in_dim, out_dim))

def init_mlp(params_key, layer_sizes):
    """Return list of (W,b) for each layer. Last layer linear.
       No 'use_bias' boolean in the params tree."""
    keys = random.split(params_key, num=len(layer_sizes)-1)
    Ws, bs = [], []
    for k, (in_dim, out_dim) in zip(keys, zip(layer_sizes[:-1], layer_sizes[1:])):
        W = xavier_init(k, in_dim, out_dim)
        Ws.append(W)
        b = jnp.zeros((out_dim,))  # keep biases; if you ever want no-bias, set b=None for that layer
        bs.append(b)
    return {"Ws": Ws, "bs": bs}


def mlp_forward(params, x, activation=jax.nn.tanh):
    Ws, bs = params["Ws"], params["bs"]
    h = x
    for i, (W, b) in enumerate(zip(Ws, bs)):
        if b is None:
            h = h @ W
        else:
            h = h @ W + b
        if i < len(Ws) - 1:
            h = activation(h)
    return h
# ---------------------------------------
# Embeddings for categorical Q1, Q2 (3, and 4 respectively)
# ---------------------------------------
@dataclass
class EmbeddingParams:
    table_Q1: jnp.ndarray  # (n_cat1, emb_dim)
    table_Q2: jnp.ndarray  # (n_cat2, emb_dim)

def init_embeddings(key, n_cat1: int = 3, n_cat2: int = 4, emb_dim: int = 2) -> EmbeddingParams:
    k1, k2 = random.split(key)
    # small random init; you can scale by 0.01 if you prefer
    table_Q1 = 0.05 * random.normal(k1, (n_cat1, emb_dim))
    table_Q2 = 0.05 * random.normal(k2, (n_cat2, emb_dim))
    return EmbeddingParams(table_Q1=table_Q1, table_Q2=table_Q2)

@jit
def embed_features(A: float, P: float, Q1: int, Q2: int, emb: EmbeddingParams):
    e1 = emb.table_Q1[Q1]
    e2 = emb.table_Q2[Q2]
    return jnp.concatenate([jnp.array([A, P]), e1, e2], axis=0)  # Zhat

# --------------------------------------------
# NODE pieces: F(y, Zhat) and E(Zhat) (scalars)
# --------------------------------------------
@dataclass
class MultiMatNODEParams:
    emb: EmbeddingParams
    F_mlp: Dict[str, Sequence[jnp.ndarray]]    # maps [y, Zhat] -> scalar
    E_mlp: Dict[str, Sequence[jnp.ndarray]]    # maps [Zhat]    -> scalar

def init_multimaterial_node_params(
    key,
    n_cat1: int = 3, n_cat2: int = 4, emb_dim: int = 2,
    z_numeric_dim: int = 2,         # A, P
    F_layers: Sequence[int] = (1 + 2 + 2*2, 32, 32, 1),  # [y] + Zhat dims -> 1
    E_layers: Sequence[int] = (2 + 2*2, 32, 1),          # Zhat -> 1
    F_use_bias: bool = True,
    E_use_bias: bool = True,
) -> MultiMatNODEParams:
    # dims: Zhat = [A,P] + e1(emb_dim) + e2(emb_dim) = 2 + 2*emb_dim
    # F input: [y, Zhat] => 1 + (2 + 2*emb_dim)
    # sanity check:
    assert F_layers[0] == 1 + z_numeric_dim + 2*emb_dim, "F_layers[0] must equal 1 + Zhat_dim"
    assert E_layers[0] == z_numeric_dim + 2*emb_dim, "E_layers[0] must equal Zhat_dim"

    k_emb, kF, kE = random.split(key, 3)
    emb = init_embeddings(k_emb, n_cat1, n_cat2, emb_dim)
    F_mlp = init_mlp(kF, F_layers)
    E_mlp = init_mlp(kE, E_layers)
    return MultiMatNODEParams(emb=emb, F_mlp=F_mlp, E_mlp=E_mlp)


# ---------------------------------------------------
# Scalar NODE flow: dy/ds = F(y, Zhat) * y, s in [0,1]
# ---------------------------------------------------
@partial(jit, static_argnames=("steps",))
def flow_Fy_times_y_euler(y0, Zhat, params, steps: int = 100):
    """Forward-Euler flow on s ∈ [0,1] with 'steps' treated as static."""
    h = 1.0 / steps

    def body(i, y):
        Fy = mlp_forward(
            params.F_mlp,
            jnp.concatenate([jnp.atleast_1d(y), Zhat]),
            activation=jax.nn.tanh
        ).squeeze()
        return y + h * (Fy * y)

    return lax.fori_loop(0, steps, body, y0)

# ------------------------------------------------------------
# dPsidI1(I1, Z) >= 0 by construction via softplus on E(Zhat)
# ------------------------------------------------------------
@partial(jit, static_argnames=("steps",))
def dPsidI1_multimat(I1: float, A: float, P: float, Q1: int, Q2: int,
                     params: MultiMatNODEParams, steps: int = 100):
    """
    I1-only (incompressible) family. y(0) = I1 - 3 (>=0 for incompressible).
    dPsidI1 = y(1) + softplus(E(Zhat))  >= 0
    """
    Zhat = embed_features(A, P, Q1, Q2, params.emb)
    y0 = jnp.maximum(I1 - 3.0, 0.0)  # guard if numerics ever dip below 3
    y1 = flow_Fy_times_y_euler(y0, Zhat, params, steps=steps)
    E_val = mlp_forward(params.E_mlp, Zhat, activation=jax.nn.tanh).squeeze()
    return y1 + jax.nn.softplus(E_val)

# ----------------------------------------------------------
# Stress mapping (same plane-stress incompressible convention)
# S = p*C^{-1} + 2*dW/dI1 * I,   with S_33=0 => p = -2*dW/dI1*C_33
# ----------------------------------------------------------
@partial(jit, static_argnames=("steps",))
def S_from_I1_multimat(C: jnp.ndarray, A: float, P: float, Q1: int, Q2: int,
                       params: MultiMatNODEParams, steps: int = 100):
    I1 = jnp.trace(C)
    Psi1 = dPsidI1_multimat(I1, A, P, Q1, Q2, params, steps=steps)  # dW/dI1
    Cinv = jnp.linalg.inv(C)
    p = -2.0 * Psi1 * C[2, 2]    # plane-stress: S_33 = 0
    return p * Cinv + 2.0 * Psi1 * jnp.eye(3)

@partial(jit, static_argnames=("steps",))
def sigma_from_F_multimat(F: jnp.ndarray, A: float, P: float, Q1: int, Q2: int,
                          params: MultiMatNODEParams, steps: int = 100):
    C = F.T @ F
    S = S_from_I1_multimat(C, A, P, Q1, Q2, params, steps=steps)
    return F @ S @ F.T

# --------------------------------
# Uniaxial helpers (incompressible)
# --------------------------------
@jit
def F_uniaxial_incompressible(lam: float):
    lam2 = lam**(-0.5)
    lam3 = lam**(-0.5)
    return jnp.diag(jnp.array([lam, lam2, lam3]))

@jit
def sigma11_uniaxial_multimat(lam: float, A: float, P: float, Q1: int, Q2: int,
                              params: MultiMatNODEParams, steps: int = 100):
    F = F_uniaxial_incompressible(lam)
    sig = sigma_from_F_multimat(F, A, P, Q1, Q2, params, steps=steps)
    return sig[0, 0]

# VMAPs for batching over stretches or datasets
sigma11_uniaxial_multimat_v = vmap(sigma11_uniaxial_multimat, in_axes=(0, None, None, None, None, None, None))
dPsidI1_multimat_v = vmap(dPsidI1_multimat, in_axes=(0, None, None, None, None, None, None))
