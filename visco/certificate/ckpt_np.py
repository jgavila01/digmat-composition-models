"""Read-only checkpoint reader without jax: jax arrays -> numpy, notebook classes -> attribute stubs."""
import pickle
import numpy as np


class Stub:
    """Stand-in for notebook dataclasses (BB3Params, EmbeddingParams, ...): keeps the pickled state as attributes."""
    _cls = "Stub"

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            state = {**(state[0] or {}), **state[1]}
        self.__dict__.update(state if isinstance(state, dict) else {"_state": state})

    def __repr__(self):
        return f"<{self._cls} {sorted(self.__dict__)}>"


def _reconstruct_array(fun, args, arr_state, aval_state):
    v = fun(*args)
    v.__setstate__(arr_state)
    return np.asarray(v)


class NPUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "jax._src.array" and name == "_reconstruct_array":
            return _reconstruct_array
        if module.startswith("jax"):
            raise pickle.UnpicklingError(f"unexpected jax global {module}.{name}")
        if module in ("__main__", "multimatNODE_visco") or name in ("BB3Params", "EmbeddingParams", "BB2Params"):
            return type(name, (Stub,), {"_cls": name})
        try:
            return super().find_class(module, name)
        except Exception:
            return type(name, (Stub,), {"_cls": f"{module}.{name}"})


def load(path):
    with open(path, "rb") as f:
        return NPUnpickler(f).load()
