"""RISE: Relatedness Inference through Sequence Encoding."""

import importlib

__version__ = "0.1.1"


def __getattr__(name):
    if name in ("IBSMambaNet", "create_ibs_mamba_model"):
        mod = importlib.import_module("rise_ibd.model")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["IBSMambaNet", "create_ibs_mamba_model", "__version__"]
