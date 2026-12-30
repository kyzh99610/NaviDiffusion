"""torch_compat.py — lets current diffusers import on torch 2.4.1, the build ZLUDA and DirectML need.

diffusers registers its FlashAttention-3 operator with torch.library.custom_op at import time. Its module uses
`from __future__ import annotations`, so the type hints are strings, and torch 2.4 refuses those ("Parameter q has
unsupported type torch.Tensor"); torch 2.5 reads them. The app never calls that operator, but the import fails.
`apply()` resolves the hints first. It does nothing on torch 2.5 or newer.
"""
from __future__ import annotations

import functools
import typing


def _resolve_hints(fn):
    if any(isinstance(a, str) for a in getattr(fn, "__annotations__", {}).values()):
        fn.__annotations__ = typing.get_type_hints(fn)
    return fn


def apply() -> bool:
    """Patch torch.library.custom_op if this torch needs it. True when the patch is in place."""
    import torch
    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    if (major, minor) != (2, 4):
        return False
    real = torch.library.custom_op
    if getattr(real, "_reads_string_hints", False):
        return True

    @functools.wraps(real)
    def custom_op(name, fn=None, /, **kwargs):
        if fn is not None:
            return real(name, _resolve_hints(fn), **kwargs)
        register = real(name, **kwargs)
        return lambda f: register(_resolve_hints(f))

    custom_op._reads_string_hints = True
    torch.library.custom_op = custom_op
    return True
