"""torch_compat.py — what torch 2.4.1, the build ZLUDA and DirectML need, lacks.

1. Lets current diffusers import. It registers its FlashAttention-3 operator with torch.library.custom_op at import time. Its module
   uses `from __future__ import annotations`, so the type hints are strings, and torch 2.4 refuses those ("Parameter q has
   unsupported type torch.Tensor"); torch 2.5 reads them. The app never calls that operator, but the import fails.
2. Makes `torch.load(weights_only=True)` as strict as in current torch, so that a downloaded .ckpt / .pt can't run code:
   TorchScript archives and the old tar format are refused (CVE-2025-32434, fixed in torch 2.6), and so are items set on something
   that isn't a dict and a tensor whose stored size isn't the one it claims (CVE-2026-24747, fixed in torch 2.10).
`apply()` does nothing on a torch that has the fixes.
"""
from __future__ import annotations

import functools
import inspect
import tarfile
import textwrap
import typing
import zipfile
from collections import Counter, OrderedDict


def _resolve_hints(fn):
    if any(isinstance(a, str) for a in getattr(fn, "__annotations__", {}).values()):
        fn.__annotations__ = typing.get_type_hints(fn)
    return fn


def runs_code(path) -> bool:
    """A model file in a format that can run code when it is opened: a TorchScript archive or PyTorch's old tar format."""
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                return any(n.rsplit("/", 1)[-1] == "constants.pkl" for n in z.namelist())
        return tarfile.is_tarfile(path)
    except Exception:
        return False


def _dict_only(obj):
    if type(obj) not in (dict, OrderedDict, Counter):
        raise RuntimeError(f"Can only set items on dicts, but got {type(obj)}")
    return obj


class _CheckedReader:
    """torch's zip reader, which also compares a tensor's claimed size with the bytes that are in the file."""

    def __init__(self, reader):
        self._reader = reader

    def __getattr__(self, name):
        return getattr(self._reader, name)

    def get_storage_from_record(self, name, nbytes, cls):
        have = len(self._reader.get_record(name))
        if have != nbytes:
            raise RuntimeError(f"{name} holds {have} bytes, but the file claims {nbytes}")
        return self._reader.get_storage_from_record(name, nbytes, cls)


def _refuse_code_formats(ser, f):
    with ser._open_file_like(f, "rb") as fh:
        pos = fh.tell()
        try:
            if ser._is_zipfile(fh):
                with ser._open_zipfile_reader(fh) as z:
                    bad = ser._is_torchscript_zip(z)
            else:
                try:
                    tarfile.open(fileobj=fh, mode="r:").close()
                    bad = True
                except tarfile.TarError:
                    bad = False
        finally:
            fh.seek(pos)
    if bad:
        import pickle
        raise pickle.UnpicklingError("TorchScript archives and the old .tar format can run code: not loaded with weights_only=True")


def harden_load(torch) -> bool:
    """Bring the fixes of torch 2.6 and 2.10 to torch 2.4's loader. True when they are in place."""
    import torch._weights_only_unpickler as wo
    ser = torch.serialization
    real = ser.load
    if getattr(real, "_refuses_code", False):
        return True

    # Two lines of a long method: rewritten in its own source, so that everything else stays torch's
    src = textwrap.dedent(inspect.getsource(wo.Unpickler.load))
    for old in ("self.stack[-1][k] = v", "self.stack[-1][items[i]] = items[i + 1]"):
        if src.count(old) != 1:
            raise RuntimeError("torch's weights_only loader isn't the version this fix was written for")
        src = src.replace(old, old.replace("self.stack[-1]", "_dict_only(self.stack[-1])", 1))
    wo._dict_only = _dict_only
    made: dict = {}
    exec(compile(src, wo.__file__, "exec"), wo.__dict__, made)

    class _open_checked(ser._open_zipfile_reader):
        def __init__(self, name_or_buffer):
            super().__init__(name_or_buffer)
            self.file_like = _CheckedReader(self.file_like)

    @functools.wraps(real)
    def load(f, *args, weights_only=None, **kwargs):
        if weights_only:
            _refuse_code_formats(ser, f)
        return real(f, *args, weights_only=weights_only, **kwargs)

    load._refuses_code = True
    wo.Unpickler.load = made["load"]
    ser._open_zipfile_reader = _open_checked
    torch.load = ser.load = load
    return True


def apply() -> bool:
    """Patch torch if it is the 2.4 that needs it. True when the patches are in place."""
    import torch
    major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    if (major, minor) != (2, 4):
        return False
    harden_load(torch)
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
