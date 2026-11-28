"""
factory.py
==========
The one place a backend name (from an experiment config, CLI flag, or
test) is mapped to a concrete `EvalBackend` instance.

This is the seam that satisfies "the Inspect framework should be
replaceable by another tool": swapping which framework Phase 0-5 of the
experiment run against is a one-line change to a config value that flows
into `get_backend(name)`, not a refactor of `pipeline/run_pipeline.py` or
anything upstream of it.

Adding a third backend: implement its class anywhere (it only needs to
match the `EvalBackend` Protocol structurally, see backends/base.py), then
add one `elif` branch here.
"""

from __future__ import annotations

from .base import EvalBackend
from .native_backend import NativeBackend

_NAMES = ("native", "inspect")


def get_backend(name: str, **kwargs) -> EvalBackend:
    """Instantiate a backend by name. Extra kwargs are forwarded to the
    backend's constructor (e.g. `get_backend("native", http_post=...)`).
    """
    if name == "native":
        return NativeBackend(**kwargs)
    if name == "inspect":
        # Imported lazily so `import backends.factory` never requires
        # inspect_ai to be installed unless "inspect" is actually
        # requested -- see backends/inspect_backend/_compat.py.
        from .inspect_backend.backend import InspectBackend
        return InspectBackend(**kwargs)
    raise ValueError(f"Unknown backend {name!r}; available: {list(_NAMES)}")
