"""
_compat.py
==========
Single choke point for importing the `inspect_ai` package.

Every other module in backends/inspect_backend/ calls `get_inspect_modules()`
instead of importing inspect_ai submodules directly. This buys two things:

1. Importing `backends.inspect_backend.*` never fails just because
   `inspect-ai` isn't installed -- the failure only happens when a backend
   is actually *used*, with one clear, actionable error message instead of
   an ImportError wherever a submodule happens to be imported.
2. Tests can monkeypatch this ONE function to inject a fake stand-in for
   the inspect_ai package (see tests/fakes/fake_inspect_ai.py) and
   exercise every adapter module's real control flow without the
   dependency being installed at all.

If a future inspect_ai release renames or moves any of these symbols,
this is the one function to update.
"""

from __future__ import annotations

from types import SimpleNamespace


class InspectAINotInstalled(ImportError):
    """Raised when InspectBackend is used but the `inspect-ai` package
    isn't installed. Kept as a distinct exception (not a bare ImportError)
    so callers -- e.g. backends/factory.py -- can catch it specifically
    and fall back to another backend if desired."""


def get_inspect_modules() -> SimpleNamespace:
    """Import and bundle the specific inspect_ai symbols this repo's
    adapter code needs. If this function's imports succeed, every module
    in backends/inspect_backend/ is compatible with the installed version.
    """
    try:
        from inspect_ai import Task, eval as inspect_eval
        from inspect_ai.dataset import Sample
        from inspect_ai.model import GenerateConfig
        from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, scorer
        from inspect_ai.solver import Generate, TaskState, solver
    except ImportError as exc:
        raise InspectAINotInstalled(
            "The 'inspect-ai' package is required to use InspectBackend but "
            "is not installed. Install it with `pip install inspect-ai` "
            "(see https://inspect.aisi.org.uk/), or use "
            "backends.native_backend.NativeBackend instead. "
            f"Original import error: {exc}"
        ) from exc

    return SimpleNamespace(
        Task=Task, eval=inspect_eval, Sample=Sample,
        solver=solver, Generate=Generate, TaskState=TaskState,
        scorer=scorer, Score=Score, Target=Target,
        CORRECT=CORRECT, INCORRECT=INCORRECT,
        GenerateConfig=GenerateConfig,
    )
