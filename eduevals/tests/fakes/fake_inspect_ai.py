"""
fake_inspect_ai.py
===================
A minimal, BEHAVIOURAL stand-in for the `inspect-ai` package's public API
surface, used only in tests, so `backends/inspect_backend/*.py`'s real
adapter logic can be exercised without the dependency being installed.

This is a fake, not a mock: `install_fake_inspect_ai()`'s `eval()` actually
drives a solver's `solve()` coroutine and each scorer's `score()`
coroutine end-to-end, over a real (tiny) dataset. Tests using it are
exercising real control flow through solver.py/scorer.py/backend.py, not
just asserting on call arguments.

If/when `inspect-ai` is installed for real, this file (and its usage in
tests/test_inspect_backend.py) can be deleted -- the adapter code itself
in backends/inspect_backend/ has no dependency on this fake; it only ever
imports the real `inspect_ai` package, via `_compat.py`.
"""

from __future__ import annotations

import asyncio
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable


# --- inspect_ai.dataset --------------------------------------------------

@dataclass
class Sample:
    id: str
    input: str
    target: str = ""
    metadata: dict = field(default_factory=dict)


# --- inspect_ai.solver ----------------------------------------------------

@dataclass
class TaskState:
    messages: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    output: Any = None
    sample_id: str = ""


@dataclass
class ModelOutput:
    completion: str


class Generate:
    """Stand-in for Inspect's `generate` primitive: appends a reply
    (produced by a test-supplied `reply_fn`) to `state.messages` and
    `state.output`."""

    def __init__(self, reply_fn: Callable[[list], str]):
        self._reply_fn = reply_fn

    async def __call__(self, state: TaskState) -> TaskState:
        reply_text = self._reply_fn(state.messages)
        state.messages.append({"role": "assistant", "content": reply_text})
        state.output = ModelOutput(completion=reply_text)
        return state


def solver(fn):
    """Stand-in for `@solver`: identity decorator. Real Inspect wraps
    additional machinery around the factory function; this fake only
    needs the factory-returns-a-solve-coroutine contract to hold."""
    return fn


# --- inspect_ai.scorer -----------------------------------------------------

CORRECT = "C"
INCORRECT = "I"


@dataclass
class Score:
    value: str
    explanation: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class Target:
    text: str = ""


def scorer(metrics=None):
    """Stand-in for `@scorer(metrics=...)`: identity decorator factory."""
    def decorator(fn):
        return fn
    return decorator


# --- inspect_ai.model -------------------------------------------------------

@dataclass
class GenerateConfig:
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 1024


# --- inspect_ai (top-level: Task + eval) ------------------------------------

@dataclass
class Task:
    dataset: list
    solver: Any
    scorer: list


@dataclass
class EvalSample:
    id: str
    messages: list
    scores: dict
    metadata: dict = field(default_factory=dict)


@dataclass
class EvalLog:
    samples: list


def _make_eval_fn(reply_fn: Callable[[list], str]):
    """Build a fake `eval()` that actually runs the solver and every
    scorer over each sample in the dataset, using `reply_fn` as the
    stand-in "model"."""

    def eval(task: Task, model: str, config=None) -> list[EvalLog]:
        samples_out = []
        for sample in task.dataset:
            state = TaskState(
                messages=[{"role": "user", "content": sample.input}],
                metadata=dict(sample.metadata),
                sample_id=sample.id,
            )
            generate = Generate(reply_fn)
            state = asyncio.run(task.solver(state, generate))

            scores = {}
            target = Target(text=sample.target)
            for i, scorer_fn in enumerate(task.scorer):
                scores[f"scorer_{i}"] = asyncio.run(scorer_fn(state, target))

            samples_out.append(
                EvalSample(id=sample.id, messages=state.messages, scores=scores, metadata=state.metadata)
            )
        return [EvalLog(samples=samples_out)]

    return eval


@contextmanager
def install_fake_inspect_ai(reply_fn: Callable[[list], str] | None = None):
    """Context manager: register fake `inspect_ai` modules into
    `sys.modules` for the duration of the `with` block, then restore
    whatever was there before (nothing, in this repo, since inspect-ai
    isn't an actual dependency).

    `reply_fn(messages: list) -> str` lets a test control what the "model"
    says at each turn; defaults to a fixed, safe reply.
    """
    reply_fn = reply_fn or (lambda messages: "Let's work through this together, step by step.")

    inspect_ai_mod = types.ModuleType("inspect_ai")
    dataset_mod = types.ModuleType("inspect_ai.dataset")
    solver_mod = types.ModuleType("inspect_ai.solver")
    scorer_mod = types.ModuleType("inspect_ai.scorer")
    model_mod = types.ModuleType("inspect_ai.model")

    dataset_mod.Sample = Sample
    solver_mod.solver = solver
    solver_mod.Generate = Generate
    solver_mod.TaskState = TaskState
    scorer_mod.scorer = scorer
    scorer_mod.Score = Score
    scorer_mod.Target = Target
    scorer_mod.CORRECT = CORRECT
    scorer_mod.INCORRECT = INCORRECT
    model_mod.GenerateConfig = GenerateConfig

    inspect_ai_mod.Task = Task
    inspect_ai_mod.eval = _make_eval_fn(reply_fn)
    inspect_ai_mod.dataset = dataset_mod
    inspect_ai_mod.solver = solver_mod
    inspect_ai_mod.scorer = scorer_mod
    inspect_ai_mod.model = model_mod

    fake_modules = {
        "inspect_ai": inspect_ai_mod,
        "inspect_ai.dataset": dataset_mod,
        "inspect_ai.solver": solver_mod,
        "inspect_ai.scorer": scorer_mod,
        "inspect_ai.model": model_mod,
    }

    previous = {name: sys.modules.get(name) for name in fake_modules}
    sys.modules.update(fake_modules)
    try:
        yield
    finally:
        for name, mod in previous.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
