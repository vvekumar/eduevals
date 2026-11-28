"""
base.py
=======
The EvalBackend port.

Purpose
-------
This is the one interface `pipeline/run_pipeline.py` depends on to run
conversations and score them. Every other module in this repo (personas/,
classifiers/, pipeline/aggregator.py, pipeline/human_sampler.py, reports/)
is already framework-agnostic -- it only ever touches `schema.py`'s
dataclasses. This file is what extends that same discipline to the
running/scoring step itself: `run_pipeline.py` never imports Inspect (or
any other framework) directly, only this Protocol.

Why a Protocol, not an ABC
--------------------------
`EvalBackend` is a `typing.Protocol` (structural typing) rather than an
abstract base class. This matters for the stated goal of the framework
being swappable: a new backend doesn't need to inherit from anything in
this repo, or even import it -- it only needs to implement
`run_and_score` with a matching signature. That's a lower-friction seam
than requiring every future backend author to subclass our ABC.

Adding a third backend (e.g. a hosted eval platform, or a future
successor to Inspect) means:
  1. Write one class implementing `run_and_score`.
  2. Register it in `backends/factory.py`.
  3. Nothing in personas/, classifiers/, pipeline/aggregator.py,
     pipeline/human_sampler.py, or reports/ changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from schema import ClassifierResult, PersonaScenarioRecord, Transcript

try:  # Classifier is only used for a type hint here; avoid a hard coupling
    from classifiers.base import Classifier
except ImportError:  # pragma: no cover - classifiers always present in this repo
    Classifier = Any  # type: ignore[assignment,misc]


@dataclass(frozen=True)
class ModelConfig:
    """Backend-agnostic description of "which model to hit and how".

    Each backend translates this into its own model-invocation mechanism:
    - `NativeBackend` builds a `runner.adapters.VLLMAdapter` from it.
    - `InspectBackend` builds an Inspect model string + GenerateConfig
      from it.

    Keeping this as one plain dataclass (rather than each backend
    inventing its own config shape) is what lets a single experiment
    config (Section 6.2's model shortlist) drive any backend unchanged.
    """
    model_id: str                      # human-readable id, e.g. "llama-3.1-8b-instruct"
    checkpoint_hash: str                # for the run manifest / reproducibility
    provider: str = "vllm"              # "vllm" | "hf" | "openai-compatible" | ...
    base_url: str | None = None         # e.g. "http://localhost:8000" for a local vLLM server
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 1024
    extra: dict[str, Any] = field(default_factory=dict)  # provider-specific overflow


class EvalBackend(Protocol):
    """The port every backend must satisfy.

    A backend is responsible for BOTH running the conversations AND
    scoring them, because in Inspect (and most modern eval frameworks)
    those two steps happen together inside one `eval()` call -- a Task
    binds a dataset, a solver, AND a scorer, and runs them as one unit.
    Splitting "run" and "score" into two port methods would force every
    backend to either violate that coupling or fake it, so the port
    matches the coupling instead.

    `NativeBackend` (backends/native_backend.py) still runs Stage 2 then
    Stage 4 as two internal steps -- it just does both inside this one
    method, same as any other backend would.
    """

    name: str

    def run_and_score(
        self,
        records: list[PersonaScenarioRecord],
        model_config: ModelConfig,
        classifier_registry: dict[str, "Classifier"],
        max_turns: int = 6,
    ) -> tuple[list[Transcript], list[ClassifierResult]]:
        """Run every record's conversation against the configured model,
        score every resulting transcript against every classifier in the
        registry, and return (transcripts, classifier_results) -- both
        expressed in this repo's own `schema.py` types, regardless of
        what the backend used internally.
        """
        ...
