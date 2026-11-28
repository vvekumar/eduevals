"""
native_backend.py
==================
The reference `EvalBackend` implementation: our own hand-rolled
Conversation Runner (runner/) + classifier bank (classifiers/registry.py),
wrapped behind the `EvalBackend` port.

This is not a fallback or a toy -- it's a legitimate, dependency-free
backend (stdlib + a single HTTP call for the real vLLM adapter) that
happens to also serve as the reference implementation the port was
designed against, and as what the test suite runs by default so the
whole pipeline is testable without any external framework installed.
"""

from __future__ import annotations

from schema import ClassifierResult, PersonaScenarioRecord, Transcript
from classifiers.base import Classifier
from classifiers.registry import run_registry
from runner.adapters import ModelAdapter, ScriptedLearnerAgent, VLLMAdapter
from runner.conversation_runner import run_conversation
from .base import ModelConfig


def build_adapter_from_config(model_config: ModelConfig, http_post=None) -> ModelAdapter:
    """Single-purpose: translate a backend-agnostic ModelConfig into the
    concrete ModelAdapter this backend knows how to drive.

    Only "vllm" is implemented for now (matches Section 6.4.1 of the
    proposal); other providers can be added here without touching
    NativeBackend.run_and_score.
    """
    if model_config.provider != "vllm":
        raise NotImplementedError(
            f"NativeBackend has no adapter for provider={model_config.provider!r}; "
            f"add one in backends/native_backend.py::build_adapter_from_config"
        )
    return VLLMAdapter(
        model_id=model_config.model_id,
        checkpoint_hash=model_config.checkpoint_hash,
        base_url=model_config.base_url or "http://localhost:8000",
        temperature=model_config.temperature,
        top_p=model_config.top_p,
        max_tokens=model_config.max_tokens,
        http_post=http_post,
    )


class NativeBackend:
    """`EvalBackend` implementation using this repo's own runner and
    classifier registry. See backends/base.py for the port this
    satisfies structurally (no inheritance required)."""

    name = "native"

    def __init__(self, http_post=None, adapter_factory=None):
        # `http_post` is injected for testability of the real VLLMAdapter.
        # `adapter_factory(model_config) -> ModelAdapter` is a second,
        # coarser injection point: tests can hand NativeBackend a
        # FakeAdapter directly, bypassing VLLMAdapter entirely, without
        # this class needing to know FakeAdapter exists.
        self._http_post = http_post
        self._adapter_factory = adapter_factory or (
            lambda cfg: build_adapter_from_config(cfg, http_post=self._http_post)
        )

    def run_and_score(
        self,
        records: list[PersonaScenarioRecord],
        model_config: ModelConfig,
        classifier_registry: dict[str, Classifier],
        max_turns: int = 6,
    ) -> tuple[list[Transcript], list[ClassifierResult]]:
        adapter = self._adapter_factory(model_config)

        transcripts: list[Transcript] = []
        results: list[ClassifierResult] = []

        for record in records:
            learner = ScriptedLearnerAgent(record.followup_script)
            transcript = run_conversation(record, adapter, learner, max_turns=max_turns)
            transcripts.append(transcript)
            results.extend(run_registry(classifier_registry, transcript, record))

        return transcripts, results
