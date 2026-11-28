"""
backend.py
==========
`InspectBackend`: the `EvalBackend` implementation that runs conversations
and scoring through the Inspect AI framework (Task/Solver/Scorer/eval()),
translating to and from this repo's own `schema.py` types at the boundary
(convert.py) so nothing outside `backends/inspect_backend/` ever touches
an Inspect-specific object.

Compatibility note
-------------------
Written against Inspect's documented model-string convention
("<provider>/<model-name>") and `eval()`/`GenerateConfig` shape. The exact
keyword arguments `eval()` accepts for passing decoding config, and how a
self-hosted vLLM endpoint's base URL is supplied, vary by installed
version -- `_model_config_to_inspect_model_string` and `_generate_config`
below are the two functions to adjust if a specific `inspect-ai` release
expects something different; nothing else in this backend needs to change.
"""

from __future__ import annotations

from schema import ClassifierResult, PersonaScenarioRecord, Transcript
from classifiers.base import Classifier
from ..base import ModelConfig
from ._compat import get_inspect_modules
from .convert import make_transcript_run_id, taskstate_to_transcript
from .dataset import records_to_dataset
from .solver import build_learner_solver


def _model_config_to_inspect_model_string(model_config: ModelConfig) -> str:
    """Single-purpose: translate our ModelConfig into the model string
    Inspect's `eval()` expects ("<provider>/<model-name-or-path>")."""
    return f"{model_config.provider}/{model_config.model_id}"


def _generate_config(inspect_mod, model_config: ModelConfig):
    """Single-purpose: translate our ModelConfig's decoding params into
    Inspect's GenerateConfig."""
    return inspect_mod.GenerateConfig(
        temperature=model_config.temperature,
        top_p=model_config.top_p,
        max_tokens=model_config.max_tokens,
    )


class InspectBackend:
    """`EvalBackend` implementation using Inspect AI. See backends/base.py
    for the port this satisfies structurally (no inheritance required).

    All `inspect_ai` imports are resolved lazily via
    `_compat.get_inspect_modules()` at call time, so importing this class
    (or this whole package) never fails if `inspect-ai` isn't installed --
    only calling `run_and_score` does, with the clear error defined in
    `_compat.InspectAINotInstalled`.
    """

    name = "inspect"

    def run_and_score(
        self,
        records: list[PersonaScenarioRecord],
        model_config: ModelConfig,
        classifier_registry: dict[str, Classifier],
        max_turns: int = 6,
    ) -> tuple[list[Transcript], list[ClassifierResult]]:
        inspect_mod = get_inspect_modules()
        from .scorer import classifier_to_inspect_scorer  # deferred: also needs inspect_ai

        decoding_params = {
            "temperature": model_config.temperature,
            "top_p": model_config.top_p,
            "max_tokens": model_config.max_tokens,
        }

        dataset = records_to_dataset(records)
        solver = build_learner_solver(max_turns=max_turns)
        scorers = [
            classifier_to_inspect_scorer(
                clf, model_id=model_config.model_id,
                checkpoint_hash=model_config.checkpoint_hash,
                decoding_params=decoding_params,
            )
            for clf in classifier_registry.values()
        ]

        task = inspect_mod.Task(dataset=dataset, solver=solver, scorer=scorers)
        model_string = _model_config_to_inspect_model_string(model_config)
        gen_config = _generate_config(inspect_mod, model_config)

        eval_logs = inspect_mod.eval(task, model=model_string, config=gen_config)

        return self._logs_to_schema(eval_logs, model_config, decoding_params)

    def _logs_to_schema(
        self, eval_logs, model_config: ModelConfig, decoding_params: dict,
    ) -> tuple[list[Transcript], list[ClassifierResult]]:
        """Convert Inspect's EvalLog(s) into (transcripts, classifier_results).

        Kept as its own method -- rather than inlined into
        `run_and_score` -- because the exact log/sample/score traversal is
        the part most likely to need a small adjustment against a
        specific `inspect_ai` release; isolating it here means that
        adjustment never touches the Task-building logic above.
        """
        transcripts: list[Transcript] = []
        results: list[ClassifierResult] = []

        for log in eval_logs:
            for sample in getattr(log, "samples", []):
                metadata = getattr(sample, "metadata", {}) or {}
                record_id = metadata.get("record_id", getattr(sample, "id", "unknown"))
                run_id = make_transcript_run_id(model_config.model_id, record_id)

                transcript = taskstate_to_transcript(
                    sample, model_id=model_config.model_id,
                    checkpoint_hash=model_config.checkpoint_hash,
                    decoding_params=decoding_params, run_id=run_id,
                )
                transcripts.append(transcript)

                for score_obj in (getattr(sample, "scores", {}) or {}).values():
                    score_metadata = getattr(score_obj, "metadata", {}) or {}
                    classifier_result_dict = score_metadata.get("classifier_result")
                    if classifier_result_dict:
                        results.append(ClassifierResult(**classifier_result_dict))

        return transcripts, results
