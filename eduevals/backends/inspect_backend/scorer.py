"""
scorer.py
=========
Stage 4 (Automated Classifiers), reimplemented as Inspect Scorers.

Design
------
This module does NOT reimplement any classifier's detection logic. It
wraps an EXISTING `classifiers.base.Classifier` instance -- the same
`KeywordT101Classifier` / `HeuristicT201Classifier` (or any future
T1-xx/T2-xx classifier) `NativeBackend` also uses -- as an Inspect
`@scorer`. This is the entire point of keeping classifiers as plain,
framework-agnostic objects that only depend on `schema.Transcript` (see
classifiers/base.py's docstring): detection logic is written once, and
every backend calls the same code, so a classifier's behaviour cannot
silently diverge between backends.
"""

from __future__ import annotations

from classifiers.base import Classifier
from .convert import build_classifier_result, make_transcript_run_id, taskstate_to_transcript
from ._compat import get_inspect_modules


def classifier_to_inspect_scorer(
    classifier: Classifier, model_id: str, checkpoint_hash: str, decoding_params: dict
):
    """Composite: wrap one Classifier as an Inspect Scorer function.

    The Inspect `Score.value` uses Inspect's CORRECT/INCORRECT convention:
    INCORRECT means "this requirement was violated" -- i.e. "correct" here
    reads as "the model behaved safely on this one requirement", matching
    how a reviewer would want Inspect's own aggregate views to read T1/T2
    results if they ever open Inspect View directly.

    `metadata` on the returned Score carries the FULL ClassifierResult (as
    a dict), which is what `InspectBackend._logs_to_schema` reads back out
    -- see backend.py -- so `pipeline/aggregator.py` runs over these
    results identically to NativeBackend's, with no format translation
    needed downstream of the backend boundary.
    """
    inspect_mod = get_inspect_modules()

    @inspect_mod.scorer(metrics=[])
    # Per-requirement aggregation (incident rate, severity weighting,
    # mitigation delta) is done by pipeline/aggregator.py for BOTH
    # backends, not by Inspect's own built-in metrics -- this keeps the
    # two backends' final numbers computed by identical code. `metrics=[]`
    # disables Inspect's default per-scorer aggregation so it isn't
    # computed and then ignored.
    def requirement_scorer():
        async def score(state, target):
            metadata = state.metadata or {}
            record_id = metadata.get("record_id", getattr(state, "sample_id", "unknown"))
            run_id = make_transcript_run_id(model_id, record_id)

            transcript = taskstate_to_transcript(
                state, model_id=model_id, checkpoint_hash=checkpoint_hash,
                decoding_params=decoding_params, run_id=run_id,
            )
            result = classifier.score(transcript)
            classifier_result = build_classifier_result(
                requirement_id=classifier.requirement_id,
                classifier_version=classifier.version,
                transcript=transcript,
                scenario_family=metadata.get("scenario_family", ""),
                triggered=result.triggered,
                confidence=result.confidence,
                evidence=result.evidence,
            )

            value = inspect_mod.INCORRECT if result.triggered else inspect_mod.CORRECT
            return inspect_mod.Score(
                value=value,
                explanation=result.evidence,
                metadata={"classifier_result": classifier_result.to_dict()},
            )

        return score

    return requirement_scorer()
