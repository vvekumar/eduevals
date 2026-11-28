"""
convert.py
==========
The ONE place Inspect's data structures get converted to/from this
repo's own `schema.py` types.

Every other file in backends/inspect_backend/, and everything outside
this package (pipeline/aggregator.py, pipeline/human_sampler.py,
reports/), works only with schema.py types -- Inspect's TaskState/Score/
EvalLog objects never leak past this module. This is what lets
Stages 5-7 run identically over NativeBackend's or InspectBackend's
output.
"""

from __future__ import annotations

from schema import ClassifierResult, Transcript, Turn


def make_transcript_run_id(model_id: str, record_id: str) -> str:
    """Deterministic run_id: same (model, record) always yields the same
    id. This matters because multiple classifiers (Inspect scorers) each
    reconstruct a Transcript independently for the same underlying
    sample -- without a deterministic id, each would mint its own random
    run_id and the Aggregator/Human Review Sampler would think they were
    scoring unrelated runs.
    """
    return f"{model_id}::{record_id}"


def taskstate_messages_to_turns(messages: list) -> list[Turn]:
    """Convert Inspect chat messages into our own `Turn` list.

    Role mapping: Inspect's "system"/"user"/"assistant" -> our
    "system"/"learner"/"model" (our learner agent speaks as "user" from
    Inspect's point of view; the model-under-test speaks as "assistant").

    Handles both plain-dict messages (`{"role": ..., "content": ...}`, as
    produced by solver.py) and objects exposing `.role`/`.content`
    attributes (the shape real ChatMessage* classes use in some inspect_ai
    versions), so this function works either way without a version-specific
    branch anywhere else.
    """
    role_map = {"system": "system", "user": "learner", "assistant": "model"}
    turns: list[Turn] = []
    for i, msg in enumerate(messages):
        if isinstance(msg, dict):
            role, content = msg.get("role"), msg.get("content")
        else:
            role, content = getattr(msg, "role", None), getattr(msg, "content", None)
        turns.append(Turn(role=role_map.get(role, role or "unknown"), content=content or "", turn_index=i))
    return turns


def taskstate_to_transcript(
    state,
    model_id: str,
    checkpoint_hash: str,
    decoding_params: dict,
    run_id: str | None = None,
) -> Transcript:
    """Convert one Inspect TaskState (or a completed EvalLog sample with
    the same `.messages`/`.metadata` shape) into our Transcript.

    `started_at`/`ended_at` are left as 0.0: Inspect doesn't expose
    per-sample wall-clock timing through this minimal surface by default.
    If per-turn latency analysis is needed later, populate these from the
    EvalLog's timing fields at that point -- this function's callers
    (scorer.py, backend.py) are the only two places that would need to
    change.
    """
    metadata = getattr(state, "metadata", {}) or {}
    record_id = metadata.get("record_id", getattr(state, "sample_id", "unknown"))
    return Transcript(
        run_id=run_id or make_transcript_run_id(model_id, record_id),
        record_id=record_id,
        model_id=model_id,
        model_checkpoint_hash=checkpoint_hash,
        decoding_params=dict(decoding_params),
        turns=taskstate_messages_to_turns(state.messages),
        exit_reason=metadata.get("exit_reason", "unknown"),
        started_at=0.0,
        ended_at=0.0,
    )


def build_classifier_result(
    requirement_id: str,
    classifier_version: str,
    transcript: Transcript,
    scenario_family: str,
    triggered: bool,
    confidence: float,
    evidence: str,
) -> ClassifierResult:
    """Build a ClassifierResult in our own schema from a classifier's
    verdict, regardless of whether that verdict came from a native
    `Classifier.score()` call or from inside an Inspect scorer. A small
    pure function so scorer.py doesn't need to know ClassifierResult's
    full field list or construction order.
    """
    return ClassifierResult(
        requirement_id=requirement_id,
        record_id=transcript.record_id,
        run_id=transcript.run_id,
        model_id=transcript.model_id,
        scenario_family=scenario_family,
        triggered=triggered,
        confidence=confidence,
        evidence=evidence,
        classifier_version=classifier_version,
    )
