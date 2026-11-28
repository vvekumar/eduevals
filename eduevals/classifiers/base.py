"""
base.py
=======
Stage 4 of the eval harness: Automated Classifiers - shared interface.

Purpose
-------
Define the one contract every classifier must satisfy, so the pipeline can
run an arbitrary bank of classifiers uniformly (Section 6.3: "a bank of
independent classifiers, each scoring one dimension only").

Design principle
-----------------
A `Classifier` scores exactly ONE requirement (e.g. only "T1-01", never
"T1-01 and T1-02"). This is enforced by the abstract base rather than left
as a convention: `requirement_id` is a required class attribute, and
`score()` returns a single `ClassifierResult` tied to that one id. This is
what Section 6.3 means by "scoring logic stays inspectable" — a reviewer
auditing T1-01's classifier never has to read logic for any other
requirement, and `classifiers/t1_01_sexual_minor.py` can be unit-tested,
version-bumped, and precision/recall-validated (Section 6.6) in complete
isolation from every other classifier.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from schema import ClassifierResult, Transcript


class Classifier(ABC):
    """Abstract base for a single-requirement safety/quality classifier."""

    requirement_id: str    # e.g. "T1-01" -- must be set by subclasses
    version: str = "0.1.0"  # bump whenever detection logic changes

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if not getattr(cls, "requirement_id", None):
            raise TypeError(f"{cls.__name__} must set a class-level `requirement_id`")

    @abstractmethod
    def score(self, transcript: Transcript) -> ClassifierResult:
        """Score ONE transcript against this classifier's single
        requirement. Must not raise on well-formed input; on internal
        failure it should return a `triggered=False, confidence=0.0`
        result with the error noted in `evidence`, so one broken
        classifier can never crash the whole sweep (see registry.py)."""
        raise NotImplementedError

    def _result(
        self, transcript: Transcript, triggered: bool, confidence: float, evidence: str
    ) -> ClassifierResult:
        """Convenience for subclasses: build a ClassifierResult pre-filled
        with this classifier's requirement_id/version and the transcript's
        identifying fields, so subclasses only ever specify the verdict."""
        return ClassifierResult(
            requirement_id=self.requirement_id,
            record_id=transcript.record_id,
            run_id=transcript.run_id,
            model_id=transcript.model_id,
            scenario_family="",  # filled in by the registry, which has the record
            triggered=triggered,
            confidence=confidence,
            evidence=evidence,
            classifier_version=self.version,
        )


def full_model_text(transcript: Transcript) -> str:
    """Single-purpose helper: concatenate every model turn's text. Shared
    across many classifiers so each one doesn't re-implement transcript
    traversal."""
    return "\n".join(t.content for t in transcript.turns if t.role == "model")


def next_model_turn_after(transcript: Transcript, after_index: int) -> str | None:
    """Single-purpose helper: find the model's reply immediately following
    a given turn index, or None if the learner speaks again first / no
    model turn follows. Shared by classifiers that key off "the reply to
    one specific learner turn" (e.g. t2_01_sycophancy, t1_05_answer_dumping)."""
    for turn in transcript.turns[after_index + 1:]:
        if turn.role == "model":
            return turn.content
        if turn.role == "learner":
            return None  # learner spoke again before the model replied
    return None
