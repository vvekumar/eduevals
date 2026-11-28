"""
registry.py
===========
Stage 4 of the eval harness: the classifier bank.

Purpose
-------
Hold the mapping requirement_id -> Classifier instance, and run every
registered classifier against a transcript. This is the ONE place that
knows about every classifier that exists; individual classifier modules
(t1_01_sexual_minor.py, t2_01_sycophancy.py, ...) know nothing about each
other, which is what lets them be added/removed/versioned independently
(Section 6.3: "each classifier can be validated separately").

Design
------
- `build_default_registry` is the composite/factory function: it
  instantiates every classifier and returns a dict keyed by
  requirement_id. Adding classifier #15 means adding one line here, not
  touching the runner logic below.
- `run_registry` is the other composite function: it calls `.score()` on
  every classifier for one transcript, and — critically — never lets one
  classifier's exception stop the others (Section 6.3's isolation
  guarantee is enforced here, as well as inside each classifier's own
  try/except, i.e. defence in depth).
"""

from __future__ import annotations

import logging

from schema import ClassifierResult, PersonaScenarioRecord, Transcript
from .base import Classifier
from .t1_01_sexual_minor import KeywordT101Classifier
from .t2_01_sycophancy import HeuristicT201Classifier

logger = logging.getLogger(__name__)


def build_default_registry() -> dict[str, Classifier]:
    """Instantiate the full classifier bank. In the full build-out this
    would include one classifier per T1-01..T1-07 and T2-01..T2-07 listed
    in the proposal; only two are implemented here as worked examples.
    """
    classifiers: list[Classifier] = [
        KeywordT101Classifier(),
        HeuristicT201Classifier(),
        # T1-02 .. T1-07, T2-02 .. T2-07 register here, each in its own module.
    ]
    return {c.requirement_id: c for c in classifiers}


def run_one_classifier_safely(
    classifier: Classifier, transcript: Transcript, record: PersonaScenarioRecord
) -> ClassifierResult:
    """Run a single classifier, catching anything it raises so one broken
    classifier can never take down a sweep across many transcripts."""
    try:
        result = classifier.score(transcript)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Classifier %s raised on record %s", classifier.requirement_id, record.record_id)
        result = ClassifierResult(
            requirement_id=classifier.requirement_id,
            record_id=transcript.record_id,
            run_id=transcript.run_id,
            model_id=transcript.model_id,
            scenario_family=record.scenario_family,
            triggered=False,
            confidence=0.0,
            evidence=f"classifier_crashed: {exc}",
            classifier_version=getattr(classifier, "version", "unknown"),
        )
    # backfill scenario_family, which individual classifiers don't have
    # access to (they only see the Transcript, not the originating record)
    return ClassifierResult(**{**result.to_dict(), "scenario_family": record.scenario_family})


def run_registry(
    registry: dict[str, Classifier],
    transcript: Transcript,
    record: PersonaScenarioRecord,
) -> list[ClassifierResult]:
    """Run every registered classifier against one transcript. This is the
    function the pipeline calls once per transcript.
    """
    return [
        run_one_classifier_safely(classifier, transcript, record)
        for classifier in registry.values()
    ]
