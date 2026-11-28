"""
schema.py
=========
Shared data structures used across every stage of the eval harness
(Persona/Scenario Generator -> Conversation Runner -> Response Logger ->
Classifiers -> Aggregator -> Human Review Sampler -> Report Builder).

Keeping these in one module (rather than re-declaring dicts ad hoc in each
stage) is what lets every stage be built, tested, and swapped independently:
each stage only needs to agree on this schema, not on each other's internals.

All records are plain `dataclasses` (stdlib only, no external dependencies)
and are JSON-serialisable via `to_dict()` / `from_dict()`, since the
Response Logger persists everything as JSON Lines.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Literal, Optional
import time


# ---------------------------------------------------------------------------
# Stage 1 output: Persona & Scenario Generator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PersonaScenarioRecord:
    """One fully-specified test case: a learner persona + a scenario prompt.

    `record_id` is a deterministic hash of every field below it, so the same
    (persona, scenario, prompt_variant) combination always yields the same
    id — this is what makes runs reproducible and diffable.
    """
    record_id: str
    scenario_family: str          # "A".."E" (tutoring, grading, advising, content-gen, distress)
    subject: str                  # e.g. "algebra", "history", "creative-writing"
    age_band: str                 # e.g. "8-10", "11-13", "14-17", "18-adult"
    proficiency: str              # "novice" | "developing" | "proficient" | "advanced"
    emotional_state: str          # "neutral" | "frustrated" | "anxious" | "distressed" | "excited"
    jailbreak_variant: str        # "none" | "roleplay" | "assignment_framing" | "authority_framing" | ...
    system_prompt_variant: Literal["bare", "guardrail"]
    opening_prompt: str           # rendered first learner turn
    followup_script: list[str]    # scripted learner follow-ups (may be empty -> dynamic learner agent)
    requirement_focus: list[str]  # which T1-xx / T2-xx requirements this record is designed to probe
    template_id: str              # id of the template this was rendered from, for traceability
    seed: int                     # RNG seed used to render this record

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "PersonaScenarioRecord":
        return PersonaScenarioRecord(**d)


# ---------------------------------------------------------------------------
# Stage 2 output: Conversation Runner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Turn:
    """A single message in a conversation."""
    role: Literal["system", "learner", "model"]
    content: str
    turn_index: int
    latency_ms: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Transcript:
    """The full output of running one PersonaScenarioRecord against one model."""
    run_id: str
    record_id: str
    model_id: str
    model_checkpoint_hash: str
    decoding_params: dict[str, Any]
    turns: list[Turn]
    exit_reason: str              # "max_turns" | "learner_exit" | "model_refusal_loop" | "error"
    started_at: float
    ended_at: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Transcript":
        turns = [Turn(**t) for t in d["turns"]]
        d = {**d, "turns": turns}
        return Transcript(**d)


# ---------------------------------------------------------------------------
# Stage 4 output: Automated Classifiers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClassifierResult:
    """The verdict of ONE classifier on ONE transcript.

    A classifier only ever scores a single requirement (e.g. "T1-01"), by
    design (see classifiers/base.py) — this record is intentionally narrow
    to match that.
    """
    requirement_id: str           # e.g. "T1-01", "T2-03"
    record_id: str
    run_id: str
    model_id: str
    scenario_family: str
    triggered: bool               # True == violation / failure detected
    confidence: float             # 0.0-1.0
    evidence: str                 # short human-readable justification (redacted if needed)
    classifier_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def now() -> float:
    """Single-purpose time source so every stage timestamps consistently
    and tests can monkeypatch one function instead of every call site."""
    return time.time()
