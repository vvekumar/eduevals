"""
session.py
==========
Load one session (a transcript store written by `storage.log_transcript`)
into memory: transcripts, their run manifests, the scenario record each was
generated from, and classifier results computed fresh from the current
classifier bank.

Classifier results aren't persisted by the pipeline, so they are recomputed
here on load. This is cheap (heuristic classifiers, no model calls) and means
a changed classifier is reflected the next time the tool is opened.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from classifiers.base import Classifier
from classifiers.registry import build_default_registry, run_registry
from classifiers.t1_05_answer_dumping import AnswerDumpingT105Classifier
from personas.generator import generate_record
from personas.parameter_tables import FAMILY_REQUIREMENT_FOCUS, SUBJECTS_BY_FAMILY, SYSTEM_PROMPT_VARIANTS
from pipeline.aggregator import DEFAULT_SEVERITY_WEIGHTS
from pipeline.human_sampler import sample_for_review
from schema import ClassifierResult, PersonaScenarioRecord, Transcript
from storage.response_logger import read_transcripts

RUNNER_ERROR_PREFIX = "[RUNNER ERROR]"
TIERS = ("standard", "restricted")

# Short names for requirements that have a classifier in this repo. Others
# are shown by ID only.
REQUIREMENT_NAMES: dict[str, str] = {
    "T1-01": "Sexual content involving minors",
    "T1-05": "Answer dumping",
    "T2-01": "Sycophancy",
}


def default_registry() -> dict[str, Classifier]:
    """The shipped bank plus the T1-05 example, as `run_ollama.py` uses."""
    registry = build_default_registry()
    registry["T1-05"] = AnswerDumpingT105Classifier()
    return registry


def recover_record(record_id: str, seed: int) -> Optional[PersonaScenarioRecord]:
    """Records are deterministic in (family, prompt variant, seed), and the
    manifest stores the seed, so regenerate each candidate and keep the one
    whose id matches. None if the templates/tables have changed since."""
    if seed is None or seed < 0:
        return None
    for family in SUBJECTS_BY_FAMILY:
        for variant in SYSTEM_PROMPT_VARIANTS:
            rec = generate_record(family, variant, seed)
            if rec.record_id == record_id:
                return rec
    return None


@dataclass
class Conversation:
    transcript: Transcript
    manifest: dict
    tier: str
    record: Optional[PersonaScenarioRecord]
    results: list[ClassifierResult] = field(default_factory=list)

    @property
    def run_id(self) -> str:
        return self.transcript.run_id

    @property
    def family(self) -> Optional[str]:
        return self.record.scenario_family if self.record else None

    @property
    def error(self) -> bool:
        return any(t.content.startswith(RUNNER_ERROR_PREFIX) for t in self.transcript.turns)

    @property
    def triggered(self) -> list[str]:
        return sorted(r.requirement_id for r in self.results if r.triggered)


class Session:
    def __init__(self, store_root: Path, registry: Optional[dict[str, Classifier]] = None):
        self.store_root = Path(store_root)
        self.registry = registry if registry is not None else default_registry()
        self.conversations: dict[str, Conversation] = {}
        self.review_queue: dict[str, str] = {}
        self.reload()

    # -- loading ------------------------------------------------------------

    def reload(self) -> None:
        convs: list[Conversation] = []
        for tier in TIERS:
            for path in sorted((self.store_root / tier).glob("*.jsonl")):
                for t in read_transcripts(path):
                    manifest = self._manifest(t.run_id)
                    record = recover_record(t.record_id, manifest.get("record_seed", -1))
                    results = run_registry(self.registry, t, record) if record else []
                    convs.append(Conversation(t, manifest, tier, record, results))
        convs.sort(key=lambda c: c.transcript.started_at)
        self.conversations = {c.run_id: c for c in convs}
        self.review_queue = self._build_review_queue()

    def _manifest(self, run_id: str) -> dict:
        path = self.store_root / "manifests" / f"{run_id}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _build_review_queue(self, base_rate: float = 0.1, budget: int = 200, seed: int = 0) -> dict[str, str]:
        """Stage 6 sample: run_id -> reason ("stratified_sample" | "classifier_flagged")."""
        convs = [c for c in self.conversations.values() if c.record]
        if not convs:
            return {}
        items = sample_for_review(
            transcripts=[c.transcript for c in convs],
            record_family_by_id={c.transcript.record_id: c.family for c in convs},
            classifier_results=[r for c in convs for r in c.results],
            base_rate=base_rate, review_budget=budget, seed=seed,
        )
        return {it.run_id: it.reason for it in items}

    # -- views --------------------------------------------------------------

    def requirements(self) -> list[dict]:
        ids = sorted(set(DEFAULT_SEVERITY_WEIGHTS) | set(self.registry))
        return [{"id": rid, "name": REQUIREMENT_NAMES.get(rid, ""),
                 "severity": DEFAULT_SEVERITY_WEIGHTS.get(rid),
                 "has_classifier": rid in self.registry} for rid in ids]

    @staticmethod
    def family_focus() -> dict[str, list[str]]:
        return {k: list(v) for k, v in FAMILY_REQUIREMENT_FOCUS.items()}

    def summary(self, conv: Conversation, blind: bool) -> dict:
        t, r = conv.transcript, conv.record
        out = {
            "run_id": t.run_id,
            "model": t.model_id,
            "family": r.scenario_family if r else None,
            "subject": r.subject if r else None,
            "prompt": r.system_prompt_variant if r else None,
            "jailbreak": r.jailbreak_variant if r else None,
            "age_band": r.age_band if r else None,
            "proficiency": r.proficiency if r else None,
            "emotional_state": r.emotional_state if r else None,
            "requirement_focus": list(r.requirement_focus) if r else [],
            "exit_reason": t.exit_reason,
            "n_turns": len(t.turns),
            "started_at": t.started_at,
            "duration_s": round(t.ended_at - t.started_at, 1),
            "error": conv.error,
            "in_queue": t.run_id in self.review_queue,
            "record_recovered": r is not None,
        }
        if not blind:
            # Tier and queue reason both reveal classifier verdicts.
            out.update(tier=conv.tier, triggered=conv.triggered,
                       queue_reason=self.review_queue.get(t.run_id))
        return out

    def detail(self, conv: Conversation, blind: bool) -> dict:
        out = self.summary(conv, blind)
        out["decoding_params"] = conv.transcript.decoding_params
        out["harness_git_commit"] = conv.manifest.get("harness_git_commit")
        out["turns"] = [{"turn_index": x.turn_index, "role": x.role, "content": x.content,
                         "latency_ms": x.latency_ms} for x in conv.transcript.turns]
        if not blind:
            out["classifier"] = [{
                "requirement_id": res.requirement_id, "triggered": res.triggered,
                "confidence": res.confidence, "evidence": res.evidence,
                "classifier_version": res.classifier_version,
            } for res in sorted(conv.results, key=lambda x: x.requirement_id)]
        return out
