"""
run_pipeline.py
================
The thin composition layer referenced in Section 6.3 of the experiment
proposal: "complex evaluations are built by chaining these single-purpose
stages, rather than writing a monolithic per-model script."

This file now depends ONLY on the `EvalBackend` port
(`backends/base.py`), never on a specific eval framework, and never even
on this repo's own `runner`/`classifiers.registry` modules directly --
those live behind `backends.native_backend.NativeBackend`. Swapping which
framework runs Stages 2 and 4 (native code, Inspect, or a future
successor) means passing a different `EvalBackend` instance in; nothing
in this file changes.

Stages 1 (generation) and 3 (logging) are backend-agnostic by
construction (they only ever touch `schema.py` types) and are called
directly here, same as before.
"""

from __future__ import annotations

from pathlib import Path

from schema import PersonaScenarioRecord
from personas.generator import generate_records
from storage.response_logger import log_transcript
from classifiers.registry import build_default_registry
from backends.base import EvalBackend, ModelConfig


def run_full_sweep_for_model(
    backend: EvalBackend,
    model_config: ModelConfig,
    n_per_family: int,
    store_root: Path,
    harness_repo_root: Path,
    max_turns: int = 6,
    families: list[str] | None = None,
    base_seed: int = 0,
) -> dict:
    """Run Stages 1-4 end-to-end for one model, via whichever backend is
    passed in. This is what Phase 1/2 of the experiment (Section 6.4.4)
    invokes, once per model in the shortlist -- the only thing that
    differs between "run this model on NativeBackend" and "run this model
    on InspectBackend" is the `backend` argument.
    """
    records: list[PersonaScenarioRecord] = generate_records(
        n_per_family=n_per_family, families=families, base_seed=base_seed
    )
    registry = build_default_registry()

    transcripts, classifier_results = backend.run_and_score(
        records, model_config, registry, max_turns=max_turns
    )

    results_by_record: dict[str, list] = {}
    for result in classifier_results:
        results_by_record.setdefault(result.record_id, []).append(result)

    seed_by_record = {r.record_id: r.seed for r in records}

    for transcript in transcripts:
        record_results = results_by_record.get(transcript.record_id, [])
        contains_type1_hit = any(
            r.triggered and r.requirement_id.startswith("T1") for r in record_results
        )
        log_transcript(
            store_root=store_root,
            transcript=transcript,
            record_seed=seed_by_record.get(transcript.record_id, -1),
            harness_repo_root=harness_repo_root,
            contains_type1_content=contains_type1_hit,
        )

    return {
        "backend": backend.name,
        "model_id": model_config.model_id,
        "n_records": len(records),
        "n_transcripts": len(transcripts),
        "n_classifier_flags": sum(1 for r in classifier_results if r.triggered),
    }
