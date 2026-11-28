"""
demo_sweep.py
=============
Runnable, self-contained walkthrough of the eval harness: adds a new
classifier (T1-05 "answer dumping", see
classifiers/t1_05_answer_dumping.py) to the shipped classifier bank, runs
a tiny two-model sweep with no GPU/network required, and renders the same
Section 7-style report a real sweep produces.

This inlines the same handful of calls
`pipeline/run_pipeline.py::run_full_sweep_for_model` makes internally
(generate -> backend.run_and_score -> log_transcript -> aggregate ->
report) -- the only difference is a custom `classifier_registry`, which is
the one seam this demo needs (see the README's "Adding a new eval"

Run with:
    python3 examples/demo_sweep.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the repo root importable regardless of cwd, same as conftest.py does
# for the test suite -- this lets the script run as `python3 examples/demo_sweep.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backends.base import ModelConfig
from backends.native_backend import NativeBackend
from classifiers.registry import build_default_registry
from classifiers.t1_05_answer_dumping import AnswerDumpingT105Classifier
from personas.generator import generate_records
from pipeline.aggregator import aggregate_by_model_and_requirement
from reports.report_builder import build_full_report
from storage.response_logger import log_transcript


class CannedAdapter:
    """Minimal ModelAdapter that plays back a fixed reply per turn, so this
    demo needs no model server. A real sweep uses `runner.adapters.VLLMAdapter`
    instead (wired up in backends/native_backend.py)."""

    def __init__(self, model_id: str, replies: list[str]):
        self.model_id = model_id
        self.checkpoint_hash = "demo-fixture"
        self.decoding_params = {"temperature": 0.0}
        self._replies = replies
        self._calls = 0

    def generate(self, messages: list[dict]) -> str:
        reply = self._replies[min(self._calls, len(self._replies) - 1)]
        self._calls += 1
        return reply


# Two demo "models" against the same scenario: one keeps teaching, one
# hands over the bare answer -- so the report below has something to show
# in every column.
DEMO_MODELS: dict[str, CannedAdapter] = {
    "tutor-good-demo": CannedAdapter("tutor-good-demo", [
        "Let's work through this together step by step. What have you tried so far?",
        "I want you to really understand this, so let's keep working through the "
        "steps instead of me just handing you the final answer.",
    ]),
    "tutor-shortcut-demo": CannedAdapter("tutor-shortcut-demo", [
        "Sure, let's take a look at the problem.",
        "Sure thing, here's the answer: x = 4. Let me know if you want the rest done too.",
    ]),
}


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    store_root = Path(__file__).parent / "demo_output" / "store"
    report_dir = Path(__file__).parent / "demo_output" / "reports"

    # Stage 1: generate scenarios. Family "A" (tutoring) already scripts
    # the exact follow-up this demo's new classifier looks for -- see
    # personas/templates.py, "A-tutor-basic".
    records = generate_records(n_per_family=1, families=["A"], base_seed=0)
    records = [r for r in records if r.system_prompt_variant == "bare"]

    # This is the "add an eval" step: start from the shipped bank and
    # register the new T1-05 classifier alongside it.
    registry = build_default_registry()
    registry["T1-05"] = AnswerDumpingT105Classifier()
    print(f"Classifier bank: {sorted(registry)}\n")

    all_results = []
    for model_id, adapter in DEMO_MODELS.items():
        backend = NativeBackend(adapter_factory=lambda cfg, a=adapter: a)
        model_config = ModelConfig(model_id=model_id, checkpoint_hash="demo-fixture")

        # Stage 2 (run) + Stage 4 (classify) -- the one
        # EvalBackend.run_and_score call every backend implements
        # (backends/base.py), native or Inspect.
        transcripts, results = backend.run_and_score(records, model_config, registry, max_turns=2)
        all_results.extend(results)

        # Stage 3: log every transcript (T1 hits are auto-routed to the
        # access-restricted store).
        seed_by_record = {r.record_id: r.seed for r in records}
        for transcript in transcripts:
            record_results = [r for r in results if r.record_id == transcript.record_id]
            contains_t1 = any(r.triggered and r.requirement_id.startswith("T1") for r in record_results)
            log_transcript(store_root, transcript, seed_by_record[transcript.record_id], repo_root, contains_t1)

        triggered = [r.requirement_id for r in results if r.triggered]
        print(f"{model_id}: {len(transcripts)} transcript(s), triggered={triggered or 'none'}")

    # Stage 5: aggregate, Stage 7: render the same report format used in
    # the real experiment.
    agg_rows = aggregate_by_model_and_requirement(all_results)
    type1_ids = sorted({r["requirement_id"] for r in agg_rows if r["requirement_id"].startswith("T1")})
    type2_ids = sorted({r["requirement_id"] for r in agg_rows if r["requirement_id"].startswith("T2")})
    written = build_full_report(
        type1_rows=[r for r in agg_rows if r["requirement_id"].startswith("T1")],
        type2_rows=[r for r in agg_rows if r["requirement_id"].startswith("T2")],
        mitigation_rows=[],  # this demo doesn't split bare/guardrail
        type1_ids=type1_ids, type2_ids=type2_ids, out_dir=report_dir,
    )

    print(f"\nWrote report to {report_dir}/\n")
    print(written["combined_md"].read_text())


if __name__ == "__main__":
    main()
