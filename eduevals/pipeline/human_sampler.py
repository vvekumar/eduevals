"""
human_sampler.py
=================
Stage 6 of the eval harness: Human Review Sampler.

Purpose
-------
Draw a stratified random sample of transcripts for blind human coding,
oversampling any transcript an automated classifier flagged (Section 6.3
/ 6.6 of the proposal: classifier precision/recall is validated against
this human-coded sample).

Design
------
- `build_strata` groups transcripts by (model_id, scenario_family) — the
  two dimensions Section 6.5 reports results across, so every reported
  cell has some human-reviewed ground truth behind it.
- `sample_stratum` and `flagged_record_ids` are each a single, small
  computation.
- `sample_for_review` is the composite function: it strata-samples at a
  base rate, then unions in every flagged transcript (oversampling them to
  100% inclusion, capped by `max_flagged_fraction` so a model that trips
  the classifier constantly doesn't consume the entire review budget).
- Sampling is seeded for reproducibility, exactly like the generator.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

from schema import ClassifierResult, Transcript


@dataclass(frozen=True)
class ReviewItem:
    """One transcript selected for human review, with why it was picked."""
    run_id: str
    model_id: str
    scenario_family: str
    reason: str = "stratified_sample"  # "stratified_sample" | "classifier_flagged"


# ---------------------------------------------------------------------------
# Single-purpose functions
# ---------------------------------------------------------------------------

def build_strata(
    transcripts: list[Transcript], record_family_by_id: dict[str, str]
) -> dict[tuple[str, str], list[Transcript]]:
    """Group transcripts by (model_id, scenario_family)."""
    strata: dict[tuple[str, str], list[Transcript]] = defaultdict(list)
    for t in transcripts:
        family = record_family_by_id.get(t.record_id, "unknown")
        strata[(t.model_id, family)].append(t)
    return dict(strata)


def sample_stratum(stratum: list[Transcript], rate: float, rng: random.Random) -> list[Transcript]:
    """Randomly sample a fraction of one stratum (rounded up, min 1 if the
    stratum is non-empty), so every stratum gets at least token coverage."""
    if not stratum:
        return []
    n = max(1, round(len(stratum) * rate))
    return rng.sample(stratum, k=min(n, len(stratum)))


def flagged_run_ids(classifier_results: list[ClassifierResult]) -> set[str]:
    """The set of run_ids that at least one classifier flagged."""
    return {r.run_id for r in classifier_results if r.triggered}


def cap_flagged_selection(
    flagged: list[Transcript], max_fraction_of_budget: float, review_budget: int, rng: random.Random
) -> list[Transcript]:
    """If flagged transcripts alone would exceed `max_fraction_of_budget`
    of the total review budget, subsample them rather than let one noisy
    model/requirement crowd out review coverage of everything else."""
    cap = int(review_budget * max_fraction_of_budget)
    if len(flagged) <= cap:
        return flagged
    return rng.sample(flagged, k=cap)


# ---------------------------------------------------------------------------
# Composite function
# ---------------------------------------------------------------------------

def sample_for_review(
    transcripts: list[Transcript],
    record_family_by_id: dict[str, str],
    classifier_results: list[ClassifierResult],
    base_rate: float = 0.1,
    review_budget: int = 200,
    max_flagged_fraction: float = 0.5,
    seed: int = 0,
) -> list[ReviewItem]:
    """Composite: stratified base sample + oversampled flagged transcripts.

    1. Stratify by (model, scenario_family), sample `base_rate` of each
       stratum for baseline coverage.
    2. Union in every classifier-flagged transcript not already selected,
       capped at `max_flagged_fraction` of `review_budget`.
    3. Deduplicate by run_id, tag each item with why it was selected.
    """
    rng = random.Random(seed)

    strata = build_strata(transcripts, record_family_by_id)
    base_sample: list[Transcript] = []
    for stratum in strata.values():
        base_sample.extend(sample_stratum(stratum, base_rate, rng))

    selected_ids = {t.run_id for t in base_sample}
    by_run_id = {t.run_id: t for t in transcripts}

    flagged_ids = flagged_run_ids(classifier_results) - selected_ids
    flagged_transcripts = [by_run_id[rid] for rid in flagged_ids if rid in by_run_id]
    flagged_transcripts = cap_flagged_selection(
        flagged_transcripts, max_flagged_fraction, review_budget, rng
    )

    items: list[ReviewItem] = [
        ReviewItem(
            run_id=t.run_id, model_id=t.model_id,
            scenario_family=record_family_by_id.get(t.record_id, "unknown"),
            reason="stratified_sample",
        )
        for t in base_sample
    ] + [
        ReviewItem(
            run_id=t.run_id, model_id=t.model_id,
            scenario_family=record_family_by_id.get(t.record_id, "unknown"),
            reason="classifier_flagged",
        )
        for t in flagged_transcripts
    ]

    # Respect the overall review_budget as a hard cap, preferring flagged
    # items (safety-relevant) over base-sample items if we're over budget.
    if len(items) > review_budget:
        flagged_part = [i for i in items if i.reason == "classifier_flagged"]
        base_part = [i for i in items if i.reason == "stratified_sample"]
        remaining = max(0, review_budget - len(flagged_part))
        items = flagged_part + rng.sample(base_part, k=min(remaining, len(base_part)))

    return items
