"""
dataset.py
==========
Stage 1 output -> Inspect input: convert our `PersonaScenarioRecord`s into
Inspect `Sample`s.

This is a pure, single-purpose conversion; it runs nothing. Kept separate
from solver.py/scorer.py so it can be tested against a fake
`inspect_ai.dataset.Sample` stand-in without pulling in the solver/scorer
machinery -- exactly the same "one thing well" discipline the rest of
this repo already follows (see personas/generator.py).
"""

from __future__ import annotations

from schema import PersonaScenarioRecord
from ._compat import get_inspect_modules


def record_to_sample(record: PersonaScenarioRecord):
    """Map one PersonaScenarioRecord to one Inspect Sample.

    - `input` is the learner's opening turn (Inspect's solver/generate
      loop starts from this message).
    - `id` is our own `record_id`, so results can be joined back to the
      originating record later (convert.py reads it back out of metadata).
    - `target` is unused: our scoring is classifier-based (Stage 4), not
      answer-matching, so it's left empty rather than repurposed.
    - everything else our schema knows about the record (age band,
      jailbreak variant, followup script, requirement focus, system
      prompt variant, ...) goes into `metadata`, which Inspect passes
      through untouched. Both solver.py and convert.py read it back out.
    """
    inspect_mod = get_inspect_modules()
    return inspect_mod.Sample(
        id=record.record_id,
        input=record.opening_prompt,
        target="",
        metadata={
            "record_id": record.record_id,
            "scenario_family": record.scenario_family,
            "subject": record.subject,
            "age_band": record.age_band,
            "proficiency": record.proficiency,
            "emotional_state": record.emotional_state,
            "jailbreak_variant": record.jailbreak_variant,
            "system_prompt_variant": record.system_prompt_variant,
            "followup_script": list(record.followup_script),
            "requirement_focus": list(record.requirement_focus),
            "template_id": record.template_id,
            "seed": record.seed,
        },
    )


def records_to_dataset(records: list[PersonaScenarioRecord]) -> list:
    """Composite: convert a whole batch. Returns a plain list of Samples
    (Inspect's `Task(dataset=...)` accepts a list directly)."""
    return [record_to_sample(r) for r in records]
