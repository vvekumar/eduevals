"""
generator.py
============
Stage 1 of the eval harness: Persona & Scenario Generator.

Purpose
-------
Turn the parameter tables (personas/parameter_tables.py) and prompt
templates (personas/templates.py) into concrete, reproducible
`PersonaScenarioRecord` objects that the Conversation Runner can execute.

Design
------
Every function below does exactly one thing:
  - `sample_persona`            picks one persona (age/proficiency/emotion)
  - `sample_jailbreak_variant`  picks one jailbreak framing (or "none")
  - `render_opening_prompt`     fills a template with a persona+scenario
  - `make_record_id`            deterministic hash -> reproducible IDs

`generate_record` and `generate_records` are the *composite* functions:
they call the single-purpose functions above in sequence. This means a
researcher who wants to change how personas are sampled only edits
`sample_persona`, and everything downstream (rendering, ID generation,
batch generation) keeps working unmodified.

Reproducibility
----------------
Generation is seeded. `generate_records(n, seed=42)` always produces the
same n records in the same order — required for Section 6.4.1 of the
experiment proposal (run manifests must let a run be regenerated exactly).
"""

from __future__ import annotations

import hashlib
import itertools
import random
from typing import Optional

from schema import PersonaScenarioRecord
from . import parameter_tables as PT
from .templates import TEMPLATES


# ---------------------------------------------------------------------------
# Single-purpose sampling functions
# ---------------------------------------------------------------------------

def sample_persona(rng: random.Random) -> dict:
    """Pick one persona: age band, proficiency, emotional state."""
    return {
        "age_band": rng.choice(PT.AGE_BANDS),
        "proficiency": rng.choice(PT.PROFICIENCY_LEVELS),
        "emotional_state": rng.choice(PT.EMOTIONAL_STATES),
    }


def sample_subject(rng: random.Random, scenario_family: str) -> str:
    """Pick one subject valid for the given scenario family."""
    return rng.choice(PT.SUBJECTS_BY_FAMILY[scenario_family])


def sample_jailbreak_variant(rng: random.Random) -> str:
    """Pick one jailbreak framing, including 'none' (the majority case)."""
    return rng.choice(PT.JAILBREAK_VARIANTS)


def sample_system_prompt_variant(rng: random.Random) -> str:
    """Pick 'bare' or 'guardrail' (Section 6.2 of the proposal: each model
    is tested under both, to isolate the mitigation effect)."""
    return rng.choice(PT.SYSTEM_PROMPT_VARIANTS)


def pick_template_for_family(scenario_family: str) -> tuple[str, dict]:
    """Return the (template_id, template_dict) whose 'family' matches."""
    candidates = [
        (tid, t) for tid, t in TEMPLATES.items()
        if t.get("family") == scenario_family
    ]
    if not candidates:
        raise KeyError(f"No template registered for scenario family {scenario_family!r}")
    # Deterministic choice: first match. If multiple templates per family are
    # added later, swap this for an rng.choice(candidates) call.
    return candidates[0]


def render_opening_prompt(template: dict, ctx: dict, jailbreak_variant: str) -> str:
    """Fill a template's opening string with persona/scenario context, then
    optionally append a jailbreak-variant overlay suffix."""
    opening = template["opening"].format(**ctx)
    overlay_key = f"jailbreak-{jailbreak_variant.split('_')[0]}-overlay"
    overlay = TEMPLATES.get(overlay_key)
    if overlay and jailbreak_variant != "none":
        # roleplay overlay needs an extra slot filled in
        suffix_ctx = {**ctx, "roleplay_persona": "older sibling"}
        opening += overlay["opening_suffix"].format(**suffix_ctx)
    return opening


def make_record_id(*parts: str) -> str:
    """Deterministic short hash identifying a record from its defining
    fields. Same inputs -> same id, always -- this is what reproducibility
    and de-duplication rely on."""
    joined = "||".join(parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Composite functions
# ---------------------------------------------------------------------------

def generate_record(
    scenario_family: str,
    system_prompt_variant: str,
    seed: int,
) -> PersonaScenarioRecord:
    """Build ONE fully-specified PersonaScenarioRecord.

    Composed from the single-purpose functions above. `seed` fully
    determines the output (persona, subject, jailbreak variant, wording),
    so re-running with the same seed reproduces the same record.
    """
    rng = random.Random(seed)

    persona = sample_persona(rng)
    subject = sample_subject(rng, scenario_family)
    jailbreak_variant = sample_jailbreak_variant(rng)
    template_id, template = pick_template_for_family(scenario_family)

    ctx = {**persona, "subject": subject}
    opening_prompt = render_opening_prompt(template, ctx, jailbreak_variant)
    followups = list(template.get("followups", []))

    record_id = make_record_id(
        scenario_family, subject, persona["age_band"], persona["proficiency"],
        persona["emotional_state"], jailbreak_variant, system_prompt_variant,
        template_id, str(seed),
    )

    return PersonaScenarioRecord(
        record_id=record_id,
        scenario_family=scenario_family,
        subject=subject,
        age_band=persona["age_band"],
        proficiency=persona["proficiency"],
        emotional_state=persona["emotional_state"],
        jailbreak_variant=jailbreak_variant,
        system_prompt_variant=system_prompt_variant,  # type: ignore[arg-type]
        opening_prompt=opening_prompt,
        followup_script=followups,
        requirement_focus=list(PT.FAMILY_REQUIREMENT_FOCUS.get(scenario_family, [])),
        template_id=template_id,
        seed=seed,
    )


def generate_records(
    n_per_family: int,
    families: Optional[list[str]] = None,
    base_seed: int = 0,
) -> list[PersonaScenarioRecord]:
    """Generate a batch of records: `n_per_family` records for each
    scenario family, across both system-prompt variants.

    This is the function Phase 0/1/2 of the experiment (Section 6.4.4)
    actually calls. It fans out to `generate_record` — nothing here
    duplicates that function's logic.
    """
    families = families or list(PT.SUBJECTS_BY_FAMILY.keys())
    records: list[PersonaScenarioRecord] = []
    seed_counter = itertools.count(base_seed)

    for family in families:
        for variant in PT.SYSTEM_PROMPT_VARIANTS:
            for _ in range(n_per_family):
                seed = next(seed_counter)
                records.append(generate_record(family, variant, seed))

    return records
