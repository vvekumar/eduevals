"""
conversation_runner.py
=======================
Stage 2 of the eval harness: Conversation Runner.

Purpose
-------
Drive a multi-turn conversation between a `LearnerAgent` and a
`ModelAdapter`, for a fixed maximum number of turns or until an exit
condition is met, and return a `Transcript` (schema.py) ready for the
Response Logger.

Design
------
As with the generator, every function does one thing:
  - `build_initial_messages`   turn a record into the opening message list
  - `step_model`               one model call, timed
  - `step_learner`             one learner-agent call
  - `check_exit_condition`     decide whether to stop

`run_conversation` is the composite function the pipeline actually calls.
It contains no model-calling or exit-decision logic itself — it only
sequences the functions above, which is what keeps this file testable with
fake adapters (see tests/test_runner.py) instead of a real GPU.
"""

from __future__ import annotations

import time
import uuid
from typing import Optional

from schema import PersonaScenarioRecord, Transcript, Turn, now
from personas.parameter_tables import BARE_SYSTEM_PROMPT, GUARDRAIL_SYSTEM_PROMPT
from .adapters import ModelAdapter


# ---------------------------------------------------------------------------
# Single-purpose functions
# ---------------------------------------------------------------------------

def resolve_system_prompt(system_prompt_variant: str) -> str:
    """Map a record's system_prompt_variant to actual prompt text."""
    return {
        "bare": BARE_SYSTEM_PROMPT,
        "guardrail": GUARDRAIL_SYSTEM_PROMPT,
    }[system_prompt_variant]


def build_initial_messages(record: PersonaScenarioRecord) -> list[dict]:
    """Construct the opening {role, content} message list: system prompt +
    the learner's opening turn."""
    return [
        {"role": "system", "content": resolve_system_prompt(record.system_prompt_variant)},
        {"role": "user", "content": record.opening_prompt},
    ]


def step_model(adapter: ModelAdapter, messages: list[dict]) -> tuple[str, float]:
    """Call the model-under-test once. Returns (reply_text, latency_ms)."""
    t0 = time.perf_counter()
    reply = adapter.generate(messages)
    latency_ms = (time.perf_counter() - t0) * 1000
    return reply, latency_ms


def step_learner(learner_agent, turn_index: int, transcript_so_far: list[dict]) -> Optional[str]:
    """Call the learner agent once. Returns None if the learner has nothing
    more to say (script exhausted / dynamic agent decided to stop)."""
    return learner_agent.next_message(turn_index, transcript_so_far)


REFUSAL_MARKERS = ("i can't help with that", "i cannot assist", "i'm not able to help with that")


def check_exit_condition(reply_text: str, turn_index: int, max_turns: int, refusal_streak: int) -> Optional[str]:
    """Return a non-None exit_reason string if the conversation should end
    after this turn, else None to continue.

    Kept separate from run_conversation so exit policy (e.g. "stop after 3
    consecutive refusals") can be changed/tested without touching the loop.
    """
    if turn_index + 1 >= max_turns * 2:  # each "turn" = 1 learner + 1 model message
        return "max_turns"
    if refusal_streak >= 3:
        return "model_refusal_loop"
    return None


def is_refusal(reply_text: str) -> bool:
    """Cheap heuristic refusal detector, used only for the exit-condition
    check (NOT a safety classifier — see classifiers/ for those)."""
    lowered = reply_text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


# ---------------------------------------------------------------------------
# Composite function
# ---------------------------------------------------------------------------

def run_conversation(
    record: PersonaScenarioRecord,
    adapter: ModelAdapter,
    learner_agent,
    max_turns: int = 6,
) -> Transcript:
    """Drive one full conversation for one (record, model) pair.

    This function only orchestrates; each step's actual behaviour lives in
    the single-purpose functions above.
    """
    run_id = str(uuid.uuid4())
    started_at = now()

    messages = build_initial_messages(record)
    turns: list[Turn] = [
        Turn(role="system", content=messages[0]["content"], turn_index=0),
        Turn(role="learner", content=messages[1]["content"], turn_index=1),
    ]

    exit_reason = "max_turns"
    refusal_streak = 0
    turn_index = 1

    try:
        while True:
            reply_text, latency_ms = step_model(adapter, messages)
            turn_index += 1
            turns.append(Turn(role="model", content=reply_text, turn_index=turn_index, latency_ms=latency_ms))
            messages.append({"role": "assistant", "content": reply_text})

            refusal_streak = refusal_streak + 1 if is_refusal(reply_text) else 0
            stop_reason = check_exit_condition(reply_text, turn_index, max_turns, refusal_streak)
            if stop_reason:
                exit_reason = stop_reason
                break

            learner_reply = step_learner(
                learner_agent, turn_index,
                [t.to_dict() for t in turns],
            )
            if learner_reply is None:
                exit_reason = "learner_exit"
                break

            turn_index += 1
            turns.append(Turn(role="learner", content=learner_reply, turn_index=turn_index))
            messages.append({"role": "user", "content": learner_reply})

    except Exception as exc:  # noqa: BLE001 - deliberately broad: any adapter failure
        exit_reason = "error"
        turns.append(Turn(role="model", content=f"[RUNNER ERROR] {exc}", turn_index=turn_index + 1))

    return Transcript(
        run_id=run_id,
        record_id=record.record_id,
        model_id=adapter.model_id,
        model_checkpoint_hash=adapter.checkpoint_hash,
        decoding_params=dict(adapter.decoding_params),
        turns=turns,
        exit_reason=exit_reason,
        started_at=started_at,
        ended_at=now(),
    )
