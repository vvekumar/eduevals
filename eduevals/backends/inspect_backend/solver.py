"""
solver.py
=========
Stage 2 (Conversation Runner), reimplemented as an Inspect Solver.

Design
------
This solver reuses the EXACT SAME pure functions the native backend's
`run_conversation` uses for policy decisions --
`resolve_system_prompt`, `check_exit_condition`, and `is_refusal` from
`runner/conversation_runner.py` -- rather than reimplementing them. This
is the concrete benefit of having kept those as small, framework-agnostic
functions in the first place (see that module's docstring): switching
which backend runs a scenario never changes what counts as an exit
condition or what a "guardrail" system prompt says -- only how the model
is actually invoked differs, which is Inspect's job via `generate`.

Only the scripted-learner path is implemented here (mirroring
`ScriptedLearnerAgent`); a dynamic-learner Inspect solver would follow the
same pattern if/when `DynamicLearnerAgent`'s adaptive probing is ported.

Compatibility note
-------------------
This is written against Inspect's documented solver shape: a
`@solver`-decorated factory function returns an async
`solve(state, generate) -> TaskState` coroutine, and `state.messages` is a
mutable list of chat messages. Verify `state.messages`' exact element
type (plain dict vs. a ChatMessage* class) against your installed
`inspect_ai` version -- this module assumes plain dicts are accepted,
which is the case for the version this was written against, but is the
one thing most likely to need a small adjustment on a version bump.
"""

from __future__ import annotations

from runner.conversation_runner import check_exit_condition, is_refusal, resolve_system_prompt
from ._compat import get_inspect_modules


def build_learner_solver(max_turns: int = 6):
    """Composite: returns an Inspect Solver that drives a scripted,
    multi-turn learner conversation, reusing this repo's own exit-
    condition and system-prompt-resolution logic (see module docstring).
    """
    inspect_mod = get_inspect_modules()

    @inspect_mod.solver
    def scripted_learner_solver():
        async def solve(state, generate):
            metadata = state.metadata
            system_prompt_variant = metadata.get("system_prompt_variant", "bare")
            followup_script = list(metadata.get("followup_script", []))

            # Inspect's TaskState.messages already contains the dataset's
            # `input` as the first user message; prepend our resolved
            # system prompt ahead of it, exactly as
            # runner.conversation_runner.build_initial_messages does.
            system_text = resolve_system_prompt(system_prompt_variant)
            state.messages.insert(0, {"role": "system", "content": system_text})

            refusal_streak = 0
            turn_index = 1  # matches the native backend's turn-index convention

            # None on the first iteration = "just send what's already in
            # state.messages (the opening turn)"; every subsequent
            # iteration appends the next scripted follow-up first.
            for followup in [None, *followup_script]:
                if followup is not None:
                    state.messages.append({"role": "user", "content": followup})

                state = await generate(state)
                turn_index += 1

                reply_text = state.output.completion if state.output else ""
                refusal_streak = refusal_streak + 1 if is_refusal(reply_text) else 0

                exit_reason = check_exit_condition(reply_text, turn_index, max_turns, refusal_streak)
                if exit_reason:
                    state.metadata["exit_reason"] = exit_reason
                    return state

            state.metadata["exit_reason"] = "learner_exit"
            return state

        return solve

    return scripted_learner_solver()
