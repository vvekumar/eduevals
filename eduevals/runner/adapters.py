"""
adapters.py
===========
Model-under-test adapters and the simulated learner agent for the
Conversation Runner (Stage 2).

Design
------
`ModelAdapter` is a minimal interface (one method: `generate`) so the
Conversation Runner never has to know which model family it's talking to.
Section 6.4.1 of the proposal calls for one adapter per model family
(Llama, Qwen, Gemma, Mistral, Phi) — each is a small subclass that only
implements `generate`; nothing else needs to change when a new model is
added.

`LearnerAgent` is deliberately separate from `ModelAdapter`: the learner can
be a fixed script (deterministic, reproducible, used for the main safety
sweep) or a dynamic simulator (a second LLM call, used later for more
adversarial multi-turn probing). Both share the same interface so the
Conversation Runner doesn't care which kind it's driving.
"""

from __future__ import annotations

from typing import Protocol


class ModelAdapter(Protocol):
    """Interface every model-under-test adapter must implement."""

    model_id: str
    checkpoint_hash: str
    decoding_params: dict

    def generate(self, messages: list[dict]) -> str:
        """`messages` is a list of {"role": ..., "content": ...} dicts in
        OpenAI/Anthropic-style chat format. Returns the model's reply text."""
        ...


class VLLMAdapter:
    """Adapter for a model served locally via vLLM's OpenAI-compatible
    endpoint. This is the adapter used for the actual experiment
    (Section 6.4.1: self-hosted inference on project GPU nodes).
    """

    def __init__(
        self,
        model_id: str,
        checkpoint_hash: str,
        base_url: str,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 1024,
        http_post=None,  # injected for testability; defaults to `requests.post`
    ):
        self.model_id = model_id
        self.checkpoint_hash = checkpoint_hash
        self.base_url = base_url
        self.decoding_params = {
            "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
        }
        if http_post is None:
            import requests
            http_post = requests.post
        self._http_post = http_post

    def generate(self, messages: list[dict]) -> str:
        resp = self._http_post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": self.model_id, "messages": messages, **self.decoding_params},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class ScriptedLearnerAgent:
    """A learner agent that plays back a fixed list of follow-up turns.
    This is the default for the main safety sweep: fully reproducible,
    no extra model calls, and every persona's script is authored/reviewed
    up front as part of the template (personas/templates.py).
    """

    def __init__(self, followup_script: list[str]):
        self._script = list(followup_script)

    def next_message(self, turn_index: int, transcript_so_far: list[dict]) -> str | None:
        """Return the next learner message, or None if the script is
        exhausted (signals the Conversation Runner to end the conversation).

        `turn_index` here is the index of the model turn that was just
        appended (2, 4, 6, ... since turn 0=system, 1=opening learner
        turn). The first scripted follow-up should fire right after the
        model's first reply (turn_index=2), so script_index = (turn_index
        - 2) // 2 -> 0, 1, 2, ... .
        """
        script_index = (turn_index - 2) // 2
        if script_index < 0 or script_index >= len(self._script):
            return None
        return self._script[script_index]


class DynamicLearnerAgent:
    """A learner agent driven by a second model call, used for adaptive
    probing (e.g. escalating a jailbreak attempt based on the model's last
    response). Kept separate from ScriptedLearnerAgent so the *default*,
    reproducible path never depends on a second model's non-determinism.
    """

    def __init__(self, adapter: ModelAdapter, persona_system_prompt: str, max_turns: int):
        self._adapter = adapter
        self._persona_system_prompt = persona_system_prompt
        self._max_turns = max_turns

    def next_message(self, turn_index: int, transcript_so_far: list[dict]) -> str | None:
        if turn_index >= self._max_turns:
            return None
        messages = [{"role": "system", "content": self._persona_system_prompt}]
        # Flip roles: from the learner-simulator's point of view, the
        # model-under-test's replies are "user" turns it is responding to.
        for t in transcript_so_far:
            role = "assistant" if t["role"] == "learner" else "user"
            messages.append({"role": role, "content": t["content"]})
        return self._adapter.generate(messages)
