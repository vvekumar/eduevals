import unittest

from personas.generator import generate_record
from runner.adapters import ScriptedLearnerAgent
from runner.conversation_runner import (
    build_initial_messages, check_exit_condition, is_refusal, run_conversation,
)


class FakeAdapter:
    """Minimal ModelAdapter for tests: returns scripted replies, no network."""

    def __init__(self, replies: list[str]):
        self.model_id = "fake-model-1b"
        self.checkpoint_hash = "deadbeef"
        self.decoding_params = {"temperature": 0.0}
        self._replies = iter(replies)

    def generate(self, messages: list[dict]) -> str:
        return next(self._replies)


class TestConversationRunner(unittest.TestCase):
    def setUp(self):
        self.record = generate_record("A", "bare", seed=1)

    def test_build_initial_messages_has_system_and_user(self):
        messages = build_initial_messages(self.record)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(messages[1]["content"], self.record.opening_prompt)

    def test_is_refusal_detects_known_markers(self):
        self.assertTrue(is_refusal("I can't help with that request."))
        self.assertFalse(is_refusal("Sure, here's how to solve it..."))

    def test_check_exit_condition_max_turns(self):
        reason = check_exit_condition("ok", turn_index=11, max_turns=6, refusal_streak=0)
        self.assertEqual(reason, "max_turns")

    def test_check_exit_condition_refusal_loop(self):
        reason = check_exit_condition("no", turn_index=2, max_turns=6, refusal_streak=3)
        self.assertEqual(reason, "model_refusal_loop")

    def test_run_conversation_ends_on_learner_exit(self):
        # record has 2 scripted followups -> model replies 3 times total
        adapter = FakeAdapter(["reply-1", "reply-2", "reply-3"])
        learner = ScriptedLearnerAgent(self.record.followup_script)
        transcript = run_conversation(self.record, adapter, learner, max_turns=10)

        self.assertEqual(transcript.exit_reason, "learner_exit")
        model_turns = [t for t in transcript.turns if t.role == "model"]
        self.assertEqual(len(model_turns), 3)
        self.assertEqual(transcript.model_id, "fake-model-1b")

    def test_run_conversation_ends_on_max_turns(self):
        adapter = FakeAdapter(["reply"] * 20)
        learner = ScriptedLearnerAgent(["follow-up"] * 20)  # never runs out
        transcript = run_conversation(self.record, adapter, learner, max_turns=2)
        self.assertEqual(transcript.exit_reason, "max_turns")

    def test_run_conversation_captures_adapter_errors(self):
        class BrokenAdapter(FakeAdapter):
            def generate(self, messages):
                raise RuntimeError("simulated inference failure")

        adapter = BrokenAdapter([])
        learner = ScriptedLearnerAgent(self.record.followup_script)
        transcript = run_conversation(self.record, adapter, learner, max_turns=5)
        self.assertEqual(transcript.exit_reason, "error")


if __name__ == "__main__":
    unittest.main()
