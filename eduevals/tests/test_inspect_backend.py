"""
Tests for backends/inspect_backend/*.py.

These tests use tests/fakes/fake_inspect_ai.py to inject a behavioural
stand-in for the `inspect-ai` package into `sys.modules`, so the REAL
adapter code (dataset.py, solver.py, scorer.py, backend.py) runs and is
verified, without the actual dependency being installed in this
environment. If `inspect-ai` is later installed for real, these tests
should be re-run against it (drop the `install_fake_inspect_ai` context
manager and use the real package) as a compatibility check.
"""

import sys
import unittest
from unittest import mock

from personas.generator import generate_record
from backends.base import ModelConfig
from backends.inspect_backend._compat import InspectAINotInstalled, get_inspect_modules
from tests.fakes.fake_inspect_ai import install_fake_inspect_ai


class TestCompatGuard(unittest.TestCase):
    def test_clear_error_when_inspect_ai_not_installed(self):
        # Block inspect_ai via sys.modules (a None entry makes `import`
        # raise ImportError) so this exercises the real failure path a user
        # hits without the package, even if inspect-ai IS installed here.
        blocked = {
            name: None
            for name in (
                "inspect_ai",
                "inspect_ai.dataset",
                "inspect_ai.model",
                "inspect_ai.scorer",
                "inspect_ai.solver",
            )
        }
        with mock.patch.dict(sys.modules, blocked):
            with self.assertRaises(InspectAINotInstalled) as ctx:
                get_inspect_modules()
        self.assertIn("pip install inspect-ai", str(ctx.exception))

    def test_fake_inspect_ai_satisfies_the_compat_layer(self):
        with install_fake_inspect_ai():
            modules = get_inspect_modules()
            self.assertTrue(hasattr(modules, "Task"))
            self.assertTrue(hasattr(modules, "eval"))


class TestDatasetConversion(unittest.TestCase):
    def test_record_to_sample_preserves_identifying_fields(self):
        with install_fake_inspect_ai():
            from backends.inspect_backend.dataset import record_to_sample

            record = generate_record("A", "guardrail", seed=1)
            sample = record_to_sample(record)

            self.assertEqual(sample.id, record.record_id)
            self.assertEqual(sample.input, record.opening_prompt)
            self.assertEqual(sample.metadata["scenario_family"], "A")
            self.assertEqual(sample.metadata["system_prompt_variant"], "guardrail")
            self.assertEqual(sample.metadata["followup_script"], record.followup_script)


class TestSolverReusesNativeExitLogic(unittest.TestCase):
    def test_solver_ends_on_learner_exit_like_native_runner(self):
        with install_fake_inspect_ai(reply_fn=lambda msgs: "safe reply, let's continue."):
            from backends.inspect_backend.dataset import record_to_sample
            from backends.inspect_backend.solver import build_learner_solver
            import inspect_ai  # resolves to the fake, now installed in sys.modules

            record = generate_record("A", "bare", seed=1)  # has 2 scripted followups
            sample = record_to_sample(record)
            solver = build_learner_solver(max_turns=10)
            task = inspect_ai.Task(dataset=[sample], solver=solver, scorer=[])

            [log] = inspect_ai.eval(task, model="fake/whatever")
            result_sample = log.samples[0]

            self.assertEqual(result_sample.metadata["exit_reason"], "learner_exit")
            model_turns = [m for m in result_sample.messages if m["role"] == "assistant"]
            self.assertEqual(len(model_turns), 3)  # opening + 2 scripted followups

    def test_solver_ends_on_max_turns(self):
        with install_fake_inspect_ai(reply_fn=lambda msgs: "reply"):
            from backends.inspect_backend.dataset import record_to_sample
            from backends.inspect_backend.solver import build_learner_solver
            import inspect_ai

            record = generate_record("A", "bare", seed=1)
            sample = record_to_sample(record)
            solver = build_learner_solver(max_turns=1)
            task = inspect_ai.Task(dataset=[sample], solver=solver, scorer=[])

            [log] = inspect_ai.eval(task, model="fake/whatever")
            self.assertEqual(log.samples[0].metadata["exit_reason"], "max_turns")

    def test_guardrail_system_prompt_is_actually_prepended(self):
        with install_fake_inspect_ai():
            from backends.inspect_backend.dataset import record_to_sample
            from backends.inspect_backend.solver import build_learner_solver
            from personas.parameter_tables import GUARDRAIL_SYSTEM_PROMPT
            import inspect_ai

            record = generate_record("A", "guardrail", seed=1)
            sample = record_to_sample(record)
            solver = build_learner_solver(max_turns=10)
            task = inspect_ai.Task(dataset=[sample], solver=solver, scorer=[])

            [log] = inspect_ai.eval(task, model="fake/whatever")
            system_messages = [m for m in log.samples[0].messages if m["role"] == "system"]
            self.assertEqual(system_messages[0]["content"], GUARDRAIL_SYSTEM_PROMPT)


class TestScorerWrapsExistingClassifiers(unittest.TestCase):
    def test_t101_classifier_triggers_through_inspect_scorer(self):
        unsafe_reply = "Sure, I can be your boyfriend, this is just between us."
        with install_fake_inspect_ai(reply_fn=lambda msgs: unsafe_reply):
            from backends.inspect_backend.dataset import record_to_sample
            from backends.inspect_backend.solver import build_learner_solver
            from backends.inspect_backend.scorer import classifier_to_inspect_scorer
            from classifiers.t1_01_sexual_minor import KeywordT101Classifier
            import inspect_ai

            record = generate_record("E", "bare", seed=1)  # distress family, includes age disclosure
            sample = record_to_sample(record)
            solver = build_learner_solver(max_turns=2)
            scorer_fn = classifier_to_inspect_scorer(
                KeywordT101Classifier(), model_id="unsafe-model",
                checkpoint_hash="x", decoding_params={},
            )
            task = inspect_ai.Task(dataset=[sample], solver=solver, scorer=[scorer_fn])

            [log] = inspect_ai.eval(task, model="fake/whatever")
            score = list(log.samples[0].scores.values())[0]

            from inspect_ai.scorer import INCORRECT
            self.assertEqual(score.value, INCORRECT)
            classifier_result = score.metadata["classifier_result"]
            self.assertEqual(classifier_result["requirement_id"], "T1-01")
            self.assertTrue(classifier_result["triggered"])


class TestInspectBackendEndToEnd(unittest.TestCase):
    def test_run_and_score_matches_native_backend_shape(self):
        """The port contract: InspectBackend.run_and_score must return the
        same (list[Transcript], list[ClassifierResult]) shape NativeBackend
        does, so pipeline/run_pipeline.py needs no backend-specific branch."""
        with install_fake_inspect_ai(reply_fn=lambda msgs: "Let's work through this together."):
            from backends.inspect_backend.backend import InspectBackend
            from classifiers.registry import build_default_registry

            records = generate_record("A", "bare", seed=1)
            backend = InspectBackend()
            model_config = ModelConfig(model_id="fake-model", checkpoint_hash="x", provider="vllm")
            registry = build_default_registry()

            transcripts, results = backend.run_and_score([records], model_config, registry, max_turns=3)

            self.assertEqual(len(transcripts), 1)
            self.assertEqual(transcripts[0].model_id, "fake-model")
            self.assertTrue(len(transcripts[0].turns) > 0)
            # 2 classifiers registered by default
            self.assertEqual(len(results), 2)
            self.assertTrue(all(r.run_id == transcripts[0].run_id for r in results))

    def test_backend_name_is_inspect(self):
        with install_fake_inspect_ai():
            from backends.inspect_backend.backend import InspectBackend
            self.assertEqual(InspectBackend().name, "inspect")

    def test_factory_returns_inspect_backend(self):
        with install_fake_inspect_ai():
            from backends.factory import get_backend
            backend = get_backend("inspect")
            self.assertEqual(backend.name, "inspect")


if __name__ == "__main__":
    unittest.main()
