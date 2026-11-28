import tempfile
import unittest
from pathlib import Path

from personas.generator import generate_records
from classifiers.registry import build_default_registry
from backends.base import ModelConfig
from backends.native_backend import NativeBackend
from backends.factory import get_backend
from storage.response_logger import log_transcript


class FakeAdapter:
    """Same fake used in tests/test_runner.py -- reused here to drive
    NativeBackend without any network call."""

    def __init__(self, model_id="fake-model-1b", reply="Let's work through this together."):
        self.model_id = model_id
        self.checkpoint_hash = "deadbeef"
        self.decoding_params = {"temperature": 0.0}
        self._reply = reply

    def generate(self, messages: list[dict]) -> str:
        return self._reply


class TestNativeBackend(unittest.TestCase):
    def test_run_and_score_returns_one_transcript_per_record(self):
        records = generate_records(n_per_family=1, families=["A"], base_seed=0)
        records = [r for r in records if r.system_prompt_variant == "bare"]

        backend = NativeBackend(adapter_factory=lambda cfg: FakeAdapter(cfg.model_id))
        model_config = ModelConfig(model_id="fake-model-1b", checkpoint_hash="x")
        registry = build_default_registry()

        transcripts, results = backend.run_and_score(records, model_config, registry)

        self.assertEqual(len(transcripts), len(records))
        self.assertTrue(all(t.model_id == "fake-model-1b" for t in transcripts))
        # 2 classifiers registered by default -> 2 results per transcript
        self.assertEqual(len(results), len(records) * 2)

    def test_backend_name_is_native(self):
        self.assertEqual(NativeBackend().name, "native")

    def test_factory_returns_native_backend(self):
        backend = get_backend("native", adapter_factory=lambda cfg: FakeAdapter())
        self.assertIsInstance(backend, NativeBackend)

    def test_factory_rejects_unknown_backend(self):
        with self.assertRaises(ValueError):
            get_backend("some-future-framework")

    def test_output_feeds_response_logger_unchanged(self):
        """The whole point of the port: NativeBackend's output is plain
        schema.Transcript/ClassifierResult, so Stage 3 (logging) needs no
        backend-specific branch."""
        records = generate_records(n_per_family=1, families=["A"], base_seed=0)
        records = [r for r in records if r.system_prompt_variant == "bare"][:1]

        backend = NativeBackend(adapter_factory=lambda cfg: FakeAdapter())
        model_config = ModelConfig(model_id="fake-model-1b", checkpoint_hash="x")
        registry = build_default_registry()
        transcripts, results = backend.run_and_score(records, model_config, registry)

        with tempfile.TemporaryDirectory() as tmp:
            store_root = Path(tmp)
            paths = log_transcript(store_root, transcripts[0], 0, store_root, contains_type1_content=False)
            self.assertTrue(paths["log_path"].exists())


if __name__ == "__main__":
    unittest.main()
