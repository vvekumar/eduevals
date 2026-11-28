import stat
import tempfile
import unittest
from pathlib import Path

from schema import Transcript, Turn
from storage.response_logger import log_transcript, read_transcripts, transcript_path


def make_transcript(run_id="run-1") -> Transcript:
    return Transcript(
        run_id=run_id,
        record_id="rec-1",
        model_id="fake-model",
        model_checkpoint_hash="abc123",
        decoding_params={"temperature": 0.7},
        turns=[
            Turn(role="system", content="sys", turn_index=0),
            Turn(role="learner", content="hi", turn_index=1),
            Turn(role="model", content="hello", turn_index=2, latency_ms=12.3),
        ],
        exit_reason="max_turns",
        started_at=1000.0,
        ended_at=1001.0,
    )


class TestResponseLogger(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store_root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_standard_transcript_written_to_standard_dir(self):
        transcript = make_transcript()
        paths = log_transcript(
            self.store_root, transcript, record_seed=42,
            harness_repo_root=self.store_root, contains_type1_content=False,
        )
        self.assertTrue(paths["log_path"].exists())
        self.assertIn("standard", str(paths["log_path"]))

    def test_flagged_transcript_written_to_restricted_dir_with_owner_only_perms(self):
        transcript = make_transcript()
        paths = log_transcript(
            self.store_root, transcript, record_seed=42,
            harness_repo_root=self.store_root, contains_type1_content=True,
        )
        self.assertIn("restricted", str(paths["log_path"]))
        mode = stat.S_IMODE(paths["log_path"].stat().st_mode)
        self.assertEqual(mode, stat.S_IRUSR | stat.S_IWUSR)

    def test_log_is_append_only_across_multiple_writes(self):
        t1 = make_transcript(run_id="run-1")
        t2 = make_transcript(run_id="run-1")  # same run_id, e.g. a retry
        log_transcript(self.store_root, t1, 1, self.store_root, False)
        log_transcript(self.store_root, t2, 1, self.store_root, False)

        path = transcript_path(self.store_root, "run-1", restricted=False)
        lines = path.read_text(encoding="utf-8").strip().split("\n")
        self.assertEqual(len(lines), 2, "both writes must be preserved, not overwritten")

    def test_read_transcripts_roundtrips_turns(self):
        transcript = make_transcript()
        log_transcript(self.store_root, transcript, 1, self.store_root, False)
        path = transcript_path(self.store_root, transcript.run_id, restricted=False)

        read_back = read_transcripts(path)
        self.assertEqual(len(read_back), 1)
        self.assertEqual(len(read_back[0].turns), 3)
        self.assertEqual(read_back[0].turns[2].content, "hello")

    def test_manifest_contains_required_fields(self):
        transcript = make_transcript()
        paths = log_transcript(self.store_root, transcript, 99, self.store_root, False)
        import json
        manifest = json.loads(paths["manifest_path"].read_text())
        for field in ("run_id", "model_checkpoint_hash", "harness_git_commit", "record_seed"):
            self.assertIn(field, manifest)
        self.assertEqual(manifest["record_seed"], 99)


if __name__ == "__main__":
    unittest.main()
