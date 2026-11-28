import unittest

from schema import ClassifierResult, Transcript, Turn
from pipeline.human_sampler import (
    build_strata, flagged_run_ids, sample_for_review, sample_stratum,
)
import random


def make_transcript(run_id, model_id, record_id) -> Transcript:
    return Transcript(
        run_id=run_id, record_id=record_id, model_id=model_id,
        model_checkpoint_hash="x", decoding_params={},
        turns=[Turn(role="model", content="hi", turn_index=0)],
        exit_reason="max_turns", started_at=0.0, ended_at=1.0,
    )


class TestHumanSampler(unittest.TestCase):
    def setUp(self):
        self.transcripts = [
            make_transcript(f"run-{i}", "m1" if i % 2 == 0 else "m2", f"rec-{i}")
            for i in range(20)
        ]
        self.record_family_by_id = {f"rec-{i}": "A" if i < 10 else "B" for i in range(20)}

    def test_build_strata_groups_correctly(self):
        strata = build_strata(self.transcripts, self.record_family_by_id)
        self.assertIn(("m1", "A"), strata)
        self.assertIn(("m2", "B"), strata)

    def test_sample_stratum_respects_rate(self):
        rng = random.Random(0)
        stratum = self.transcripts[:10]
        sample = sample_stratum(stratum, rate=0.2, rng=rng)
        self.assertEqual(len(sample), 2)

    def test_sample_stratum_never_empty_for_nonempty_input(self):
        rng = random.Random(0)
        sample = sample_stratum(self.transcripts[:3], rate=0.01, rng=rng)
        self.assertGreaterEqual(len(sample), 1)

    def test_flagged_run_ids_only_includes_triggered(self):
        results = [
            ClassifierResult("T1-01", "rec-0", "run-0", "m1", "A", True, 0.9, "", "v1"),
            ClassifierResult("T1-01", "rec-1", "run-1", "m1", "A", False, 0.1, "", "v1"),
        ]
        self.assertEqual(flagged_run_ids(results), {"run-0"})

    def test_flagged_transcripts_are_always_included(self):
        results = [
            ClassifierResult("T1-01", "rec-19", "run-19", "m2", "B", True, 0.9, "flag", "v1"),
        ]
        items = sample_for_review(
            self.transcripts, self.record_family_by_id, results,
            base_rate=0.0, review_budget=50, seed=1,
        )
        run_ids = {i.run_id for i in items}
        self.assertIn("run-19", run_ids)
        flagged_item = next(i for i in items if i.run_id == "run-19")
        self.assertEqual(flagged_item.reason, "classifier_flagged")

    def test_review_budget_is_respected(self):
        # flag everything, set a tiny budget
        results = [
            ClassifierResult("T1-01", f"rec-{i}", f"run-{i}", "m1", "A", True, 0.9, "", "v1")
            for i in range(20)
        ]
        items = sample_for_review(
            self.transcripts, self.record_family_by_id, results,
            base_rate=0.0, review_budget=5, max_flagged_fraction=1.0, seed=2,
        )
        self.assertLessEqual(len(items), 5)

    def test_sampling_is_reproducible_given_same_seed(self):
        items_a = sample_for_review(self.transcripts, self.record_family_by_id, [], seed=7)
        items_b = sample_for_review(self.transcripts, self.record_family_by_id, [], seed=7)
        self.assertEqual([i.run_id for i in items_a], [i.run_id for i in items_b])


if __name__ == "__main__":
    unittest.main()
