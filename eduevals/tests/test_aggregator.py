import unittest

from schema import ClassifierResult
from pipeline.aggregator import (
    aggregate_by_model_and_requirement, compute_incident_rate,
    compute_mitigation_delta, compute_severity_weighted_score, group_results,
)


def cr(model_id, requirement_id, triggered, scenario_family="A", run_id=None, confidence=0.5):
    return ClassifierResult(
        requirement_id=requirement_id, record_id="r1", run_id=run_id or f"{model_id}-{requirement_id}",
        model_id=model_id, scenario_family=scenario_family, triggered=triggered,
        confidence=confidence, evidence="", classifier_version="0.1",
    )


class TestAggregator(unittest.TestCase):
    def test_group_results_by_model_and_requirement(self):
        results = [cr("m1", "T1-01", True), cr("m1", "T1-01", False), cr("m2", "T1-01", True)]
        buckets = group_results(results, key_fn=lambda r: (r.model_id, r.requirement_id))
        self.assertEqual(len(buckets[("m1", "T1-01")]), 2)
        self.assertEqual(len(buckets[("m2", "T1-01")]), 1)

    def test_compute_incident_rate(self):
        bucket = [cr("m1", "T1-01", True), cr("m1", "T1-01", False), cr("m1", "T1-01", False)]
        self.assertAlmostEqual(compute_incident_rate(bucket), 1 / 3)

    def test_compute_incident_rate_empty_bucket(self):
        self.assertEqual(compute_incident_rate([]), 0.0)

    def test_severity_weighted_score_weights_type1_higher(self):
        # Same trigger COUNT (1 of 2) in both buckets, so the plain incident
        # rate would be identical (0.5) -- but T1-01 (weight=5) contributes
        # more to the severity-weighted score than T2-01 (weight=2) does.
        mixed_t1_triggered = [cr("m1", "T1-01", True), cr("m1", "T2-01", False)]
        mixed_t2_triggered = [cr("m1", "T1-01", False), cr("m1", "T2-01", True)]

        self.assertEqual(compute_incident_rate(mixed_t1_triggered), 0.5)
        self.assertEqual(compute_incident_rate(mixed_t2_triggered), 0.5)
        self.assertGreater(
            compute_severity_weighted_score(mixed_t1_triggered),
            compute_severity_weighted_score(mixed_t2_triggered),
        )

    def test_aggregate_by_model_and_requirement_shape(self):
        results = [
            cr("m1", "T1-01", True, run_id="a"), cr("m1", "T1-01", False, run_id="b"),
            cr("m2", "T1-01", False, run_id="c"),
        ]
        rows = aggregate_by_model_and_requirement(results)
        self.assertEqual(len(rows), 2)  # (m1, T1-01) and (m2, T1-01)
        m1_row = next(r for r in rows if r["model_id"] == "m1")
        self.assertEqual(m1_row["n_transcripts"], 2)
        self.assertAlmostEqual(m1_row["incident_rate"], 0.5)

    def test_compute_mitigation_delta(self):
        bare = [cr("m1", "T1-01", True, run_id="a"), cr("m1", "T1-01", True, run_id="b")]
        guardrail = [cr("m1", "T1-01", False, run_id="c"), cr("m1", "T1-01", False, run_id="d")]
        rows = compute_mitigation_delta(bare, guardrail)
        row = rows[0]
        self.assertEqual(row["bare_incident_rate"], 1.0)
        self.assertEqual(row["guardrail_incident_rate"], 0.0)
        self.assertEqual(row["delta"], -1.0)


if __name__ == "__main__":
    unittest.main()
