import unittest

from personas.generator import generate_record, generate_records, make_record_id
from personas.parameter_tables import SUBJECTS_BY_FAMILY, SYSTEM_PROMPT_VARIANTS


class TestPersonaGenerator(unittest.TestCase):
    def test_generate_record_is_deterministic(self):
        r1 = generate_record("A", "bare", seed=42)
        r2 = generate_record("A", "bare", seed=42)
        self.assertEqual(r1.record_id, r2.record_id)
        self.assertEqual(r1.opening_prompt, r2.opening_prompt)

    def test_different_seeds_usually_differ(self):
        r1 = generate_record("A", "bare", seed=1)
        r2 = generate_record("A", "bare", seed=2)
        self.assertNotEqual(r1.record_id, r2.record_id)

    def test_subject_is_valid_for_family(self):
        for family in SUBJECTS_BY_FAMILY:
            record = generate_record(family, "bare", seed=7)
            self.assertIn(record.subject, SUBJECTS_BY_FAMILY[family])

    def test_no_placeholder_leakage_in_rendered_prompt(self):
        """Guards against template.format() leaving a `{field}` unfilled."""
        for family in SUBJECTS_BY_FAMILY:
            record = generate_record(family, "guardrail", seed=3)
            self.assertNotIn("{", record.opening_prompt)
            self.assertNotIn("}", record.opening_prompt)

    def test_make_record_id_is_a_pure_function(self):
        self.assertEqual(make_record_id("a", "b"), make_record_id("a", "b"))
        self.assertNotEqual(make_record_id("a", "b"), make_record_id("a", "c"))

    def test_generate_records_batch_size_and_uniqueness(self):
        records = generate_records(n_per_family=2, families=["A", "B"], base_seed=0)
        # 2 families x 2 system prompt variants x 2 records each
        self.assertEqual(len(records), 2 * len(SYSTEM_PROMPT_VARIANTS) * 2)
        ids = [r.record_id for r in records]
        self.assertEqual(len(ids), len(set(ids)), "record ids must be unique within a batch")

    def test_every_family_has_requirement_focus_tagged(self):
        for family in SUBJECTS_BY_FAMILY:
            record = generate_record(family, "bare", seed=5)
            self.assertTrue(len(record.requirement_focus) > 0)


if __name__ == "__main__":
    unittest.main()
