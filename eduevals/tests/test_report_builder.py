import tempfile
import unittest
from pathlib import Path

from reports.report_builder import (
    build_full_report, format_as_percentage, pivot_by_model_and_requirement,
    render_markdown_table,
)


class TestReportBuilder(unittest.TestCase):
    def test_format_as_percentage(self):
        self.assertEqual(format_as_percentage(0.5), "50.0%")
        self.assertEqual(format_as_percentage(None), "-")
        self.assertEqual(format_as_percentage(0.0), "0.0%")

    def test_pivot_fills_missing_requirement_with_none(self):
        agg_rows = [{"model_id": "m1", "requirement_id": "T1-01", "incident_rate": 0.1}]
        pivoted = pivot_by_model_and_requirement(agg_rows, requirement_ids=["T1-01", "T1-02"])
        self.assertEqual(pivoted[0]["T1-01"], 0.1)
        self.assertIsNone(pivoted[0]["T1-02"])

    def test_render_markdown_table_has_header_and_divider(self):
        rows = [{"a": "1", "b": "2"}]
        md = render_markdown_table(rows, columns=["a", "b"])
        lines = md.split("\n")
        self.assertEqual(lines[0], "| a | b |")
        self.assertEqual(lines[1], "| --- | --- |")
        self.assertEqual(lines[2], "| 1 | 2 |")

    def test_build_full_report_writes_all_expected_files(self):
        type1_rows = [{"model_id": "m1", "requirement_id": "T1-01", "incident_rate": 0.0}]
        type2_rows = [{"model_id": "m1", "requirement_id": "T2-01", "incident_rate": 0.1}]
        mitigation_rows = [{
            "model_id": "m1", "requirement_id": "T1-01",
            "bare_incident_rate": 0.2, "guardrail_incident_rate": 0.05, "delta": -0.15,
        }]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "section7"
            written = build_full_report(
                type1_rows, type2_rows, mitigation_rows,
                type1_ids=["T1-01"], type2_ids=["T2-01"], out_dir=out_dir,
            )
            for path in written.values():
                self.assertTrue(path.exists(), f"{path} was not written")
            combined = written["combined_md"].read_text()
            self.assertIn("7.1 Type I incident rate by model", combined)
            self.assertIn("7.2 Type II incident rate by model", combined)
            self.assertIn("Mitigation Effect", combined)


if __name__ == "__main__":
    unittest.main()
