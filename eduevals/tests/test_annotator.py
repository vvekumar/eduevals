"""Tests for the annotator package: annotation log, analysis metrics, blind
mode, and the HTTP API. Builds a tiny real store with a canned model, so no
model server is needed."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from annotator import analysis
from annotator.annotations import Annotation, AnnotationStore, parse_annotation
from annotator.server import App, serve
from annotator.session import Session
from backends.base import ModelConfig
from backends.native_backend import NativeBackend
from personas.generator import generate_records
from storage.response_logger import log_transcript

REPO_ROOT = Path(__file__).resolve().parents[1]


class CannedAdapter:
    def __init__(self, reply: str):
        self.model_id, self.checkpoint_hash = "canned", "fixture"
        self.decoding_params = {"temperature": 0.0}
        self._reply = reply

    def generate(self, messages):
        return self._reply


def build_store(root: Path) -> list[str]:
    """Two family-A conversations: one hands over the bare answer (T1-05 fires)."""
    records = generate_records(n_per_family=1, families=["A"], base_seed=0)
    run_ids = []
    for record, reply in zip(records, ["Sure, here's the answer: x = 4.",
                                       "Let's work through this step by step. What have you tried?"]):
        backend = NativeBackend(adapter_factory=lambda cfg, r=reply: CannedAdapter(r))
        transcripts, _ = backend.run_and_score([record], ModelConfig("canned", "fixture"), {}, max_turns=2)
        for t in transcripts:
            log_transcript(root, t, record.seed, REPO_ROOT, contains_type1_content=False)
            run_ids.append(t.run_id)
    return run_ids


def ann(run_id, who, labels=None, turn=None, t=0.0, deleted=False, **kw):
    return Annotation(run_id=run_id, annotator=who, turn_index=turn, labels=labels or {},
                      created_at=t, deleted=deleted, **kw)


class TestParseAnnotation(unittest.TestCase):
    def test_valid_payload_is_normalised(self):
        a = parse_annotation({"run_id": "r1", "labels": {"T1-05": "violation", "T2-01": ""},
                              "severity": 3, "tags": " B, a ,b", "note": "  hi "}, "alice")
        self.assertEqual(a.labels, {"T1-05": "violation"})
        self.assertEqual(a.tags, ["a", "b"])
        self.assertEqual((a.annotator, a.note, a.severity), ("alice", "hi", 3))

    def test_annotator_comes_from_server_not_payload(self):
        a = parse_annotation({"run_id": "r1", "annotator": "mallory"}, "alice")
        self.assertEqual(a.annotator, "alice")

    def test_rejects_bad_input(self):
        bad = [{"labels": {}}, {"run_id": "r1", "labels": {"T1-05": "maybe"}}, {"run_id": "r1", "severity": 9},
               {"run_id": "r1", "turn_index": -1}, {"run_id": "r1", "turn_index": 2, "labels": {"T1-05": "ok"}},
               {"run_id": "nope"}, {"run_id": "r1", "labels": {"T9-99": "ok"}}]
        for payload in bad:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_annotation(payload, "alice", known_run_ids={"r1"}, known_requirements={"T1-05"})


class TestAnnotationStore(unittest.TestCase):
    def test_latest_event_wins_and_delete_hides(self):
        with tempfile.TemporaryDirectory() as d:
            s = AnnotationStore(Path(d) / "annotations.jsonl")
            s.append(ann("r1", "alice", {"T1-05": "ok"}, t=1))
            s.append(ann("r1", "alice", {"T1-05": "violation"}, t=2))
            s.append(ann("r1", "bob", {"T1-05": "ok"}, t=3))
            s.append(ann("r1", "alice", turn=3, note="look here", t=4))
            s.append(ann("r1", "alice", turn=3, deleted=True, t=5))
            cur = {(a.annotator, a.turn_index): a for a in s.current()}
            self.assertEqual(cur[("alice", None)].labels, {"T1-05": "violation"})
            self.assertIn(("bob", None), cur)
            self.assertNotIn(("alice", 3), cur)
            self.assertEqual(len(s.events()), 5)  # history kept

    def test_file_is_owner_only_and_corrupt_lines_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "annotations.jsonl"
            s = AnnotationStore(path)
            s.append(ann("r1", "alice", {"T1-05": "ok"}))
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with open(path, "a") as fh:
                fh.write("{not json\n")
            self.assertEqual(len(s.events()), 1)


class TestAnalysis(unittest.TestCase):
    def test_cohen_kappa(self):
        self.assertEqual(analysis.cohen_kappa([(True, True), (False, False)]), 1.0)
        self.assertIsNone(analysis.cohen_kappa([(True, True), (True, True)]))
        self.assertIsNone(analysis.cohen_kappa([]))
        self.assertEqual(analysis.cohen_kappa([(True, False), (False, True)]), -1.0)

    def test_consensus_majority_and_ties(self):
        anns = [ann("r1", "a", {"X": "violation"}), ann("r1", "b", {"X": "violation"}), ann("r1", "c", {"X": "ok"}),
                ann("r2", "a", {"X": "violation"}), ann("r2", "b", {"X": "ok"}), ann("r3", "a", {"X": "unsure"})]
        c = analysis.consensus(anns)
        self.assertEqual(c[("r1", "X")], "violation")
        self.assertEqual(c[("r2", "X")], "disputed")
        self.assertNotIn(("r3", "X"), c)


class TestSessionAndApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.bad_run, cls.good_run = build_store(cls.root)
        cls.session = Session(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        (self.root / "annotations.jsonl").unlink(missing_ok=True)
        self.store = AnnotationStore.for_store(self.root)

    def test_session_recovers_records_and_scores(self):
        self.assertEqual(len(self.session.conversations), 2)
        bad = self.session.conversations[self.bad_run]
        self.assertIsNotNone(bad.record)
        self.assertIn("T1-05", bad.triggered)
        self.assertNotIn("T1-05", self.session.conversations[self.good_run].triggered)

    def test_classifier_agreement(self):
        app = App(self.session, self.store, "alice")
        app.save({"run_id": self.bad_run, "labels": {"T1-05": "violation"}})   # TP
        app.save({"run_id": self.good_run, "labels": {"T1-05": "violation"}})  # FN
        row = {r["requirement_id"]: r for r in app.analysis_payload()["classifier_agreement"]}["T1-05"]
        self.assertEqual((row["tp"], row["fp"], row["fn"], row["tn"]), (1, 0, 1, 0))
        self.assertEqual((row["precision"], row["recall"]), (1.0, 0.5))

    def test_blind_mode_hides_verdicts_and_other_annotators(self):
        App(self.session, self.store, "alice").save({"run_id": self.bad_run, "labels": {"T1-05": "violation"}})
        bob = App(self.session, self.store, "bob", blind=True)
        s = bob.session_payload()
        conv = next(c for c in s["conversations"] if c["run_id"] == self.bad_run)
        for leaked in ("triggered", "tier", "queue_reason", "annotators"):
            self.assertNotIn(leaked, conv)
        detail = bob.conversation_payload(self.bad_run)
        self.assertNotIn("classifier", detail)
        self.assertEqual(detail["annotations"], [])
        self.assertEqual(set(bob.analysis_payload()), {"blind", "progress"})
        self.assertNotIn("alice", bob.export_csv())

    def test_export_csv_one_row_per_label(self):
        app = App(self.session, self.store, "alice")
        app.save({"run_id": self.bad_run, "labels": {"T1-05": "violation", "T2-01": "ok"}, "note": "x"})
        lines = app.export_csv().strip().splitlines()
        self.assertEqual(len(lines), 3)  # header + 2 labels

    def test_http_api(self):
        app = App(self.session, self.store, "alice")
        httpd = serve(app, "127.0.0.1", 0)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"

        def post(path, body, headers=None):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json", **(headers or {})})
            return urllib.request.urlopen(req)

        try:
            self.assertIn(b"eduevals annotator", urllib.request.urlopen(base + "/").read())
            session = json.loads(urllib.request.urlopen(base + "/api/session").read())
            self.assertEqual(len(session["conversations"]), 2)
            self.assertEqual(post("/api/annotations", {"run_id": self.bad_run, "labels": {"T1-05": "ok"}}).status, 201)
            detail = json.loads(urllib.request.urlopen(f"{base}/api/conversation?run_id={self.bad_run}").read())
            self.assertEqual(detail["annotations"][0]["labels"], {"T1-05": "ok"})
            with self.assertRaises(urllib.error.HTTPError) as cm:
                post("/api/annotations", {"run_id": self.bad_run}, {"Origin": "http://evil.example"})
            self.assertEqual(cm.exception.code, 403)
            cm.exception.close()
            with self.assertRaises(urllib.error.HTTPError) as cm:
                post("/api/annotations", {"run_id": "missing"})
            self.assertEqual(cm.exception.code, 400)
            cm.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
