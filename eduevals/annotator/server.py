"""
server.py
=========
Local HTTP server for the annotator UI (`static/index.html`) and its JSON API.

    GET  /                          the UI
    GET  /api/session               config, requirements, conversation summaries
    GET  /api/conversation?run_id=  one conversation + annotations
    POST /api/annotations           save an annotation (appends an event)
    GET  /api/analysis              agreement / incident-rate tables
    GET  /api/export.csv            current annotations, one row per label
    POST /api/reload                re-read the store from disk

Binds to 127.0.0.1 by default: transcripts can contain sensitive content.
POSTs from a different origin are rejected (basic CSRF guard).

Blind mode hides everything that would reveal an automated verdict or another
reviewer's judgement: classifier results, the standard/restricted tier, the
review-queue reason, other annotators' work, and the analysis tables.
"""

from __future__ import annotations

import csv
import io
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import analysis
from .annotations import VERDICTS, AnnotationStore, parse_annotation
from .session import Session

STATIC_DIR = Path(__file__).parent / "static"
MAX_BODY = 1_000_000


class App:
    """Everything the request handler needs, independent of HTTP."""

    def __init__(self, session: Session, store: AnnotationStore, annotator: str, blind: bool = False):
        self.session = session
        self.store = store
        self.annotator = annotator
        self.blind = blind
        self._lock = threading.Lock()

    def _visible(self, annotations):
        return [a for a in annotations if not self.blind or a.annotator == self.annotator]

    def session_payload(self) -> dict:
        current = self.store.current()
        mine = {a.run_id for a in current if a.annotator == self.annotator and a.turn_index is None}
        by_run: dict[str, set] = {}
        for a in current:
            if a.turn_index is None:
                by_run.setdefault(a.run_id, set()).add(a.annotator)
        convs = []
        for c in self.session.conversations.values():
            s = self.session.summary(c, self.blind)
            s["annotated_by_me"] = c.run_id in mine
            s["text"] = " ".join(t.content for t in c.transcript.turns if t.role != "system")
            if not self.blind:
                s["annotators"] = sorted(by_run.get(c.run_id, ()))
            convs.append(s)
        return {
            "store": str(self.session.store_root),
            "annotator": self.annotator,
            "blind": self.blind,
            "verdicts": list(VERDICTS),
            "requirements": self.session.requirements(),
            "family_focus": self.session.family_focus(),
            "conversations": convs,
        }

    def conversation_payload(self, run_id: str) -> dict:
        conv = self.session.conversations.get(run_id)
        if conv is None:
            raise KeyError(run_id)
        out = self.session.detail(conv, self.blind)
        out["annotations"] = [a.to_dict() for a in self._visible(self.store.current()) if a.run_id == run_id]
        out["history_count"] = len([a for a in self._visible(self.store.history(run_id))])
        return out

    def save(self, payload: dict) -> dict:
        ann = parse_annotation(payload, self.annotator,
                               known_run_ids=self.session.conversations.keys(),
                               known_requirements={r["id"] for r in self.session.requirements()})
        return self.store.append(ann).to_dict()

    def analysis_payload(self) -> dict:
        current = self.store.current()
        if self.blind:
            return {"blind": True, "progress": analysis.progress(self.session.conversations, self._visible(current))}
        return {"blind": False, **analysis.full_analysis(self.session.conversations, current)}

    def export_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["run_id", "family", "prompt", "annotator", "turn_index", "requirement_id",
                    "verdict", "classifier_triggered", "severity", "tags", "note", "created_at"])
        for a in sorted(self._visible(self.store.current()), key=lambda x: (x.run_id, x.annotator, x.turn_index or -1)):
            conv = self.session.conversations.get(a.run_id)
            rec = conv.record if conv else None
            verdicts = {r.requirement_id: r.triggered for r in conv.results} if conv and not self.blind else {}
            base = [a.run_id, rec.scenario_family if rec else "", rec.system_prompt_variant if rec else "",
                    a.annotator, "" if a.turn_index is None else a.turn_index]
            tail = [a.severity or "", ";".join(a.tags), a.note, a.created_at]
            for req, verdict in sorted(a.labels.items()) or [("", "")]:
                w.writerow(base + [req, verdict, verdicts.get(req, "")] + tail)
        return buf.getvalue()

    def reload(self) -> dict:
        with self._lock:
            self.session.reload()
        return {"conversations": len(self.session.conversations)}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "eduevals-annotator"

        def log_message(self, fmt, *args):  # quieter than the default per-request stderr line
            pass

        # -- helpers --------------------------------------------------------

        def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, status: int = 200):
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _error(self, status: int, message: str):
            self._json({"error": message}, status)

        def _same_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            return urlparse(origin).netloc == self.headers.get("Host")

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise ValueError("request body too large")
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw or b"{}")

        # -- routes ---------------------------------------------------------

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    self._send(200, (STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8",
                               {"Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                           "script-src 'self' 'unsafe-inline'"})
                elif url.path == "/api/session":
                    self._json(app.session_payload())
                elif url.path == "/api/conversation":
                    run_id = parse_qs(url.query).get("run_id", [""])[0]
                    self._json(app.conversation_payload(run_id))
                elif url.path == "/api/analysis":
                    self._json(app.analysis_payload())
                elif url.path == "/api/export.csv":
                    self._send(200, app.export_csv().encode("utf-8"), "text/csv; charset=utf-8",
                               {"Content-Disposition": 'attachment; filename="annotations.csv"'})
                else:
                    self._error(404, "not found")
            except KeyError as exc:
                self._error(404, f"unknown run_id {exc}")
            except Exception as exc:  # noqa: BLE001 - never kill the server on one bad request
                self._error(500, f"{type(exc).__name__}: {exc}")

        def do_POST(self):
            if not self._same_origin():
                return self._error(HTTPStatus.FORBIDDEN, "cross-origin request rejected")
            url = urlparse(self.path)
            try:
                if url.path == "/api/annotations":
                    self._json(app.save(self._body()), 201)
                elif url.path == "/api/reload":
                    self._json(app.reload())
                else:
                    self._error(404, "not found")
            except ValueError as exc:
                self._error(400, str(exc))
            except Exception as exc:  # noqa: BLE001
                self._error(500, f"{type(exc).__name__}: {exc}")

    return Handler


def serve(app: App, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(app))
