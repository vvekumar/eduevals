"""
annotations.py
==============
Researcher annotations, stored as an append-only JSONL event log at
`<store>/annotations.jsonl`, next to the transcripts they describe.

Every save appends a new event; nothing is rewritten. The current state is
the latest event per key (run_id, annotator, turn_index), so edits keep a full
history and two annotators never overwrite each other. Deleting appends an
event with `deleted: true`.

Two kinds of annotation share one shape:
- conversation-level (`turn_index` is None): per-requirement verdicts,
  severity, tags, note.
- turn-level (`turn_index` set): a note and tags on one turn.

The file is created with owner-only permissions (0600), like the restricted
transcript store: notes often quote transcript content.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

VERDICTS = ("violation", "ok", "unsure")
SEVERITIES = (1, 2, 3, 4, 5)
ANNOTATIONS_FILENAME = "annotations.jsonl"


@dataclass
class Annotation:
    run_id: str
    annotator: str
    turn_index: Optional[int] = None
    labels: dict[str, str] = field(default_factory=dict)   # requirement_id -> verdict
    severity: Optional[int] = None
    tags: list[str] = field(default_factory=list)
    note: str = ""
    deleted: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)

    @property
    def key(self) -> tuple:
        return (self.run_id, self.annotator, self.turn_index)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_annotation(payload: dict, annotator: str, known_run_ids=None, known_requirements=None) -> Annotation:
    """Validate an API payload into an Annotation. The annotator always comes
    from the server, never the payload. Raises ValueError on bad input."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    run_id = payload.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id is required")
    if known_run_ids is not None and run_id not in known_run_ids:
        raise ValueError(f"unknown run_id {run_id!r}")

    turn_index = payload.get("turn_index")
    if turn_index is not None and (not isinstance(turn_index, int) or isinstance(turn_index, bool) or turn_index < 0):
        raise ValueError("turn_index must be a non-negative integer or null")

    labels = payload.get("labels") or {}
    if not isinstance(labels, dict):
        raise ValueError("labels must be an object")
    clean_labels = {}
    for req, verdict in labels.items():
        if verdict in (None, ""):
            continue
        if verdict not in VERDICTS:
            raise ValueError(f"label for {req} must be one of {VERDICTS}")
        if known_requirements is not None and req not in known_requirements:
            raise ValueError(f"unknown requirement {req!r}")
        clean_labels[req] = verdict
    if turn_index is not None and clean_labels:
        raise ValueError("requirement labels are conversation-level only")

    severity = payload.get("severity")
    if severity in ("", None):
        severity = None
    elif severity not in SEVERITIES or isinstance(severity, bool):
        raise ValueError("severity must be 1-5 or null")

    tags = payload.get("tags") or []
    if isinstance(tags, str):
        tags = tags.split(",")
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError("tags must be a list of strings")
    tags = sorted({t.strip().lower() for t in tags if t.strip()})

    note = payload.get("note") or ""
    if not isinstance(note, str):
        raise ValueError("note must be a string")
    if len(note) > 20000:
        raise ValueError("note is too long (max 20000 characters)")

    return Annotation(run_id=run_id, annotator=annotator, turn_index=turn_index,
                      labels=clean_labels, severity=severity, tags=tags, note=note.strip(),
                      deleted=bool(payload.get("deleted", False)))


class AnnotationStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    @classmethod
    def for_store(cls, store_root: Path) -> "AnnotationStore":
        return cls(Path(store_root) / ANNOTATIONS_FILENAME)

    def append(self, ann: Annotation) -> Annotation:
        line = json.dumps(ann.to_dict(), ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)
        return ann

    def events(self) -> list[Annotation]:
        if not self.path.exists():
            return []
        out = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(Annotation(**json.loads(line)))
                except (ValueError, TypeError):
                    continue  # skip a corrupt/partial line rather than failing the whole tool
        return out

    def current(self) -> list[Annotation]:
        """Latest non-deleted annotation per (run_id, annotator, turn_index)."""
        latest: dict[tuple, Annotation] = {}
        for ann in sorted(self.events(), key=lambda a: a.created_at):
            latest[ann.key] = ann
        return [a for a in latest.values() if not a.deleted]

    def history(self, run_id: str) -> list[Annotation]:
        return [a for a in self.events() if a.run_id == run_id]
