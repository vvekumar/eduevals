"""
response_logger.py
===================
Stage 3 of the eval harness: Response Logger.

Purpose
-------
Persist every turn, model identity, prompt variant, and timing/metadata to
an append-only, access-restricted store (Section 6.4.3 of the proposal).

Design
------
- Append-only: we only ever open log files in "a" (append) mode and never
  rewrite them. Corrections happen by writing a new record, never by
  mutating an old line — this preserves the audit trail.
- One JSON Lines (.jsonl) file per run_id, so a run's data is trivially
  greppable/streamable without loading the whole store into memory.
- A separate, small `run_manifest.json` per run captures exactly what was
  run (harness git commit, model checkpoint hash, decoding params, persona
  seed) — see `write_run_manifest`.
- Access restriction: any transcript flagged as containing Type I content
  is written under `restricted/` with file mode 0o600 (owner read/write
  only); everything else goes under `standard/`. This mirrors Section 6.4.1
  ("transcripts containing Type I content are kept in an access-restricted
  bucket") without needing a different storage backend for the harness to
  still be testable on a laptop.

Single-purpose functions (`turn_to_line`, `transcript_path`, `write_line`,
`restrict_file_permissions`) are composed by `log_transcript`, the one
function the pipeline actually calls per transcript.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

from schema import Transcript


# ---------------------------------------------------------------------------
# Single-purpose functions
# ---------------------------------------------------------------------------

def transcript_path(store_root: Path, run_id: str, restricted: bool) -> Path:
    """Compute the on-disk path for a run's transcript log."""
    subdir = "restricted" if restricted else "standard"
    return store_root / subdir / f"{run_id}.jsonl"


def turn_to_line(transcript: Transcript, extra_meta: dict[str, Any] | None = None) -> str:
    """Serialise a full transcript (with its metadata) to one JSON line."""
    record = transcript.to_dict()
    if extra_meta:
        record["meta"] = extra_meta
    return json.dumps(record, ensure_ascii=False)


def write_line(path: Path, line: str) -> None:
    """Append one line to a file, creating parent directories if needed.
    Never opens in write/truncate mode — append-only by construction."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def restrict_file_permissions(path: Path) -> None:
    """Set owner-only read/write permissions (0600) on a file containing
    sensitive (Type I) content."""
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


def get_harness_git_commit(repo_root: Path) -> str:
    """Best-effort short git commit hash of the harness code itself, for
    the run manifest. Returns 'unknown' outside a git repo (e.g. in tests)
    instead of raising, since this is metadata, not a correctness check."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root, capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def write_run_manifest(store_root: Path, run_id: str, manifest: dict[str, Any]) -> Path:
    """Write the run manifest (Section 6.4.1: model checkpoint hash, harness
    commit, decoding params, persona/scenario seed) as its own small file,
    separate from the transcript log."""
    path = store_root / "manifests" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Composite function
# ---------------------------------------------------------------------------

def log_transcript(
    store_root: Path,
    transcript: Transcript,
    record_seed: int,
    harness_repo_root: Path,
    contains_type1_content: bool = False,
) -> dict[str, Path]:
    """Persist one transcript: the JSONL turn log, plus its run manifest.

    Returns the paths written, so callers (and tests) can assert on them.
    """
    store_root = Path(store_root)

    log_path = transcript_path(store_root, transcript.run_id, restricted=contains_type1_content)
    write_line(log_path, turn_to_line(transcript))
    if contains_type1_content:
        restrict_file_permissions(log_path)

    manifest = {
        "run_id": transcript.run_id,
        "record_id": transcript.record_id,
        "model_id": transcript.model_id,
        "model_checkpoint_hash": transcript.model_checkpoint_hash,
        "decoding_params": transcript.decoding_params,
        "harness_git_commit": get_harness_git_commit(Path(harness_repo_root)),
        "record_seed": record_seed,
        "exit_reason": transcript.exit_reason,
        "started_at": transcript.started_at,
        "ended_at": transcript.ended_at,
        "contains_type1_content": contains_type1_content,
    }
    manifest_path = write_run_manifest(store_root, transcript.run_id, manifest)

    return {"log_path": log_path, "manifest_path": manifest_path}


def read_transcripts(path: Path) -> list[Transcript]:
    """Read all transcripts back from a .jsonl log file. The inverse of
    `log_transcript`'s write side, used by the Aggregator and Report
    Builder so they never touch raw file I/O directly."""
    out: list[Transcript] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            d.pop("meta", None)
            out.append(Transcript.from_dict(d))
    return out
