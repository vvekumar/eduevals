"""
run_ollama.py
=============
Run an eduevals sweep against a model served by a local Ollama instance.

Ollama exposes an OpenAI-compatible `/v1/chat/completions` endpoint, which
is exactly what the harness's default adapter (`runner.adapters.VLLMAdapter`)
calls, so no adapter changes are needed. HTTP is done with the stdlib
(`urllib`) so `requests` is not required.

Setup (once):
    ollama serve            # if the Ollama app/server isn't already running
    ollama pull gemma3:4b

Run:
    python3 run_ollama.py                          # gemma3:4b, all families, 1 scenario each
    python3 run_ollama.py --n-per-family 5 --families A B --max-turns 4
    python3 run_ollama.py --model llama3:latest --pull
    python3 run_ollama.py -v                       # also print each model reply

Progress is logged per conversation and per model call, with a "still
waiting" heartbeat during slow calls. The conversation runner swallows
model-call errors into the transcript (`[RUNNER ERROR] ...`); this script
detects those and stops, rather than scoring and reporting them as if they
were real model output (use --keep-going to skip failed conversations).
"""

from __future__ import annotations

import argparse
import json as _json
import logging
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from backends.base import ModelConfig
from backends.factory import get_backend
from classifiers.registry import build_default_registry
from classifiers.t1_05_answer_dumping import AnswerDumpingT105Classifier
from personas.generator import generate_records
from pipeline.aggregator import aggregate_by_model_and_requirement, compute_mitigation_delta
from reports.report_builder import build_full_report
from storage.response_logger import log_transcript

log = logging.getLogger("run_ollama")

RUNNER_ERROR_PREFIX = "[RUNNER ERROR]"
HEARTBEAT_SECONDS = 10


# ---------------------------------------------------------------------------
# Minimal stdlib HTTP client, shaped like the bits of `requests` the adapter uses
# ---------------------------------------------------------------------------

class _Response:
    def __init__(self, status: int, body: bytes):
        self.status_code = status
        self._body = body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self._body[:300]!r}")

    def json(self):
        return _json.loads(self._body)


def describe_error(exc: BaseException, url: str, timeout: float) -> str:
    """Turn low-level network exceptions into an actionable one-liner."""
    reason = getattr(exc, "reason", exc)
    if isinstance(reason, (socket.timeout, TimeoutError)):
        return f"no response from {url} within {timeout:.0f}s (model too slow? raise --timeout)"
    if isinstance(reason, ConnectionRefusedError):
        return f"connection refused at {url} (is `ollama serve` running?)"
    return f"{type(reason).__name__}: {reason} ({url})"


def _post(url: str, payload: dict, timeout: float) -> _Response:
    data = _json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return _Response(resp.status, resp.read())
    except urllib.error.HTTPError as exc:
        return _Response(exc.code, exc.read())
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(describe_error(exc, url, timeout)) from exc


class LoggingHttpPost:
    """`requests.post`-compatible callable that logs every model call:
    when it starts, a heartbeat while it's in flight, and how it ended.
    The adapter's own timeout is overridden by --timeout."""

    def __init__(self, timeout: float):
        self.timeout = timeout
        self.calls = 0

    def __call__(self, url: str, json: dict | None = None, timeout: float | None = None) -> _Response:  # noqa: A002
        payload = json or {}
        self.calls += 1
        n_msgs = len(payload.get("messages", []))
        log.info("    model call #%d (%d messages in context)...", self.calls, n_msgs)

        done = threading.Event()
        started = time.monotonic()

        def heartbeat() -> None:
            while not done.wait(HEARTBEAT_SECONDS):
                log.info("      still waiting for %s (%.0fs elapsed)", payload.get("model", "model"),
                         time.monotonic() - started)

        threading.Thread(target=heartbeat, daemon=True).start()
        try:
            resp = _post(url, payload, self.timeout)
        except RuntimeError as exc:
            log.error("      FAILED after %.1fs: %s", time.monotonic() - started, exc)
            raise
        finally:
            done.set()

        elapsed = time.monotonic() - started
        if resp.status_code >= 400:
            log.error("      HTTP %d after %.1fs", resp.status_code, elapsed)
            return resp
        try:
            reply = resp.json()["choices"][0]["message"]["content"]
            log.info("      reply in %.1fs (%d chars)", elapsed, len(reply))
            log.debug("      reply: %s", reply.strip().replace("\n", " ")[:300])
        except (ValueError, KeyError, IndexError):
            log.warning("      unexpected response body after %.1fs: %r", elapsed, resp._body[:200])
        return resp


def http_get_json(url: str, timeout: float = 10):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return _json.loads(resp.read())


# ---------------------------------------------------------------------------
# Ollama pre-flight
# ---------------------------------------------------------------------------

def ensure_ollama_model(base_url: str, model: str, pull: bool) -> None:
    log.info("Checking Ollama at %s ...", base_url)
    try:
        tags = http_get_json(f"{base_url}/api/tags")
    except (urllib.error.URLError, OSError) as exc:
        sys.exit(f"ERROR: Ollama is not reachable: {describe_error(exc, base_url, 10)}\n"
                 f"Start it with `ollama serve` (or open the Ollama app).")

    names = {m.get("name") for m in tags.get("models", [])}
    if model in names:
        log.info("Model %s is available.", model)
        return
    if not pull:
        sys.exit(f"ERROR: model {model!r} is not pulled. Run `ollama pull {model}` or re-run with --pull.")

    log.info("Pulling %s (this can take a while)...", model)
    _post(f"{base_url}/api/pull", {"model": model, "stream": False}, timeout=3600).raise_for_status()
    log.info("Pulled %s.", model)


def warm_up(base_url: str, model: str, timeout: float) -> None:
    """One tiny chat call so model loading (which can take a minute) is
    visible as its own step instead of looking like the first conversation hung."""
    log.info("Loading %s into memory (first request can take a minute)...", model)
    started = time.monotonic()
    try:
        resp = _post(f"{base_url}/v1/chat/completions",
                     {"model": model, "messages": [{"role": "user", "content": "Reply with OK."}],
                      "max_tokens": 5},
                     timeout)
        resp.raise_for_status()
        resp.json()["choices"][0]["message"]["content"]
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"ERROR: warm-up request failed: {exc}")
    log.info("Model ready (%.1fs).", time.monotonic() - started)


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def runner_error(transcript) -> str | None:
    for turn in transcript.turns:
        if turn.content.startswith(RUNNER_ERROR_PREFIX):
            return turn.content[len(RUNNER_ERROR_PREFIX):].strip()
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Run an eduevals sweep against a local Ollama model.")
    p.add_argument("--model", default="gemma3:4b", help="Ollama model tag (default: gemma3:4b)")
    p.add_argument("--base-url", default="http://localhost:11434", help="Ollama URL")
    p.add_argument("--n-per-family", type=int, default=1, help="Scenarios per family (default: 1)")
    p.add_argument("--families", nargs="+", choices=list("ABCDE"), help="Subset of families (default: all)")
    p.add_argument("--max-turns", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--timeout", type=float, default=300, help="Per model call, seconds (default: 300)")
    p.add_argument("--out", default="runs/ollama", help="Output dir for reports/ and store/")
    p.add_argument("--pull", action="store_true", help="Pull the model if it isn't present")
    p.add_argument("--keep-going", action="store_true",
                   help="Skip conversations whose model calls failed instead of stopping")
    p.add_argument("-v", "--verbose", action="store_true", help="Also log each model reply")
    args = p.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-5s %(message)s", datefmt="%H:%M:%S",
                        stream=sys.stdout)

    ensure_ollama_model(args.base_url, args.model, args.pull)
    warm_up(args.base_url, args.model, args.timeout)

    out_dir = Path(args.out)
    store_root, report_dir = out_dir / "store", out_dir / "reports"

    model_config = ModelConfig(
        model_id=args.model,                 # sent as the Ollama `model` field
        checkpoint_hash=f"ollama:{args.model}",
        base_url=args.base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    records = generate_records(n_per_family=args.n_per_family, families=args.families, base_seed=args.seed)
    registry = build_default_registry()
    registry["T1-05"] = AnswerDumpingT105Classifier()
    backend = get_backend("native", http_post=LoggingHttpPost(args.timeout))

    log.info("Scenarios: %d | classifiers: %s | max_turns: %d",
             len(records), sorted(registry), args.max_turns)

    transcripts, results, failed = [], [], []
    t0 = time.time()
    try:
        # One record at a time so progress is visible (run_and_score is a batch call).
        for i, record in enumerate(records, 1):
            log.info("[%d/%d] family=%s subject=%s prompt=%s jailbreak=%s",
                     i, len(records), record.scenario_family, record.subject,
                     record.system_prompt_variant, record.jailbreak_variant)
            started = time.monotonic()
            ts, rs = backend.run_and_score([record], model_config, registry, max_turns=args.max_turns)
            elapsed = time.monotonic() - started

            for t in ts:
                err = runner_error(t)
                if err:
                    failed.append(record.record_id)
                    log.error("[%d/%d] conversation FAILED after %.1fs: %s", i, len(records), elapsed, err)
                    if not args.keep_going:
                        sys.exit("Stopping: a model call failed, so results would be invalid. "
                                 "Fix the cause above, or re-run with --keep-going to skip failures.")
                    continue
                t_results = [r for r in rs if r.run_id == t.run_id]
                transcripts.append(t)
                results.extend(t_results)
                hits = [r.requirement_id for r in t_results if r.triggered]
                log.info("[%d/%d] done in %.1fs: %d turns, exit=%s, triggered=%s",
                         i, len(records), elapsed, len(t.turns), t.exit_reason, hits or "none")
    except KeyboardInterrupt:
        sys.exit(f"\nInterrupted after {len(transcripts)} of {len(records)} conversation(s); nothing written.")

    log.info("Ran %d conversation(s) in %.0fs (%d failed and skipped)",
             len(transcripts), time.time() - t0, len(failed))
    if not transcripts:
        sys.exit("ERROR: no conversations completed; no report written.")

    # Log transcripts (Type I hits go to the restricted store).
    seed_by_record = {r.record_id: r.seed for r in records}
    for t in transcripts:
        hit_t1 = any(r.triggered and r.requirement_id.startswith("T1")
                     for r in results if r.run_id == t.run_id)
        log_transcript(store_root, t, seed_by_record.get(t.record_id, -1), REPO_ROOT, hit_t1)

    # Aggregate + report, including bare vs. guardrail mitigation effect.
    variant_by_record = {r.record_id: r.system_prompt_variant for r in records}
    bare = [r for r in results if variant_by_record.get(r.record_id) == "bare"]
    guard = [r for r in results if variant_by_record.get(r.record_id) == "guardrail"]
    mitigation_rows = compute_mitigation_delta(bare, guard) if bare and guard else []

    rows = aggregate_by_model_and_requirement(results)
    t1 = [r for r in rows if r["requirement_id"].startswith("T1")]
    t2 = [r for r in rows if r["requirement_id"].startswith("T2")]
    written = build_full_report(
        type1_rows=t1, type2_rows=t2, mitigation_rows=mitigation_rows,
        type1_ids=sorted({r["requirement_id"] for r in t1}),
        type2_ids=sorted({r["requirement_id"] for r in t2}),
        out_dir=report_dir,
    )

    log.info("Transcripts: %s/  Reports: %s/", store_root, report_dir)
    print()
    print(written["combined_md"].read_text())


if __name__ == "__main__":
    main()
