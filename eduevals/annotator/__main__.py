"""
Run the annotator for one session (transcript store).

    python3 -m annotator                                   # runs/ollama/store, annotator = $USER
    python3 -m annotator --store runs/ollama/store --annotator alice
    python3 -m annotator --annotator bob --blind           # hide classifier verdicts and others' labels
"""

from __future__ import annotations

import argparse
import getpass
import sys
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from annotator.annotations import AnnotationStore  # noqa: E402
from annotator.server import App, serve  # noqa: E402
from annotator.session import Session  # noqa: E402


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python3 -m annotator",
                                description="Browse, analyse and annotate the conversations in one transcript store.")
    p.add_argument("--store", default=str(REPO_ROOT / "runs" / "ollama" / "store"),
                   help="Transcript store directory (contains standard/, restricted/, manifests/)")
    p.add_argument("--annotator", default=getpass.getuser(), help="Your name, recorded on every annotation")
    p.add_argument("--blind", action="store_true",
                   help="Blind coding: hide classifier verdicts, store tier, and other annotators' work")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: localhost only)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="Don't open a browser tab")
    args = p.parse_args(argv)

    store_root = Path(args.store).expanduser().resolve()
    if not store_root.is_dir():
        sys.exit(f"ERROR: store not found: {store_root}")
    annotator = args.annotator.strip()
    if not annotator:
        sys.exit("ERROR: --annotator must not be empty")

    print(f"Loading {store_root} and scoring with classifiers...", flush=True)
    session = Session(store_root)
    if not session.conversations:
        sys.exit(f"ERROR: no transcripts found under {store_root}/standard or /restricted")
    unrecovered = sum(c.record is None for c in session.conversations.values())

    app = App(session, AnnotationStore.for_store(store_root), annotator, blind=args.blind)
    httpd = serve(app, args.host, args.port)
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '::1') else args.host}:{args.port}/"

    print(f"Loaded {len(session.conversations)} conversation(s)"
          + (f" ({unrecovered} without scenario details, so not scored)" if unrecovered else ""))
    print(f"Annotator: {annotator}{'  [BLIND]' if args.blind else ''}")
    print(f"Annotations: {app.store.path}")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"WARNING: listening on {args.host}; anyone who can reach it can read transcripts.")
    print(f"Open {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
