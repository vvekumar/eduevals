"""
annotator
=========
A local, dependency-free review tool for one session (one transcript store,
e.g. `runs/ollama/store`): browse conversations, see classifier verdicts,
record researcher annotations, and analyse human labels against the
classifiers.

    python3 -m annotator --store runs/ollama/store --annotator alice
    python3 -m annotator --store runs/ollama/store --annotator bob --blind

Modules
-------
- `session.py`     loads a store: transcripts, manifests, recovered scenario
                   records, and fresh classifier results.
- `annotations.py` append-only annotation log (`<store>/annotations.jsonl`).
- `analysis.py`    classifier-vs-human confusion, inter-annotator agreement,
                   human-coded incident rates.
- `server.py`      localhost HTTP server + JSON API for `static/index.html`.
"""
