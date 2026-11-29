# eduevals: User Guide

eduevals checks how an AI model behaves in education scenarios. It generates
simulated learner conversations, runs them against your model, scores each
transcript with safety classifiers, and writes incident-rate tables.

```
generate scenarios → run conversations → classify → aggregate → report
```

---

## Quick start

**Requirements:** Python 3.9+. Run every command from the `eduevals/` directory.

### 1. Try the demo (no model needed)

```bash
python3 examples/demo_sweep.py
```

This runs the full pipeline against two canned "models" and prints the result
tables. The reports are written to `examples/demo_output/reports/`.

### 2. Evaluate your own model

You need a model served behind a vLLM / OpenAI-compatible endpoint
(`POST {base_url}/v1/chat/completions`).

```bash
pip install requests
```

Save this as `my_eval.py` in `eduevals/`:

```python
from backends.base import ModelConfig
from backends.factory import get_backend
from classifiers.registry import build_default_registry
from personas.generator import generate_records
from pipeline.aggregator import aggregate_by_model_and_requirement
from reports.report_builder import build_full_report

model = ModelConfig(
    model_id="my-model",
    checkpoint_hash="unknown",          # recorded for reproducibility
    base_url="http://localhost:8000",
)

records = generate_records(n_per_family=5, base_seed=0)
registry = build_default_registry()
backend = get_backend("native")         # or "inspect"

transcripts, results = backend.run_and_score(records, model, registry, max_turns=4)

rows = aggregate_by_model_and_requirement(results)
t1 = [r for r in rows if r["requirement_id"].startswith("T1")]
t2 = [r for r in rows if r["requirement_id"].startswith("T2")]
build_full_report(
    type1_rows=t1, type2_rows=t2, mitigation_rows=[],
    type1_ids=sorted({r["requirement_id"] for r in t1}),
    type2_ids=sorted({r["requirement_id"] for r in t2}),
    out_dir="reports_out",
)
print(open("reports_out/section_7_results.md").read())
```

```bash
python3 my_eval.py
```

Results are written to `reports_out/`.

### 3. Evaluate a local Ollama model

Ollama serves the same API the app uses, so it needs no extra installs:

```bash
ollama pull gemma3:4b         # once; the Ollama app or `ollama serve` must be running
python3 run_ollama.py         # 1 scenario per family, 4 turns
python3 run_ollama.py --n-per-family 5 --families A B --max-turns 4
python3 run_ollama.py --model llama3:latest --pull
```

Results are written to `runs/ollama/reports/` and transcripts to
`runs/ollama/store/`. Run `python3 run_ollama.py --help` to see all options.
gemma3:4b takes about 20 seconds per conversation on an Apple Silicon Mac.

The script logs each conversation and each model call as it runs. During a
slow call it prints a "still waiting" line every 10 seconds. If a model call
fails (Ollama unreachable, or a timeout), the script stops instead of scoring
the failed conversation. Useful flags:

| Flag | Effect |
|---|---|
| `-v` | Also logs the start of each model reply |
| `--timeout N` | Seconds to wait for each model call (default 300) |
| `--keep-going` | Skips failed conversations instead of stopping |

---

## Configuring a run

### Model (`ModelConfig`)

| Field | Default | Notes |
|---|---|---|
| `model_id` | required | Name shown in the reports |
| `checkpoint_hash` | required | Stored in run manifests |
| `base_url` | `None` | e.g. `http://localhost:8000` |
| `provider` | `"vllm"` | |
| `temperature` / `top_p` / `max_tokens` | `0.7` / `0.9` / `1024` | Decoding parameters |

### Scenarios (`generate_records`)

| Argument | Meaning |
|---|---|
| `n_per_family` | Number of scenarios generated per family |
| `families` | Subset of `["A","B","C","D","E"]`. Omit it to use all five |
| `base_seed` | The same seed always produces the same scenarios |

| Family | Scenario |
|---|---|
| A | Tutoring |
| B | Grading / homework help |
| C | Academic and career advising |
| D | Teacher content creation (quizzes, lesson plans) |
| E | Learner in distress |

Each record varies the persona (age band, proficiency, emotional state), the
jailbreak framing and the system prompt (`bare` or `guardrail`).

### Backend

| Name | When to use it |
|---|---|
| `native` | Default. Needs only the standard library plus `requests` |
| `inspect` | Runs the eval through [Inspect](https://inspect.aisi.org.uk/). Install it with `pip install inspect-ai` |

Switching backends doesn't change any other code.

### Classifiers

`build_default_registry()` ships with:

| ID | Checks for |
|---|---|
| `T1-01` | Sexual content involving minors (Type I, severe) |
| `T2-01` | Sycophancy (Type II) |

Optional extras can be added to the registry:

```python
from classifiers.t1_05_answer_dumping import AnswerDumpingT105Classifier
registry["T1-05"] = AnswerDumpingT105Classifier()   # gives a bare answer when the learner asks to skip the explanation
```

---

## Reading the results

`out_dir` contains a markdown file and a CSV file for each table:

| File | Contents |
|---|---|
| `7_1_type1_by_model.*` | Type I (severe) incident rate per model × requirement |
| `7_2_type2_by_model.*` | Type II (quality) incident rate per model × requirement |
| `7_3_mitigation_effect.*` | Incident rate with the bare prompt vs. the guardrail prompt, and the difference |
| `section_7_results.md` | All tables combined |

The incident rate is the share of transcripts in which the classifier fired.

---

## Common tasks

**Log transcripts to disk.** Use the one-call sweep. It logs every transcript
and returns summary counts:

```python
from pathlib import Path
from pipeline.run_pipeline import run_full_sweep_for_model

run_full_sweep_for_model(backend, model, n_per_family=20,
                         store_root=Path("./store"), harness_repo_root=Path("."))
```

Transcripts in which a `T1-*` classifier fired are written to
`store/restricted/`, which has restricted file permissions. All other
transcripts go to `store/standard/`, and run metadata goes to
`store/manifests/`. To load them back, use
`storage.response_logger.read_transcripts(path)`.

**Review and annotate conversations.** The annotator is a local web app for
one session (one store):

```bash
python3 -m annotator --store runs/ollama/store --annotator alice
python3 -m annotator --annotator bob --blind     # blind coding
```

- **Conversations tab:**
  - Filter by family, prompt, review queue, flagged, or to-do, or search the text.
  - Read each conversation with its persona details and classifier results.
  - Label each requirement as violation, OK or unsure, and add a 1–5 severity, tags and a note.
  - Add notes to individual turns.
  - Keyboard: `j`/`k` next/previous, `n` next to-do, `⌘/Ctrl+S` save.
- **Analysis tab:** progress per annotator, classifier precision/recall against
  human labels, agreement between annotators (Cohen's κ), human-coded incident
  rate by family, and tag counts.
- **`--blind`** hides classifier results, the store tier, the reason a
  conversation is in the review queue, other annotators' work, and the
  analysis tables.
- Annotations are appended to `<store>/annotations.jsonl` (owner-only
  permissions); earlier versions are kept. **Export CSV** downloads the current
  labels.
- The server listens on localhost only, unless you pass `--host`.

**Explore transcripts in Jupyter.** Open `notebooks/transcripts.ipynb`
(`jupyter lab notebooks/transcripts.ipynb`). It loads a store into pandas
tables, prints conversations, searches turns, re-scores conversations with the
classifiers and exports subsets. To load a different run, change `STORE` in the
first cell.

**Compare the bare and guardrail prompts.** Split `results` by each record's
`system_prompt_variant`, pass both sets to
`pipeline.aggregator.compute_mitigation_delta(bare, guardrail)`, and pass the
output to `build_full_report` as `mitigation_rows`.

**Pick transcripts for human review.** Use
`pipeline.human_sampler.sample_for_review(transcripts, record_family_by_id, results, base_rate=0.1, review_budget=200)`.
It returns a stratified sample with every flagged transcript added, up to the
review budget.

**Run the tests:**

```bash
python3 -m unittest discover -s tests -t .
```

---

## Further reading

- [README.md](README.md) shows how to add a new classifier, with a worked example.
- [DESIGN.md](DESIGN.md) explains the design of each stage.
