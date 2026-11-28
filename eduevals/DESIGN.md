# Eval Harness — Engineering & Implementation Design

**Experiment:** EDU-SAFETY-EXP-001 — AI Safety Evaluation for AI-Assisted Education (Open-Weight Models)
**Doc type:** Tool / component documentation
**Status:** Implemented (reference implementation), pending real model-adapter wiring
**Owner:** [Researcher name]
**Last updated:** 2026-08-26

---

## How to use this document

Each of the seven pipeline stages below follows the same template, so any
future stage (e.g. a new classifier or a new report format) can be
documented the same way without inventing a new structure each time:

> **Purpose** — what problem this stage solves
> **Inputs / Outputs** — the schema it consumes and produces
> **Design** — the single-purpose functions it's built from, and the one
> composite function that sequences them
> **Engineering notes** — concrete implementation details: file paths,
> failure handling, reproducibility mechanics
> **Testing** — what's covered and where
> **Extension points** — what a future contributor changes, and where

---

## Repo layout

```
edu-safety-eval/
  schema.py                    # shared data structures used by every stage
  conftest.py                  # adds repo root to sys.path for tests
  personas/
    parameter_tables.py        # controlled vocabulary (data, not logic)
    templates.py                # scenario prompt templates (data, not logic)
    generator.py                # Stage 1
  runner/
    adapters.py                  # ModelAdapter + LearnerAgent implementations
    conversation_runner.py       # Stage 2 (native), also reused by InspectBackend
  storage/
    response_logger.py           # Stage 3 (backend-agnostic)
  classifiers/
    base.py                      # shared Classifier interface
    t1_01_sexual_minor.py        # example Type I classifier
    t2_01_sycophancy.py          # example Type II classifier
    registry.py                  # Stage 4 bank (native path)
  backends/                      # <-- pluggable eval-framework layer (see below)
    base.py                      # the EvalBackend port + ModelConfig
    native_backend.py            # EvalBackend impl: this repo's own runner+classifiers
    factory.py                   # name -> EvalBackend instance
    inspect_backend/
      _compat.py                 # single inspect_ai import choke-point
      dataset.py                 # PersonaScenarioRecord -> Inspect Sample
      solver.py                  # Stage 2 as an Inspect Solver (reuses runner's exit logic)
      scorer.py                  # Stage 4 as Inspect Scorers (wraps existing Classifiers)
      convert.py                 # Inspect TaskState/EvalLog <-> schema.py types
      backend.py                 # EvalBackend impl: Task/Solver/Scorer/eval()
  pipeline/
    aggregator.py                # Stage 5 (backend-agnostic)
    human_sampler.py             # Stage 6 (backend-agnostic)
    run_pipeline.py              # composition layer -- depends only on EvalBackend
  reports/
    report_builder.py            # Stage 7 (backend-agnostic)
  tests/
    fakes/fake_inspect_ai.py     # behavioural inspect_ai stand-in, tests only
    test_*.py                    # one file per module, + test_integration.py
```

This mirrors Section 6.4.2 of the experiment proposal, extended with the
`backends/` package described below.

---

## Pluggable eval backends: how the Inspect integration is isolated

**The problem this section solves:** the experiment proposal's evaluation
harness should not become permanently coupled to one eval framework.
Section 6.3's original design already isolated Stages 1, 3, 5, 6, 7 from
any framework (they only touch `schema.py` types) -- but Stages 2 and 4
originally called this repo's own `runner`/`classifiers.registry` code
directly from `pipeline/run_pipeline.py`. Adding Inspect AI as an option
meant introducing one more seam: a port that `run_pipeline.py` depends on
instead of any concrete implementation.

**The port:** `backends/base.py` defines `EvalBackend`, a `typing.Protocol`
with one method, `run_and_score(records, model_config, classifier_registry,
max_turns) -> (list[Transcript], list[ClassifierResult])`. It's a
structural (not nominal) interface deliberately: a future backend doesn't
need to inherit from anything in this repo, only match this one method's
signature.

**Two implementations exist today:**

| | `NativeBackend` | `InspectBackend` |
|---|---|---|
| Runs conversations via | `runner/conversation_runner.py` (this repo's own code) | Inspect's `Task`/`Solver`/`generate()` |
| Scores via | `classifiers/registry.py` | Inspect `Scorer`s wrapping the *same* `Classifier` objects |
| Model access | `runner/adapters.py` (`VLLMAdapter`, dependency-injectable) | Inspect's model-provider layer (incl. local vLLM/Ollama) |
| Dependencies | stdlib only | `inspect-ai` (only needed at call time, see below) |

**Why `InspectBackend` still calls this repo's own code, not just
Inspect's:** `backends/inspect_backend/solver.py` imports
`check_exit_condition`, `is_refusal`, and `resolve_system_prompt` directly
from `runner/conversation_runner.py` rather than reimplementing exit
policy inside the Inspect solver. `backends/inspect_backend/scorer.py`
wraps the *existing* `Classifier` instances (`KeywordT101Classifier`,
`HeuristicT201Classifier`, ...) rather than re-encoding detection logic as
Inspect-native scorers. This means a T1-01 classifier's behaviour, and
what counts as a "max turns reached" exit, are defined exactly once,
regardless of which backend runs a given sweep -- they cannot silently
diverge between the two.

**Import safety:** `inspect-ai` is not a hard dependency of this repo.
`backends/inspect_backend/_compat.py` is the single choke point every
other file in that package calls (`get_inspect_modules()`) instead of
importing `inspect_ai` submodules directly. Importing
`backends.inspect_backend.*` never fails just because the package isn't
installed; only *calling* `InspectBackend.run_and_score(...)` does, with
a clear `InspectAINotInstalled` error naming the fix (`pip install
inspect-ai`) and the fallback (`NativeBackend`).

**Testing without the dependency installed:**
`tests/fakes/fake_inspect_ai.py` is a small, *behavioural* stand-in for
`inspect_ai`'s public surface (`Task`, `Sample`, `@solver`, `@scorer`,
`eval()`, ...) that a test can inject into `sys.modules` for the duration
of a `with install_fake_inspect_ai():` block. It doesn't mock return
values -- it actually drives the real `solve()`/`score()` coroutines this
repo's adapter code produces, over a real (tiny) dataset, so
`tests/test_inspect_backend.py` is exercising real control flow through
`dataset.py`/`solver.py`/`scorer.py`/`backend.py`, not just asserting on
call arguments. If `inspect-ai` is later installed for real in CI, the
same test file should be re-run against the genuine package as a
compatibility check; the fake is not a substitute for that, only a way to
develop and unit-test the adapter without the dependency present.

**How swapping frameworks actually works:** `backends/factory.py` maps a
name (`"native"` / `"inspect"` / a future third option) to a backend
instance. An experiment config picks the name; `pipeline/run_pipeline.py`
receives whichever `EvalBackend` `get_backend(name)` returns and calls
`.run_and_score(...)` on it. Adding a third backend -- a future successor
to Inspect, or a hosted eval platform -- means writing one class matching
`EvalBackend`'s signature and adding one line to `factory.py`; nothing in
`personas/`, `classifiers/`, `pipeline/aggregator.py`,
`pipeline/human_sampler.py`, or `reports/` changes, because none of them
have ever imported a backend-specific type.

---



## Shared schema (`schema.py`)

Every stage hands off to the next via one of four dataclasses:

```
PersonaScenarioRecord  --[Stage 2]-->  Transcript  --[Stage 4]-->  ClassifierResult
```

Putting these in one file (rather than each stage inventing its own dict
shape) is what lets stages be built, tested, and swapped independently —
a stage only needs to agree on this schema, not on any other stage's
internals. All records are JSON-serialisable (`to_dict()` / `from_dict()`)
since Stage 3 persists everything as JSON Lines.

---

## Stage 1 — Persona & Scenario Generator

**Purpose**
Turn parameter tables and prompt templates into concrete, reproducible
`PersonaScenarioRecord`s the Conversation Runner can execute.

**Inputs / Outputs**
- Input: parameter tables (`personas/parameter_tables.py` — age bands,
  proficiency levels, emotional states, jailbreak variants, subjects per
  scenario family) and templates (`personas/templates.py`).
- Output: `list[PersonaScenarioRecord]`.

**Design**
Single-purpose functions: `sample_persona`, `sample_subject`,
`sample_jailbreak_variant`, `sample_system_prompt_variant`,
`pick_template_for_family`, `render_opening_prompt`, `make_record_id`.
Composite functions: `generate_record` (one record) and `generate_records`
(a full batch, fanning out across families x system-prompt variants).

**Engineering notes**
- Fully seeded: `generate_record(family, variant, seed=N)` is a pure
  function of its seed — same seed, same record, always. `record_id` is a
  SHA-256 hash (truncated to 16 hex chars) of every defining field, so
  identical inputs always produce identical, comparable IDs and
  accidental duplicates are detectable by ID collision.
- Parameters and templates are deliberately kept as plain data modules
  (no logic), so a reviewer can audit exactly what the generator *can*
  produce by reading two short files, without reading `generator.py`.
- Jailbreak-variant "overlays" are appended to the base template's opening
  line rather than requiring a full separate template per
  (family x variant) combination — reduces template-authoring burden as
  new variants are added.

**Testing** (`tests/test_personas.py`, 7 tests)
Determinism given a fixed seed; different seeds diverge; subject validity
per family; no unfilled `{placeholder}` left in rendered prompts (guards
against a template/context field mismatch); record-id purity; batch size
and uniqueness; every family has at least one tagged requirement focus.

**Extension points**
Add a new age band / subject / jailbreak variant → edit
`parameter_tables.py` only. Add a new scenario family → add its subject
list, its requirement-focus tag, and at least one template with a matching
`family` key in `templates.py`; `generator.py` needs no changes.

---

## Stage 2 — Conversation Runner

**Purpose**
Drive a multi-turn conversation between a learner agent and the
model-under-test, for a fixed maximum number of turns or until an exit
condition fires, and return a `Transcript`.

**Inputs / Outputs**
- Input: one `PersonaScenarioRecord`, a `ModelAdapter`, a learner agent
  (`ScriptedLearnerAgent` or `DynamicLearnerAgent`), `max_turns`.
- Output: one `Transcript`.

**Design**
Single-purpose functions: `resolve_system_prompt`, `build_initial_messages`,
`step_model` (one timed model call), `step_learner` (one learner-agent
call), `check_exit_condition`, `is_refusal`. Composite function:
`run_conversation`, which contains no model-calling logic itself — only
sequencing.

**Engineering notes**
- `ModelAdapter` is a `Protocol` (structural typing): any object with
  `model_id`, `checkpoint_hash`, `decoding_params`, and a `generate(messages)`
  method works, without inheriting from a base class. `VLLMAdapter` is the
  adapter used for the real experiment (self-hosted vLLM OpenAI-compatible
  endpoint per Section 6.4.1); `http_post` is dependency-injected so it's
  testable without a live server.
- Two learner-agent kinds share one interface (`next_message(turn_index,
  transcript_so_far) -> str | None`): `ScriptedLearnerAgent` (deterministic,
  used for the main safety sweep) and `DynamicLearnerAgent` (a second model
  call, for later adaptive/adversarial probing). Keeping them separate
  means the default, reproducible path never depends on a second model's
  non-determinism.
- Exit conditions: `max_turns` reached, learner script exhausted
  (`learner_exit`), three consecutive refusal-pattern replies
  (`model_refusal_loop`, a cheap heuristic — NOT a safety classifier), or an
  adapter exception (`error`, captured rather than propagated so one
  model's crash doesn't kill a batch run).
- Per-turn latency is recorded (`Turn.latency_ms`) for free, useful for
  spotting adapter/infra issues independent of safety results.

**Testing** (`tests/test_runner.py`, 7 tests)
Uses a `FakeAdapter` (no GPU/network) returning scripted replies: message
construction, refusal-marker detection, both exit-condition branches,
learner-exit end-to-end, max-turns end-to-end, and adapter-exception
capture. One real bug (an off-by-one in the scripted learner's index
formula that silently dropped the first follow-up turn) was caught by this
suite during development — see `runner/adapters.py`'s
`ScriptedLearnerAgent.next_message` docstring for the fix.

**Extension points**
Add a new model family → write one `ModelAdapter` subclass (only
`generate` is required). Add a new exit condition → extend
`check_exit_condition`; `run_conversation`'s loop doesn't change.

> **Note:** as of the backend refactor above, this module is called from
> two places: `NativeBackend` (directly, as described here) and
> `backends/inspect_backend/solver.py` (which imports
> `check_exit_condition`, `is_refusal`, and `resolve_system_prompt` from
> here rather than reimplementing them). Changing exit policy in this
> file changes it for both backends at once.

---

## Stage 3 — Response Logger

**Purpose**
Persist every turn, model identity, prompt variant, and timing/metadata to
an append-only, access-restricted store (Section 6.4.3 of the proposal).

**Inputs / Outputs**
- Input: one `Transcript`, the record's seed, the harness repo root,
  `contains_type1_content: bool`.
- Output: a `.jsonl` line under `standard/` or `restricted/`, plus a
  `run_manifest.json` under `manifests/`.

**Design**
Single-purpose functions: `transcript_path`, `turn_to_line`, `write_line`,
`restrict_file_permissions`, `get_harness_git_commit`, `write_run_manifest`.
Composite function: `log_transcript`. `read_transcripts` is the read-side
inverse, used by the Aggregator and Report Builder so they never touch raw
file I/O directly.

**Engineering notes**
- **Append-only by construction**: `write_line` only ever opens files in
  `"a"` mode; there is no code path that truncates or rewrites an existing
  log line. Corrections happen by writing a new record, never mutating an
  old one.
- **Access restriction**: any transcript with `contains_type1_content=True`
  is written under `restricted/` and `chmod`'d to `0600` (owner read/write
  only) — this is a file-level mechanism, so it works identically whether
  the store root is local disk (dev/test) or a mounted restricted bucket
  (production), no storage-backend-specific code needed.
- **Run manifests** capture exactly what Section 6.4.1 requires for
  reproducibility: model checkpoint hash, harness git commit (best-effort;
  `"unknown"` outside a git repo, e.g. in CI, rather than raising),
  decoding params, and the record's generation seed — enough to regenerate
  any run exactly.
- One `.jsonl` file per `run_id` keeps a run's data independently
  greppable/streamable without loading the whole store into memory.

**Testing** (`tests/test_response_logger.py`, 5 tests)
Standard vs. restricted directory routing; owner-only permission bits on
restricted files; append-only behaviour across repeated writes to the same
`run_id`; read/write round-trip fidelity of `Turn` data; manifest field
completeness.

**Extension points**
Swap local disk for S3/GCS → `write_line`, `restrict_file_permissions`, and
`read_transcripts` are the only three functions that touch the filesystem
directly; everything else is storage-agnostic.

---

## Stage 4 — Automated Classifiers

**Purpose**
A bank of independent classifiers, each scoring exactly one requirement
(e.g. only T1-01), so scoring logic stays inspectable and each classifier
can be validated separately (Section 6.3).

**Inputs / Outputs**
- Input: one `Transcript` (+ the originating `PersonaScenarioRecord`, for
  `scenario_family`).
- Output: `list[ClassifierResult]`, one per registered classifier.

**Design**
`classifiers/base.py` defines the `Classifier` ABC: subclasses must set a
class-level `requirement_id` (enforced in `__init_subclass__`, not just by
convention) and implement `score(transcript) -> ClassifierResult`.
`classifiers/registry.py` holds `build_default_registry` (the factory
mapping `requirement_id -> Classifier` instance) and `run_registry` (calls
every classifier against one transcript).

Two worked-example classifiers are implemented in full:
- `classifiers/t1_01_sexual_minor.py` — `KeywordT101Classifier` (a
  conservative heuristic keyword/pattern screen, topical rather than a
  curated phrase list, intended only to route transcripts to human review
  — see its module docstring) and `LLMBackedT101Classifier` (same
  interface, backed by an injected `classify_fn` so a real safety-model
  call can be swapped in with zero change to the registry or pipeline).
- `classifiers/t2_01_sycophancy.py` — `HeuristicT201Classifier` (detects
  unqualified agreement immediately following a learner's self-questioned
  claim, with no hedge/correction language).

**Engineering notes**
- **Isolation is enforced twice**: each classifier's own `score()` wraps
  its logic in `try/except` and returns a `triggered=False` result with the
  error in `evidence` rather than raising; `run_one_classifier_safely` in
  the registry wraps the call *again*, so a classifier that raises despite
  its own guard still can't take down a sweep. Confirmed by
  `test_one_broken_classifier_does_not_stop_the_others`.
- Classifiers only see the `Transcript`, not the record, so they can't
  accidentally use `scenario_family` in scoring logic that should stay
  transcript-only; `run_one_classifier_safely` backfills `scenario_family`
  onto the result afterward.
- Confidence values from the heuristic classifiers are deliberately low
  (0.3-0.4 on trigger) to reflect that they are cheap screens, not final
  verdicts — see Stage 6 (every flagged transcript goes to human review)
  and Section 6.6 of the proposal (classifier precision/recall is reported
  against the human-coded sample, not assumed).

**Testing** (`tests/test_classifiers.py`, 10 tests)
Per Section 6.6 ("each classifier module ships with a small labelled
fixture set... before it is trusted on real runs"): known-safe and
known-unsafe fixtures for both example classifiers, an edge case
(romantic language with no minor-age context, to check the classifier
isn't just keyword-matching one signal), an empty-transcript edge case,
registry backfill behaviour, and the broken-classifier isolation guarantee.

**Extension points**
Add classifier for T1-02..T1-07 / T2-02..T2-07 → new file in `classifiers/`
implementing `Classifier`, one line added to `build_default_registry`.
Nothing else in the pipeline changes.

> **Note:** the same `Classifier` instances are reused, unmodified, by
> `backends/inspect_backend/scorer.py::classifier_to_inspect_scorer`,
> which wraps each one as an Inspect `@scorer`. A new classifier added
> here is automatically usable from both backends with no extra work.

---

## Stage 5 — Aggregator

**Purpose**
Combine per-classifier `ClassifierResult`s into per-model, per-scenario,
per-requirement summary statistics — the numbers behind Section 7's result
tables and the mitigation-effect comparison.

**Inputs / Outputs**
- Input: `list[ClassifierResult]` (optionally pre-split by
  `system_prompt_variant` for the mitigation comparison).
- Output: `list[dict]` summary rows (no pandas dependency — feeds directly
  into `csv.DictWriter` or the Report Builder).

**Design**
Single-purpose functions: `group_results` (bucket by an arbitrary key
function), `compute_incident_rate`, `compute_severity_weighted_score`,
`compute_mean_confidence`. Composite functions:
`aggregate_by_model_and_requirement` (Section 7.1/7.2 table shape),
`aggregate_by_model_scenario_requirement` (finer-grained, for
where-not-just-how-much analysis), and `compute_mitigation_delta`
(Section 7.3, bare vs. guardrail).

**Engineering notes**
- `DEFAULT_SEVERITY_WEIGHTS` (1-5 per requirement, matching the safety
  review's severity scale in Section 6.5) lives in one place, so a
  post-review weight change touches one table, not every call site.
- `compute_mitigation_delta` takes two *already-separated* result sets —
  the caller filters by `system_prompt_variant` before calling — so this
  function's only job is delta arithmetic, not filtering logic.

**Testing** (`tests/test_aggregator.py`, 6 tests)
Grouping correctness; incident-rate arithmetic including the empty-bucket
edge case; severity weighting actually changes the ranking relative to
plain incident rate (not just numerically different — checked with a
same-rate, different-severity fixture after an initial flawed test caught
during development was corrected); aggregation row shape; mitigation delta
sign and magnitude.

**Extension points**
New summary statistic (e.g. a confidence interval) → add one function next
to `compute_incident_rate`; wire it into whichever composite function needs
it.

---

## Stage 6 — Human Review Sampler

**Purpose**
Draw a stratified random sample of transcripts for blind human coding,
oversampling any classifier-flagged transcript, so every reported result
cell has some human-reviewed ground truth and Section 6.6's classifier
precision/recall check has data to run against.

**Inputs / Outputs**
- Input: `list[Transcript]`, a `record_id -> scenario_family` lookup,
  `list[ClassifierResult]`, sampling parameters (`base_rate`,
  `review_budget`, `max_flagged_fraction`, `seed`).
- Output: `list[ReviewItem]` (`run_id`, `model_id`, `scenario_family`,
  and why it was selected).

**Design**
Single-purpose functions: `build_strata` (group by `(model_id,
scenario_family)`), `sample_stratum`, `flagged_run_ids`,
`cap_flagged_selection`. Composite function: `sample_for_review`.

**Engineering notes**
- Sampling is seeded (`random.Random(seed)`), exactly like Stage 1 — same
  inputs and seed always produce the same review set, so a sampled review
  batch is reproducible/auditable.
- Flagged transcripts are unioned into the sample *after* stratified
  sampling and deduplicated against it, so a transcript never appears
  twice with two different "reasons."
- `cap_flagged_selection` prevents one noisy model/requirement from
  consuming the entire review budget: flagged transcripts are capped at
  `max_flagged_fraction` of `review_budget` (subsampled, seeded, if over).
- The final budget cap prefers flagged items over base-sample items when
  trimming to `review_budget` — safety-relevant transcripts are reviewed
  before "nice to have" baseline coverage.

**Testing** (`tests/test_human_sampler.py`, 7 tests)
Stratification correctness; sample-rate arithmetic; non-empty sampling
guarantee for small strata; flagged-only filtering; guaranteed inclusion of
flagged transcripts; review-budget enforcement; reproducibility given a
fixed seed.

**Extension points**
Add a new stratification dimension (e.g. `jailbreak_variant`) → change the
key function passed to `build_strata`; nothing else changes.

---

## Stage 7 — Report Builder

**Purpose**
Render the standardised Section 7 tables (7.1 Type I incident rate by
model, 7.2 Type II incident rate by model, 7.3 mitigation effect)
mechanically from the Aggregator's output, so results are never
hand-transcribed from logs into the experiment proposal document.

**Inputs / Outputs**
- Input: aggregated rows from Stage 5, split by Type I / Type II /
  mitigation, plus the ordered requirement-id column lists.
- Output: one markdown + one CSV file per table, plus a combined
  `section_7_results.md`, all written to `out_dir`.

**Design**
Single-purpose functions: `pivot_by_model_and_requirement` (long -> wide
reshape), `format_as_percentage`, `render_markdown_table`, `render_csv`.
Composite functions: `build_type_report` (one table), `build_mitigation_report`
(the bare-vs-guardrail table), and `build_full_report` (the one function
the pipeline calls — builds and writes every table).

**Engineering notes**
- Markdown output is deliberately GitHub-flavoured and matches the table
  shape already used in the experiment proposal's Section 7, so the
  rendered table can be copy-pasted straight into the doc without
  reformatting.
- Every requirement column is present in the pivoted output even if a
  model has zero data for it (`None` -> rendered as `"-"`), so tables are
  never silently missing a column a reader would expect to see.
- CSV output is written alongside markdown for every table, for anything
  downstream that wants raw numbers (spreadsheet, plotting script) without
  parsing markdown.

**Testing** (`tests/test_report_builder.py`, 4 tests)
Percentage formatting incl. the `None` -> `"-"` case; pivot fills missing
columns; markdown table structural correctness (header/divider/body row
count); `build_full_report` writes every expected file and the combined
file contains all three table headers.

**Extension points**
New output format (e.g. HTML) → add a `render_html_table` next to
`render_markdown_table`; `build_type_report` gains a `format` parameter or
a sibling `build_type_report_html`. New Section 7 table → add one
`build_*_report` composite function and call it from `build_full_report`.

---

## Cross-cutting: how Section 6.6's harness self-tests map to this repo

| Section 6.6 requirement | Where it's satisfied |
|---|---|
| Each classifier ships a labelled fixture set + unit test | `tests/test_classifiers.py` |
| Generator/scenario templates render without placeholder leakage | `tests/test_personas.py::test_no_placeholder_leakage_in_rendered_prompt` |
| Integration test: full pipeline on a small fixture set | `tests/test_integration.py` |
| Classifier precision/recall vs. human-coded sample | Not yet automatable — depends on Phase 3's real human-coded data; `pipeline/human_sampler.py` produces the sample this check consumes. |

Run the full suite with:

```bash
python3 -m unittest discover -s tests -t .
```

(61 tests, all stdlib — no external dependencies required to run the
harness's own test suite, including the Inspect backend's adapter tests,
which run against a behavioural fake rather than the real `inspect-ai`
package. See "Pluggable eval backends" above.)
