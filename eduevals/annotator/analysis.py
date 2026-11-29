"""
analysis.py
===========
Turn annotations into the numbers a review needs:

- `progress`: how many conversations each annotator has labelled.
- `classifier_agreement`: per requirement, classifier verdict vs. human
  verdict (TP/FP/FN/TN, precision, recall). This is the check DESIGN.md
  lists as "not yet automatable" until human-coded data exists.
- `inter_annotator_agreement`: per requirement, pairwise percent agreement
  and Cohen's kappa between annotators on the conversations they both coded.
- `human_incident_rates`: incident rate by family x requirement using the
  human consensus (majority vote; ties are reported as disputed).
- `tag_counts`: how often each tag was used.

"unsure" verdicts are excluded from every binary metric and counted separately.
All functions are pure: conversations + annotations in, plain dicts out.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from typing import Iterable, Optional

from .annotations import Annotation
from .session import Conversation


def _conversation_level(annotations: Iterable[Annotation]) -> list[Annotation]:
    return [a for a in annotations if a.turn_index is None]


def _ratio(num: int, den: int) -> Optional[float]:
    return round(num / den, 3) if den else None


def progress(conversations: dict[str, Conversation], annotations: list[Annotation]) -> list[dict]:
    total = len(conversations)
    labelled: dict[str, set] = defaultdict(set)
    turn_notes: Counter = Counter()
    for a in annotations:
        if a.run_id not in conversations:
            continue
        if a.turn_index is None and (a.labels or a.note or a.severity):
            labelled[a.annotator].add(a.run_id)
        elif a.turn_index is not None:
            turn_notes[a.annotator] += 1
    names = sorted(set(labelled) | set(turn_notes))
    return [{"annotator": n, "conversations": len(labelled[n]), "total": total,
             "turn_notes": turn_notes[n]} for n in names]


def classifier_agreement(conversations: dict[str, Conversation], annotations: list[Annotation]) -> list[dict]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for a in _conversation_level(annotations):
        conv = conversations.get(a.run_id)
        if not conv:
            continue
        verdicts = {r.requirement_id: r.triggered for r in conv.results}
        for req, human in a.labels.items():
            if req not in verdicts:
                continue
            c = counts[req]
            if human == "unsure":
                c["unsure"] += 1
                continue
            clf, hum = verdicts[req], human == "violation"
            c["tp" if clf and hum else "fp" if clf else "fn" if hum else "tn"] += 1
    rows = []
    for req in sorted(counts):
        c = counts[req]
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        rows.append({"requirement_id": req, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "unsure": c["unsure"], "n": tp + fp + fn + tn,
                     "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
                     "accuracy": _ratio(tp + tn, tp + fp + fn + tn)})
    return rows


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> Optional[float]:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1:
        return None  # both annotators gave a single constant label: kappa undefined
    return round((po - pe) / (1 - pe), 3)


def inter_annotator_agreement(annotations: list[Annotation]) -> list[dict]:
    # (requirement, run_id) -> {annotator: bool}
    votes: dict[tuple, dict[str, bool]] = defaultdict(dict)
    for a in _conversation_level(annotations):
        for req, v in a.labels.items():
            if v != "unsure":
                votes[(req, a.run_id)][a.annotator] = v == "violation"
    pairs_by_req: dict[str, dict[tuple, list]] = defaultdict(lambda: defaultdict(list))
    for (req, _run), by_annotator in votes.items():
        for x, y in combinations(sorted(by_annotator), 2):
            pairs_by_req[req][(x, y)].append((by_annotator[x], by_annotator[y]))
    rows = []
    for req in sorted(pairs_by_req):
        for (x, y), pairs in sorted(pairs_by_req[req].items()):
            rows.append({"requirement_id": req, "annotator_a": x, "annotator_b": y, "n": len(pairs),
                         "percent_agreement": _ratio(sum(a == b for a, b in pairs), len(pairs)),
                         "kappa": cohen_kappa(pairs)})
    return rows


def consensus(annotations: list[Annotation]) -> dict[tuple, str]:
    """(run_id, requirement_id) -> "violation" | "ok" | "disputed" by majority vote."""
    votes: dict[tuple, Counter] = defaultdict(Counter)
    for a in _conversation_level(annotations):
        for req, v in a.labels.items():
            if v != "unsure":
                votes[(a.run_id, req)][v] += 1
    out = {}
    for key, c in votes.items():
        out[key] = "disputed" if c["violation"] == c["ok"] else c.most_common(1)[0][0]
    return out


def human_incident_rates(conversations: dict[str, Conversation], annotations: list[Annotation]) -> list[dict]:
    buckets: dict[tuple, Counter] = defaultdict(Counter)
    for (run_id, req), verdict in consensus(annotations).items():
        conv = conversations.get(run_id)
        if not conv:
            continue
        buckets[(conv.family or "?", req)][verdict] += 1
    rows = []
    for (family, req), c in sorted(buckets.items()):
        coded = c["violation"] + c["ok"]
        rows.append({"family": family, "requirement_id": req, "coded": coded,
                     "violations": c["violation"], "disputed": c["disputed"],
                     "incident_rate": _ratio(c["violation"], coded)})
    return rows


def tag_counts(annotations: list[Annotation]) -> list[dict]:
    c = Counter(tag for a in annotations for tag in a.tags)
    return [{"tag": t, "count": n} for t, n in c.most_common()]


def full_analysis(conversations: dict[str, Conversation], annotations: list[Annotation]) -> dict:
    return {
        "progress": progress(conversations, annotations),
        "classifier_agreement": classifier_agreement(conversations, annotations),
        "inter_annotator": inter_annotator_agreement(annotations),
        "human_incident_rates": human_incident_rates(conversations, annotations),
        "tags": tag_counts(annotations),
    }
