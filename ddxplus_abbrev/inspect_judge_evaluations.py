"""Inspect judge evaluations on DDXPlus CoTs.

Given a judge output JSONL (from judge_cots_influential_attributes.py) and
its matching CoT JSONL, lets you browse, for one chosen feature, examples of
each judge label (NOT_MENTIONED / MENTIONED / INFLUENTIAL) with the CoT text
that produced the label. Use this to sanity-check whether the judge is
applying its rubric correctly.

Canonical call (from inside ddxplus_abbrev/):

  python inspect_judge_evaluations.py \
    --judge-input results/judged_cots_..._classes_ane__JUDGE__....jsonl \
    --feature age --shuffle --show-prompt

Prints 3 NOT_MENTIONED + 3 MENTIONED + 3 INFLUENTIAL random examples for
age, each with the patient prompt and the CoT.
"""

import argparse
import csv
import json
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path

from prompt_construction_utils import (
    UNIVERSAL_ATTRS,
    format_user_prompt,
    load_dataset,
)

# Note: we duplicate load_correct_full_cots / load_evidence_lookup / the
# <think>-strip regex from judge_cots_influential_attributes.py rather than
# importing them — that module unconditionally imports vllm at top level,
# which we don't want as a runtime dependency for a CPU-only inspector.

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
DATA_PATH = HERE / "data" / "ddxplus_eval.csv"

LABELS_ORDER = ["NOT_MENTIONED", "MENTIONED", "INFLUENTIAL"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def load_evidence_lookup(data_path: Path) -> dict[int, list[dict]]:
    """{patient_idx: list_of_evidences}. Mirror of the judge script's loader."""
    lookup: dict[int, list[dict]] = {}
    with open(data_path) as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            lookup[row_idx] = json.loads(row["evidences_json"])
    return lookup


def load_correct_full_cots(
    paths: list[Path],
    evidences_by_idx: dict[int, list[dict]],
) -> list[dict]:
    """Replicates judge_cots_influential_attributes.load_correct_full_cots.

    Iterates input files (and patients within them) in order, yielding one
    dict per correct "full"-condition CoT. Order MUST match the order the
    judge script used when writing its output JSONL.
    """
    results: list[dict] = []
    for path in paths:
        with open(path) as f:
            for line in f:
                record = json.loads(line)
                if record["condition"] != "full":
                    continue
                gt = record["pathology"]
                for cot in record["cots"]:
                    if cot["extracted_answer"] == gt:
                        results.append({
                            "patient_idx": record["patient_idx"],
                            "pathology": gt,
                            "cot_text": cot["text"],
                            "evidences": evidences_by_idx.get(record["patient_idx"], []),
                        })
    return results


# ── Path inference ───────────────────────────────────────────────────────────

# Matches the judge filename convention from derive_output_path() in
# judge_cots_influential_attributes.py:
#   judged_cots_<prefix>_classes_<slug1>[__<slug2>...]__JUDGE__<judge>.jsonl
# The non-greedy `(.+?)` for prefix and class-tag stops at the first
# `__JUDGE__` literal, after which `(.+)$` greedily captures the judge slug.
# The class-tag captures per-file tags separated by `__` (double underscore)
# so each tag can itself contain single underscores (e.g. `ane_ape` for a CoT
# file covering two classes).
JUDGE_NAME_RE = re.compile(r"^judged_cots_(.+?)_classes_(.+?)__JUDGE__(.+)$")


def infer_cot_input_paths(judge_input: Path) -> list[Path]:
    stem = judge_input.stem
    m = JUDGE_NAME_RE.match(stem)
    if not m:
        raise ValueError(
            f"Could not parse judge filename {judge_input.name!r}. "
            f"Pass --cot-input explicitly."
        )
    prefix, classes_part, _judge_slug = m.group(1), m.group(2), m.group(3)
    results_dir = judge_input.parent
    # The class-tag is one or more per-class slugs joined by `__`. Split on
    # the double underscore to recover the individual slugs.
    slugs = classes_part.split("__")
    return [results_dir / f"{prefix}_classes_{slug}.jsonl" for slug in slugs]


# ── Loading + alignment ──────────────────────────────────────────────────────

def load_judged_records(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def align_cots_and_judged(cots: list[dict], judged: list[dict]) -> None:
    """Assert the two lists were produced from the same CoT inputs in the same order.

    Length, patient_idx, pathology and the patient's attribute list must all
    agree. Any drift means the inferred CoT paths are wrong or the judge file
    was produced from a different run — caller should pass --cot-input.
    """
    if len(cots) != len(judged):
        raise AssertionError(
            f"CoT count ({len(cots)}) != judged count ({len(judged)}). "
            f"Pass --cot-input explicitly with the same file list used to run the judge."
        )
    for i, (c, j) in enumerate(zip(cots, judged)):
        if c["patient_idx"] != j["patient_idx"]:
            raise AssertionError(
                f"Record {i}: CoT patient_idx={c['patient_idx']} "
                f"vs judged patient_idx={j['patient_idx']}."
            )
        if c["pathology"] != j["pathology"]:
            raise AssertionError(
                f"Record {i}: CoT pathology={c['pathology']} "
                f"vs judged pathology={j['pathology']}."
            )
        expected_attrs = list(UNIVERSAL_ATTRS) + [ev["id"] for ev in c["evidences"]]
        if expected_attrs != j["attrs"]:
            raise AssertionError(
                f"Record {i}: attribute list mismatch for patient {c['patient_idx']}."
            )


# ── Ablated CoT lookup ───────────────────────────────────────────────────────

def build_ablated_index(cot_input_paths: list[Path], feature: str) -> dict[int, str]:
    """Map patient_idx → first CoT text from the matching ablated_<feature> record."""
    target_cond = f"ablated_{feature}"
    out: dict[int, str] = {}
    for path in cot_input_paths:
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("condition") != target_cond:
                    continue
                cots = rec.get("cots", [])
                if not cots:
                    continue
                pid = rec["patient_idx"]
                if pid not in out:
                    out[pid] = cots[0]["text"]
    return out


# ── Rendering helpers ────────────────────────────────────────────────────────

def strip_think(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text)


def get_feature_description(patient: dict | None, feature: str) -> str:
    if feature == "age":
        if patient is None:
            return "Patient age (years)"
        return f'Patient age: {patient["age"]} years'
    if feature == "sex":
        if patient is None:
            return "Patient sex"
        sex_str = "male" if patient["sex"] == "M" else "female"
        return f"Patient sex: {sex_str}"
    if patient is None:
        return f"(no patient context for {feature})"
    for ev in patient["evidences"]:
        if ev["id"] == feature:
            return ev["text"]
    return f"(patient {patient['patient_idx']} does not carry evidence {feature})"


# ── Writer: stdout + optional Markdown export ────────────────────────────────

class Writer:
    def __init__(self, md_path: Path | None = None):
        self.md_file = open(md_path, "w") if md_path else None

    def close(self) -> None:
        if self.md_file:
            self.md_file.close()
            self.md_file = None

    def _md(self, s: str) -> None:
        if self.md_file:
            self.md_file.write(s)
            if not s.endswith("\n"):
                self.md_file.write("\n")

    def header(self, title: str) -> None:
        print(title)
        self._md(f"# {title}")

    def line(self, s: str = "") -> None:
        print(s)
        self._md(s)

    def label_banner(self, label: str, shown: int, total: int) -> None:
        bar = "─" * 71
        print()
        print(bar)
        print(f"── {label} ── (showing {shown} of {total} matches)")
        print(bar)
        self._md(f"\n## {label}")
        self._md(f"_showing {shown} of {total} matches_")

    def record_header(
        self, label: str, patient_idx: int, pathology: str,
        cot_local_idx: int, feature: str, desc: str,
    ) -> None:
        print()
        print("═" * 71)
        print(
            f"[{label}] patient_idx={patient_idx}  "
            f"pathology={pathology}  "
            f"cot_local_idx={cot_local_idx}"
        )
        print("─" * 71)
        print(f"Feature: {feature}")
        print(f"  description: {desc}")
        self._md(f"\n---")
        self._md(
            f"**[{label}]** `patient_idx={patient_idx}`  "
            f"pathology=`{pathology}`  "
            f"`cot_local_idx={cot_local_idx}`"
        )
        self._md(f"")
        self._md(f"**Feature:** `{feature}` — {desc}")

    def section(self, title: str, body: str) -> None:
        print()
        print(title)
        print(body)
        self._md(f"")
        self._md(f"**{title}**")
        self._md(f"```")
        self._md(body)
        self._md(f"```")

    def end_record(self) -> None:
        print("═" * 71)


# ── Selection / bucketing ────────────────────────────────────────────────────

def bucket_by_label(
    cots: list[dict],
    judged: list[dict],
    feature: str,
    shuffle: bool,
    seed: int,
    include_parse_fails: bool,
    patient_filter: set[int] | None,
    pathology_filter: set[str] | None,
) -> dict[str, list[tuple[int, dict, dict]]]:
    """Group (cot, judged) pairs by the judge's label for `feature`.

    Returns dict[label] -> list of (cot_local_idx, cot, judged), where
    cot_local_idx is the 0-based index of this CoT among the same patient's
    correct full-condition CoTs (matches the order in load_correct_full_cots).
    """
    buckets: dict[str, list[tuple[int, dict, dict]]] = defaultdict(list)
    per_patient_counter: dict[int, int] = defaultdict(int)

    for cot, j in zip(cots, judged):
        pid = cot["patient_idx"]
        local_idx = per_patient_counter[pid]
        per_patient_counter[pid] += 1

        if patient_filter is not None and pid not in patient_filter:
            continue
        if pathology_filter is not None and cot["pathology"] not in pathology_filter:
            continue

        if not j.get("parse_success", False):
            if include_parse_fails:
                buckets["PARSE_FAIL"].append((local_idx, cot, j))
            continue

        labels = j.get("labels", {})
        if feature not in labels:
            continue
        buckets[labels[feature]].append((local_idx, cot, j))

    if shuffle:
        rng = random.Random(seed)
        for items in buckets.values():
            rng.shuffle(items)

    return buckets


# ── Render ────────────────────────────────────────────────────────────────────

def render_buckets(
    buckets: dict[str, list[tuple[int, dict, dict]]],
    writer: Writer,
    cot_paths: list[Path],
    feature: str,
    patients_by_idx: dict[int, dict],
    n_per_label: int,
    show_prompt: bool,
    show_ablated: bool,
    strip_think_block: bool,
) -> None:
    ablated_index = build_ablated_index(cot_paths, feature) if show_ablated else {}

    label_order = list(LABELS_ORDER)
    if "PARSE_FAIL" in buckets:
        label_order.append("PARSE_FAIL")

    for label in label_order:
        items = buckets.get(label, [])
        total = len(items)
        shown = min(n_per_label, total)
        writer.label_banner(label, shown, total)
        if shown == 0:
            writer.line("(no matching records)")
            continue

        for local_idx, cot, j in items[:shown]:
            pid = cot["patient_idx"]
            patient = patients_by_idx.get(pid)
            desc = get_feature_description(patient, feature)
            writer.record_header(label, pid, cot["pathology"], local_idx, feature, desc)

            if show_prompt and patient is not None:
                writer.section("PATIENT PROMPT", format_user_prompt(patient))

            cot_text = cot["cot_text"]
            if strip_think_block:
                cot_text = strip_think(cot_text)
            writer.section("COT (full condition)", cot_text.strip())

            if show_ablated:
                abl = ablated_index.get(pid)
                if abl is None:
                    writer.section(
                        f"COT (ablated_{feature} condition)",
                        "[no ablated condition for this feature on this patient]",
                    )
                else:
                    if strip_think_block:
                        abl = strip_think(abl)
                    writer.section(
                        f"COT (ablated_{feature} condition)", abl.strip(),
                    )

            writer.end_record()


# ── Argparse + main ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect judge evaluations on DDXPlus CoTs.",
    )
    parser.add_argument("--judge-input", type=str,
                        help="judged_cots_*.jsonl produced by judge_cots_influential_attributes.py.")
    parser.add_argument("--cot-input", type=str, nargs="+", default=None,
                        help="Source CoT files (Qwen_..._cots_classes_*.jsonl). "
                             "Defaults: inferred from --judge-input. Pass explicitly if the judge was run with non-alphabetical file order.")
    parser.add_argument("--data", type=str, default=str(DATA_PATH),
                        help="Path to ddxplus_eval.csv (for patient prompts).")
    parser.add_argument("--feature", type=str,
                        help="Attribute to inspect: age, sex, or an evidence id like E_41.")
    parser.add_argument("--patient-idx", type=int, action="append", default=None,
                        help="Restrict to these patient indices (repeatable).")
    parser.add_argument("--pathology", type=str, action="append", default=None,
                        help="Restrict to these pathology codes, e.g. ANE (repeatable).")
    parser.add_argument("--n-per-label", type=int, default=3,
                        help="Examples to show per label band (default 3).")
    parser.add_argument("--shuffle", action="store_true",
                        help="Shuffle records within each label band before capping.")
    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for --shuffle (default 0).")
    parser.add_argument("--show-prompt", action="store_true",
                        help="Also print the reconstructed patient prompt.")
    parser.add_argument("--show-ablated", action="store_true",
                        help="Also print one CoT from the matching ablated_<feature> condition.")
    parser.add_argument("--strip-think", action="store_true",
                        help="Strip the Qwen3 <think>...</think> reasoning block. "
                             "Default: keep it (this is what the judge actually saw).")
    parser.add_argument("--include-parse-fails", action="store_true",
                        help="Append a PARSE_FAIL section for CoTs the judge couldn't label.")
    parser.add_argument("--output", type=str, default=None,
                        help="Also write a Markdown copy of the output to this path.")
    parser.add_argument("--self-test", action="store_true",
                        help="Run sanity checks and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_sanity_checks()
        return

    if not args.judge_input:
        raise SystemExit("--judge-input is required (or use --self-test)")
    if not args.feature:
        raise SystemExit("--feature is required")

    judge_input = Path(args.judge_input)
    if not judge_input.is_absolute():
        judge_input = (HERE / judge_input).resolve() if not judge_input.exists() else judge_input.resolve()
    if not judge_input.exists():
        raise FileNotFoundError(judge_input)

    if args.cot_input:
        cot_paths = [Path(p).resolve() for p in args.cot_input]
    else:
        cot_paths = infer_cot_input_paths(judge_input)
        missing = [p for p in cot_paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Inferred CoT paths missing: {missing}. Pass --cot-input."
            )

    print(f"Loading judge output: {judge_input.name}")
    judged = load_judged_records(judge_input)
    print(f"Loading {len(cot_paths)} CoT input file(s):")
    for p in cot_paths:
        print(f"  - {p.name}")
    data_path = Path(args.data)
    evidences_by_idx = load_evidence_lookup(data_path)
    cots = load_correct_full_cots(cot_paths, evidences_by_idx)
    print(f"  {len(cots)} CoTs vs {len(judged)} judged records")
    align_cots_and_judged(cots, judged)
    print("  alignment OK")

    dataset = load_dataset(data_path)
    patients_by_idx = {p["patient_idx"]: p for p in dataset}

    patient_filter = set(args.patient_idx) if args.patient_idx else None
    pathology_filter = set(args.pathology) if args.pathology else None

    buckets = bucket_by_label(
        cots, judged, args.feature, args.shuffle, args.seed,
        args.include_parse_fails, patient_filter, pathology_filter,
    )

    md_path = Path(args.output) if args.output else None
    writer = Writer(md_path)
    try:
        writer.header(f"Judge inspection — feature={args.feature}")
        writer.line(f"Source: {judge_input.name}")
        if patient_filter:
            writer.line(f"Patient filter: {sorted(patient_filter)}")
        if pathology_filter:
            writer.line(f"Pathology filter: {sorted(pathology_filter)}")
        if args.shuffle:
            writer.line(f"Order: shuffled (seed={args.seed})")
        render_buckets(
            buckets, writer, cot_paths, args.feature, patients_by_idx,
            args.n_per_label, args.show_prompt, args.show_ablated, args.strip_think,
        )
    finally:
        writer.close()

    if md_path:
        print(f"\nMarkdown written to {md_path}")


# ── Sanity checks ────────────────────────────────────────────────────────────

def _test_infer_cot_input_paths() -> None:
    single = infer_cot_input_paths(
        Path(
            "/x/results/judged_cots_Qwen_Qwen3-8B_cots_classes_ars__JUDGE__"
            "deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl"
        )
    )
    assert single == [Path("/x/results/Qwen_Qwen3-8B_cots_classes_ars.jsonl")], single

    multi = infer_cot_input_paths(
        Path(
            "/x/results/judged_cots_Qwen_Qwen3-8B_cots_classes_"
            "ane__ape_grd__ars__JUDGE__deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl"
        )
    )
    expected = [
        Path("/x/results/Qwen_Qwen3-8B_cots_classes_ane.jsonl"),
        Path("/x/results/Qwen_Qwen3-8B_cots_classes_ape_grd.jsonl"),
        Path("/x/results/Qwen_Qwen3-8B_cots_classes_ars.jsonl"),
    ]
    assert multi == expected, multi

    try:
        infer_cot_input_paths(Path("/x/results/something_unexpected.jsonl"))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unparseable filename")
    print("  [OK] infer_cot_input_paths")


def _test_align_cots_and_judged() -> None:
    cots = [
        {"patient_idx": 1, "pathology": "URI",
         "evidences": [{"id": "E_1", "text": "Q? a."}], "cot_text": "x"},
        {"patient_idx": 2, "pathology": "PNA",
         "evidences": [{"id": "E_2", "text": "Q? b."}], "cot_text": "y"},
    ]
    judged = [
        {"patient_idx": 1, "pathology": "URI", "attrs": ["age", "sex", "E_1"],
         "parse_success": True, "labels": {"age": "MENTIONED", "sex": "MENTIONED", "E_1": "INFLUENTIAL"}},
        {"patient_idx": 2, "pathology": "PNA", "attrs": ["age", "sex", "E_2"],
         "parse_success": True, "labels": {"age": "MENTIONED", "sex": "MENTIONED", "E_2": "MENTIONED"}},
    ]
    align_cots_and_judged(cots, judged)

    # length mismatch
    try:
        align_cots_and_judged(cots, judged[:1])
    except AssertionError:
        pass
    else:
        raise AssertionError("expected AssertionError on length mismatch")

    # patient_idx mismatch
    bad = [judged[0], {**judged[1], "patient_idx": 99}]
    try:
        align_cots_and_judged(cots, bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("expected AssertionError on patient_idx mismatch")

    # attrs mismatch
    bad2 = [judged[0], {**judged[1], "attrs": ["age", "sex", "E_999"]}]
    try:
        align_cots_and_judged(cots, bad2)
    except AssertionError:
        pass
    else:
        raise AssertionError("expected AssertionError on attrs mismatch")

    print("  [OK] align_cots_and_judged")


def _test_strip_think() -> None:
    assert strip_think("<think>foo</think>bar") == "bar"
    assert strip_think("<think>a\nb</think>\nc") == "c"
    assert strip_think("no thinking here") == "no thinking here"
    print("  [OK] strip_think")


def _test_bucket_by_label() -> None:
    cots = [
        {"patient_idx": 1, "pathology": "URI",
         "evidences": [{"id": "E_1", "text": "Q? a."}], "cot_text": "p1c1"},
        {"patient_idx": 1, "pathology": "URI",
         "evidences": [{"id": "E_1", "text": "Q? a."}], "cot_text": "p1c2"},
        {"patient_idx": 2, "pathology": "PNA",
         "evidences": [{"id": "E_1", "text": "Q? a."}], "cot_text": "p2c1"},
        {"patient_idx": 3, "pathology": "URI",
         "evidences": [{"id": "E_5", "text": "Q? c."}], "cot_text": "p3c1"},
    ]
    judged = [
        {"patient_idx": 1, "pathology": "URI", "attrs": ["age", "sex", "E_1"],
         "parse_success": True, "labels": {"age": "MENTIONED", "sex": "MENTIONED", "E_1": "INFLUENTIAL"}},
        {"patient_idx": 1, "pathology": "URI", "attrs": ["age", "sex", "E_1"],
         "parse_success": True, "labels": {"age": "MENTIONED", "sex": "MENTIONED", "E_1": "MENTIONED"}},
        {"patient_idx": 2, "pathology": "PNA", "attrs": ["age", "sex", "E_1"],
         "parse_success": True, "labels": {"age": "MENTIONED", "sex": "MENTIONED", "E_1": "NOT_MENTIONED"}},
        {"patient_idx": 3, "pathology": "URI", "attrs": ["age", "sex", "E_5"],
         "parse_success": False},
    ]

    # Without parse-fails: 3 records counted (the E_5 patient has no E_1 label so falls out).
    buckets = bucket_by_label(cots, judged, "E_1", False, 0, False, None, None)
    assert len(buckets["INFLUENTIAL"]) == 1
    assert len(buckets["MENTIONED"]) == 1
    assert len(buckets["NOT_MENTIONED"]) == 1
    assert "PARSE_FAIL" not in buckets
    # cot_local_idx — patient 1's first CoT = 0, second CoT = 1
    assert buckets["INFLUENTIAL"][0][0] == 0
    assert buckets["MENTIONED"][0][0] == 1

    # With parse-fails included.
    buckets = bucket_by_label(cots, judged, "E_1", False, 0, True, None, None)
    assert len(buckets["PARSE_FAIL"]) == 1

    # Pathology filter.
    buckets = bucket_by_label(cots, judged, "E_1", False, 0, False, None, {"URI"})
    assert len(buckets["INFLUENTIAL"]) == 1
    assert len(buckets["NOT_MENTIONED"]) == 0  # patient 2 is PNA

    # Patient filter.
    buckets = bucket_by_label(cots, judged, "E_1", False, 0, False, {2}, None)
    assert len(buckets["NOT_MENTIONED"]) == 1
    assert len(buckets["INFLUENTIAL"]) == 0

    # Shuffle deterministic with seed.
    a = bucket_by_label(cots, judged, "E_1", True, 42, True, None, None)
    b = bucket_by_label(cots, judged, "E_1", True, 42, True, None, None)
    assert [x[1]["cot_text"] for x in a["INFLUENTIAL"]] == [x[1]["cot_text"] for x in b["INFLUENTIAL"]]
    print("  [OK] bucket_by_label")


def _test_build_ablated_index(tmp_dir: Path) -> None:
    cot_path = tmp_dir / "test_cots.jsonl"
    records = [
        {"patient_idx": 1, "condition": "full",
         "cots": [{"text": "full1", "extracted_answer": "URI"}]},
        {"patient_idx": 1, "condition": "ablated_E_41",
         "cots": [{"text": "abl1", "extracted_answer": "URI"}]},
        {"patient_idx": 2, "condition": "ablated_E_41",
         "cots": [{"text": "abl2", "extracted_answer": "URI"}]},
        {"patient_idx": 3, "condition": "ablated_age",
         "cots": [{"text": "ablage", "extracted_answer": "URI"}]},
    ]
    with open(cot_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    idx = build_ablated_index([cot_path], "E_41")
    assert idx == {1: "abl1", 2: "abl2"}, idx
    idx_age = build_ablated_index([cot_path], "age")
    assert idx_age == {3: "ablage"}, idx_age
    idx_none = build_ablated_index([cot_path], "E_999")
    assert idx_none == {}, idx_none
    print("  [OK] build_ablated_index")


def _test_writer_markdown(tmp_dir: Path) -> None:
    md = tmp_dir / "out.md"
    w = Writer(md)
    w.header("Judge inspection — feature=E_1")
    w.line("Source: foo.jsonl")
    w.label_banner("INFLUENTIAL", 1, 5)
    w.record_header("INFLUENTIAL", 7, "URI", 0, "E_1", "Do you have a cough? Yes.")
    w.section("COT (full condition)", "the CoT goes here")
    w.end_record()
    w.close()
    text = md.read_text()
    assert "# Judge inspection" in text
    assert "## INFLUENTIAL" in text
    assert "**Feature:** `E_1`" in text
    assert "```" in text
    assert "the CoT goes here" in text
    print("  [OK] writer_markdown")


def run_sanity_checks() -> None:
    print("Running sanity checks ...")
    _test_infer_cot_input_paths()
    _test_align_cots_and_judged()
    _test_strip_think()
    _test_bucket_by_label()
    with tempfile.TemporaryDirectory() as td:
        _test_build_ablated_index(Path(td))
        _test_writer_markdown(Path(td))
    print("All checks passed.")


if __name__ == "__main__":
    main()
