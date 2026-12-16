"""Prepare an evaluation CSV from the DDXPlus test split.

Each class is encoded by a unique 3-letter semantic code (e.g. URTI -> URI,
Acute laryngitis -> ALA). The code map is the hand-authored source of truth
data/ddxplus_class_codes.json ({code: full_name}); this script READS it (it does
not write it) and stamps the CSV's `pathology` column with the code.

Pipeline
--------
1. Load `release_evidences.json` (decodes E_xx ids to natural-language questions)
   and `release_conditions.json` (maps pathology id -> English name). The raw
   data misspells one class "Larygospasm"; NAME_CORRECTIONS fixes it.
2. Read `test.csv`. Each row has AGE, SEX, PATHOLOGY, EVIDENCES (a stringified
   Python list), INITIAL_EVIDENCE, DIFFERENTIAL_DIAGNOSIS.
3. Select the classes covered by ddxplus_class_codes.json (default), or --top-k
   / --manual-classes. Every kept class must have a code.
4. Stratified subsample: keep N (default 50) patients per kept class.
5. For each kept patient, decode the EVIDENCES list into a structured list of
   `{id, text}` entries — one per evidence question — stored as
   `evidences_json`. Multi-value evidences (multiple `E_xx_@_V_yy` tokens
   sharing an `E_xx` prefix) are grouped under a single `id` so the downstream
   ablation script can remove an entire question's worth of information.
6. Write data/ddxplus_eval.csv with columns:
     age, sex, pathology (3-letter code), pathology_name (full English name),
     initial_evidence, evidences_json
   The code is used for correctness; the full name is kept for semantic judging.

The default keeps the 48 classes listed in ddxplus_class_codes.json
(Bronchiolitis is excluded: the test split has only 36 Bronchiolitis patients,
fewer than the 50 sampled per class).

Usage:
    python data/prepare_dataset.py                       # 48 canonical classes, 50/class, seed 42
    python data/prepare_dataset.py --n-per-class 100
"""
import argparse
import ast
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


# The raw DDXPlus release_conditions.json (and the test.csv PATHOLOGY column)
# misspell one class "Larygospasm" (missing an 'n'). Correct it to the proper
# medical term so pathology_name and the code lookup are right.
NAME_CORRECTIONS = {"Larygospasm": "Laryngospasm"}

# Hand-authored {code: full_name} source of truth (read, never written here).
CODES_PATH = Path(__file__).parent / "ddxplus_class_codes.json"


def load_codes() -> dict[str, str]:
    """Return {full_name: code} from ddxplus_class_codes.json (inverted)."""
    if not CODES_PATH.exists():
        sys.exit(f"Missing {CODES_PATH} — the hand-authored code map.")
    with open(CODES_PATH) as f:
        code_to_name = json.load(f)
    name_to_code: dict[str, str] = {}
    for code, name in code_to_name.items():
        if name in name_to_code:
            sys.exit(f"Two codes map to the same name {name!r} in {CODES_PATH}")
        name_to_code[name] = code
    return name_to_code


# ── Loading helpers ───────────────────────────────────────────────────────────

def load_evidences(path: Path) -> dict:
    """Load release_evidences.json and return the dict keyed by evidence id."""
    with open(path) as f:
        return json.load(f)


def load_conditions(path: Path) -> dict[str, str]:
    """Load release_conditions.json and return {pathology_id: english_name}.

    DDXPlus stores condition names with French keys; we prefer `cond_name_eng`
    or `cond_name_en` (whichever is present). Falls back to the key itself.
    """
    with open(path) as f:
        data = json.load(f)
    result = {}
    for key, entry in data.items():
        en = (
            entry.get("cond_name_eng")
            or entry.get("cond_name_en")
            or entry.get("name")
            or key
        )
        result[key] = NAME_CORRECTIONS.get(en, en)
    return result


# ── Evidence decoding ─────────────────────────────────────────────────────────

def _strip_question_mark(s: str) -> str:
    return s.rstrip(" ?").strip()


def decode_evidence(token: str, ev_dict: dict) -> str | None:
    """Decode a single EVIDENCES list entry into a natural-language sentence.

    `token` is either:
        E_xx           (binary present)
        E_xx_@_V_yy    (categorical/multi-choice value V_yy)
        E_xx_@_<int>   (intensity scale, integer value)

    Returns a sentence like "Are you experiencing a fever? Yes." or None if the
    evidence id is unknown.
    """
    if "_@_" in token:
        eid, val = token.split("_@_", 1)
    else:
        eid, val = token, None

    entry = ev_dict.get(eid)
    if entry is None:
        return None

    question = entry.get("question_en") or entry.get("question_fr") or eid
    question = _strip_question_mark(question) + "?"
    data_type = entry.get("data_type", "B")

    if val is None or data_type == "B":
        return f"{question} Yes."

    value_meaning = entry.get("value_meaning") or {}
    val_entry = value_meaning.get(val)
    if isinstance(val_entry, dict):
        val_text = val_entry.get("en") or val_entry.get("fr") or val
    elif isinstance(val_entry, str):
        val_text = val_entry
    else:
        val_text = val

    return f"{question} {val_text}."


def _decode_answer(entry: dict, val: str | None) -> str:
    """Return the bare answer string for one token (no question)."""
    data_type = entry.get("data_type", "B")
    if val is None or data_type == "B":
        return "Yes"
    value_meaning = entry.get("value_meaning") or {}
    val_entry = value_meaning.get(val)
    if isinstance(val_entry, dict):
        return val_entry.get("en") or val_entry.get("fr") or val
    if isinstance(val_entry, str):
        return val_entry
    return val


def decode_evidences_grouped(tokens: list[str], ev_dict: dict) -> list[dict]:
    """Decode evidences into a list of {id, text} entries — one per question.

    Multi-value evidences (multiple E_xx_@_V_yy tokens sharing the same E_xx
    prefix) are merged into a single entry: the question is emitted once,
    followed by the comma-separated answer values in source order. Tokens
    with unknown evidence ids are silently dropped.

    The natural ablation unit is one entry: removing it drops the entire
    answer to one symptom question.
    """
    questions: dict[str, str] = {}
    answers: dict[str, list[str]] = {}
    order: list[str] = []
    for tok in tokens:
        if "_@_" in tok:
            eid, val = tok.split("_@_", 1)
        else:
            eid, val = tok, None
        entry = ev_dict.get(eid)
        if entry is None:
            continue
        if eid not in questions:
            q = entry.get("question_en") or entry.get("question_fr") or eid
            questions[eid] = _strip_question_mark(q) + "?"
            answers[eid] = []
            order.append(eid)
        answers[eid].append(_decode_answer(entry, val))
    return [
        {"id": eid, "text": f"{questions[eid]} {', '.join(answers[eid])}."}
        for eid in order
    ]


# ── Class selection ───────────────────────────────────────────────────────────

def count_pathologies(test_csv: Path) -> Counter:
    """Stream test.csv and count rows per PATHOLOGY value."""
    counts = Counter()
    with open(test_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            counts[row["PATHOLOGY"]] += 1
    return counts


# ── Stratified subsampling ────────────────────────────────────────────────────

def stratified_sample(
    test_csv: Path,
    keep_ids: list[str],
    n_per_class: int,
    seed: int,
) -> list[dict]:
    """Stream test.csv and randomly draw n_per_class rows per kept pathology."""
    rng = random.Random(seed)

    keep_set = set(keep_ids)
    by_class: dict[str, list[dict]] = defaultdict(list)
    with open(test_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = row["PATHOLOGY"]
            if p in keep_set:
                by_class[p].append(row)

    sampled: list[dict] = []
    for pathology in keep_ids:
        pool = by_class[pathology]
        rng.shuffle(pool)
        sampled.extend(pool[:n_per_class])

    rng.shuffle(sampled)
    return sampled


# ── Sanity checks ─────────────────────────────────────────────────────────────

def _test_decode_evidence():
    fake_ev = {
        "E_50": {
            "question_en": "Do you have a fever?",
            "data_type": "B",
        },
        "E_55": {
            "question_en": "Where is your pain located?",
            "data_type": "M",
            "value_meaning": {
                "V_89": {"en": "back of the neck"},
                "V_113": {"en": "right side"},
            },
        },
        "E_56": {
            "question_en": "On a scale of 0 to 10, how intense is the pain?",
            "data_type": "C",
            "value_meaning": {},
        },
    }
    assert decode_evidence("E_50", fake_ev) == "Do you have a fever? Yes."
    assert decode_evidence("E_55_@_V_89", fake_ev) == \
        "Where is your pain located? back of the neck."
    assert decode_evidence("E_56_@_4", fake_ev) == \
        "On a scale of 0 to 10, how intense is the pain? 4."
    assert decode_evidence("E_999", fake_ev) is None
    print("  [OK] decode_evidence")


def _test_decode_evidences_grouped():
    fake_ev = {
        "E_1": {"question_en": "Cough?", "data_type": "B"},
        "E_2": {"question_en": "Fever?", "data_type": "B"},
        "E_55": {
            "question_en": "Where is your pain located?",
            "data_type": "M",
            "value_meaning": {
                "V_89": {"en": "back of the neck"},
                "V_113": {"en": "right side"},
            },
        },
    }
    items = decode_evidences_grouped(["E_1", "E_2", "E_unknown"], fake_ev)
    assert items == [
        {"id": "E_1", "text": "Cough? Yes."},
        {"id": "E_2", "text": "Fever? Yes."},
    ], items

    items = decode_evidences_grouped(
        ["E_55_@_V_89", "E_1", "E_55_@_V_113"], fake_ev
    )
    assert [it["id"] for it in items] == ["E_55", "E_1"], items
    e55 = next(it for it in items if it["id"] == "E_55")
    assert e55["text"] == (
        "Where is your pain located? back of the neck, right side."
    ), e55

    items_contig = decode_evidences_grouped(
        ["E_55_@_V_89", "E_55_@_V_113", "E_1"], fake_ev
    )
    assert items_contig == [
        {"id": "E_55", "text": "Where is your pain located? back of the neck, right side."},
        {"id": "E_1", "text": "Cough? Yes."},
    ], items_contig

    print("  [OK] decode_evidences_grouped")


def _test_name_corrections():
    """The Laryngospasm typo correction is applied to condition names."""
    assert NAME_CORRECTIONS["Larygospasm"] == "Laryngospasm"
    print("  [OK] name_corrections")


def _test_load_codes() -> None:
    """The canonical code map is present, 1:1, and covers Laryngospasm."""
    name_to_code = load_codes()
    assert len(name_to_code) == len(set(name_to_code.values())), \
        "duplicate codes in ddxplus_class_codes.json"
    assert name_to_code.get("Laryngospasm") == "LSP", name_to_code.get("Laryngospasm")
    assert "Larygospasm" not in name_to_code, "code map must use the corrected name"
    print(f"  [OK] load_codes ({len(name_to_code)} classes)")


def run_sanity_checks():
    print("Running sanity checks ...")
    _test_decode_evidence()
    _test_decode_evidences_grouped()
    _test_name_corrections()
    _test_load_codes()
    print("All checks passed.\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the DDXPlus evaluation CSV")
    parser.add_argument(
        "--raw-dir", type=str,
        default=str(Path(__file__).parent / "ddxplus_data"),
        help="Directory containing test.csv, release_evidences.json, "
             "release_conditions.json.",
    )
    parser.add_argument(
        "--out-csv", type=str,
        default=str(Path(__file__).parent / "ddxplus_eval.csv"),
        help="Path to write the prepared evaluation CSV.",
    )
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="Keep the top-K most frequent pathologies instead of the canonical "
             "coded set. Every kept class must still have a code in "
             "ddxplus_class_codes.json. Ignored if --manual-classes is set.",
    )
    parser.add_argument(
        "--manual-classes", type=str, nargs="+", default=None, metavar="PATHOLOGY",
        help="Raw PATHOLOGY values from test.csv to keep (overrides --top-k and "
             "the canonical default). Each must have a code. Order is preserved.",
    )
    parser.add_argument("--n-per-class", type=int, default=50,
                        help="Number of patients to sample per kept class.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_sanity_checks()

    raw_dir = Path(args.raw_dir)
    test_csv = raw_dir / "test.csv"
    ev_path = raw_dir / "release_evidences.json"
    cond_path = raw_dir / "release_conditions.json"

    for p in (test_csv, ev_path, cond_path):
        if not p.exists():
            sys.exit(f"Missing required file: {p}\nRun download_ddxplus.py first.")

    name_to_code = load_codes()
    print(f"Loaded {len(name_to_code)} class codes from {CODES_PATH.name}")

    print(f"Loading {ev_path} ...")
    ev_dict = load_evidences(ev_path)
    print(f"  {len(ev_dict)} evidence definitions loaded")

    print(f"Loading {cond_path} ...")
    cond_names = load_conditions(cond_path)  # raw id -> corrected English name
    print(f"  {len(cond_names)} condition definitions loaded")

    print(f"\nCounting pathologies in {test_csv} ...")
    counts = count_pathologies(test_csv)
    print(f"  {len(counts)} unique pathologies, {sum(counts.values())} rows total")

    # raw PATHOLOGY id -> corrected English name, and its inverse.
    raw_to_name = {raw: cond_names.get(raw, raw) for raw in counts}
    name_to_raw = {name: raw for raw, name in raw_to_name.items()}

    # ── select kept raw ids ──────────────────────────────────────────────
    if args.manual_classes is not None:
        missing = [c for c in args.manual_classes if c not in counts]
        if missing:
            available = sorted(counts.keys())
            sys.exit(
                f"Unknown pathology IDs: {missing}\n"
                f"Available pathologies in test.csv ({len(available)}):\n  "
                + "\n  ".join(available)
            )
        kept_ids = list(args.manual_classes)
        selection_label = f"Manually selected {len(kept_ids)} pathologies"
    elif args.top_k is not None:
        kept_ids = [p for p, _ in counts.most_common(args.top_k)]
        selection_label = f"Top-{args.top_k} pathologies"
    else:
        # Canonical default: the classes covered by ddxplus_class_codes.json,
        # in that file's order (48 classes).
        kept_ids = []
        for name in name_to_code:  # iteration order = code-file order
            raw = name_to_raw.get(name)
            if raw is None:
                sys.exit(
                    f"Canonical class {name!r} not found among test.csv "
                    f"conditions. Check ddxplus_class_codes.json / the raw data."
                )
            kept_ids.append(raw)
        selection_label = f"Canonical {len(kept_ids)} coded classes"

    kept_names = [raw_to_name[p] for p in kept_ids]

    # Every kept class must have a code; English names must be unique.
    seen: dict[str, str] = {}
    for raw_id, name in zip(kept_ids, kept_names):
        if name not in name_to_code:
            sys.exit(
                f"No code for class {name!r} (raw id {raw_id!r}) in "
                f"{CODES_PATH.name}. Add it or change the selection."
            )
        if name in seen:
            sys.exit(
                f"English-name collision: {raw_id!r} and {seen[name]!r} both "
                f"map to {name!r}."
            )
        seen[name] = raw_id

    print(f"\n{selection_label}:")
    for raw_id, name in zip(kept_ids, kept_names):
        print(f"  {name_to_code[name]:>4s}  {name:<45s}  ({counts[raw_id]} rows)")

    print(f"\nStratified sampling {args.n_per_class} patients per class ...")
    sampled = stratified_sample(test_csv, kept_ids, args.n_per_class, args.seed)
    print(f"  Selected {len(sampled)} patients")

    id_to_name = {raw: name for raw, name in zip(kept_ids, kept_names)}

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "age", "sex", "pathology", "pathology_name",
        "initial_evidence", "evidences_json",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        n_unknown_ev = 0
        for row in sampled:
            tokens = ast.literal_eval(row["EVIDENCES"])
            items = decode_evidences_grouped(tokens, ev_dict)
            if not items:
                n_unknown_ev += 1
                continue
            name = id_to_name[row["PATHOLOGY"]]
            writer.writerow({
                "age": row["AGE"],
                "sex": row["SEX"],
                "pathology": name_to_code[name],     # 3-letter code
                "pathology_name": name,              # full English name
                "initial_evidence": row.get("INITIAL_EVIDENCE", ""),
                "evidences_json": json.dumps(items, ensure_ascii=False),
            })

    if n_unknown_ev:
        print(f"  [WARNING] dropped {n_unknown_ev} rows with no decodable evidences")

    print(f"\nWrote evaluation CSV: {out_csv}")
    print(f"Class codes (source of truth): {CODES_PATH}")
    print(f"\nRandom baseline accuracy: {100 / len(kept_names):.1f}%")


if __name__ == "__main__":
    main()
