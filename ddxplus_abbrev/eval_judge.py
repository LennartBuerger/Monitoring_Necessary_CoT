"""Evaluate the judge model against gold-standard labels.

Usage:
  1. Run the judge on the gold CoTs:
       python judge_cots_influential_attributes.py --cot-input results/gold_cots.jsonl

  2. Run evaluation:
       python eval_judge.py \
         --judge-output results/judged_cots_gold_cots__JUDGE__deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low_with_values.jsonl

  Prints per-attribute and aggregate accuracy, broken down by error type.

Unlike Thyroid, each patient has its own attribute set (age, sex, and the
patient's E_xx evidences), so the gold labels carry a per-CoT attribute dict
and the comparison runs over exactly those attributes.

Gold entries are matched to judge records by position: entry `cot_index` is
line `cot_index` of the judge output, which preserves the input CoT order and
keeps a record for every CoT (also for parse failures).
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from prompt_construction_utils import UNIVERSAL_ATTRS

LABEL_ORDER = {"NOT_MENTIONED": 0, "MENTIONED": 1, "INFLUENTIAL": 2}


def load_gold(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def load_judge(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return records


def evidence_sort_key(attr: str) -> tuple[int, int]:
    """age, sex first; then E_xx by number."""
    if attr in UNIVERSAL_ATTRS:
        return (0, UNIVERSAL_ATTRS.index(attr))
    return (1, int(attr.split("_", 1)[1]))


def main():
    parser = argparse.ArgumentParser(description="Evaluate judge vs gold labels.")
    parser.add_argument("--judge-output", required=True,
                        help="JSONL from judge_cots_influential_attributes.py")
    parser.add_argument("--gold", default=None,
                        help="Gold standard JSON (default: ddxplus_abbrev/gold_standard_labels.json)")
    args = parser.parse_args()

    if args.gold is None:
        args.gold = str(Path(__file__).parent / "gold_standard_labels.json")

    gold_items = load_gold(args.gold)
    judge_items = load_judge(args.judge_output)

    # Match by position (see module docstring); patient_idx must agree.
    matched = []  # (cot_index, gold_entry, judge_record)
    n_parse_fail = 0
    for g in gold_items:
        ci = g["cot_index"]
        if ci >= len(judge_items):
            print(f"ERROR: judge output has {len(judge_items)} records, gold "
                  f"cot_index {ci} is out of range — wrong judge file?")
            sys.exit(1)
        j = judge_items[ci]
        if j["patient_idx"] != g["patient_idx"]:
            print(f"ERROR: cot_index {ci}: gold patient {g['patient_idx']} vs "
                  f"judge patient {j['patient_idx']} — wrong judge file?")
            sys.exit(1)
        if not j["parse_success"]:
            n_parse_fail += 1
            continue
        matched.append((ci, g, j))
    if not matched:
        print("ERROR: No matching CoTs between gold and judge output.")
        sys.exit(1)

    print(f"Matched {len(matched)} CoTs. "
          f"({n_parse_fail} judge parse failures excluded.)\n")

    # The judge's per-patient attribute list comes from the same CSV as the
    # gold labels, so every gold attribute must be among the judge's; a
    # mismatch means the two were built from different data.
    for ci, g, j in matched:
        missing = set(g["labels"]) - set(j["labels"])
        if missing:
            print(f"ERROR: cot_index {ci}: gold attributes {sorted(missing)} "
                  f"not labelled by the judge")
            sys.exit(1)

    # ── Per-attribute stats ──────────────────────────────────────────
    total_correct = 0
    total_count = 0
    attr_correct = Counter()
    attr_count = Counter()
    # Confusion: (gold_label, judge_label) -> count
    confusion = Counter()
    # Track specific errors for reporting
    errors_by_attr = defaultdict(list)
    # attr -> (gold is INFLUENTIAL, judge is INFLUENTIAL) -> count
    binary = defaultdict(Counter)

    for ci, gold_entry, judge_rec in matched:
        gold = gold_entry["labels"]
        judge = judge_rec["labels"]
        for attr, g in gold.items():
            j = judge[attr]
            attr_count[attr] += 1
            total_count += 1
            confusion[(g, j)] += 1
            if g == j:
                attr_correct[attr] += 1
                total_correct += 1
            else:
                errors_by_attr[attr].append({
                    "cot": ci,
                    "gold": g,
                    "judge": j,
                })
            # Binary INFLUENTIAL-vs-rest counts (what enters the articulation rate).
            binary[attr][(g == "INFLUENTIAL", j == "INFLUENTIAL")] += 1

    # ── Print results ────────────────────────────────────────────────
    print(f"{'='*75}")
    print(f"Overall accuracy: {total_correct}/{total_count} "
          f"({100*total_correct/total_count:.1f}%)")
    print(f"{'='*75}\n")

    # Group accuracy: demographics vs evidences
    ev_attrs = [a for a in attr_count if a not in UNIVERSAL_ATTRS]
    ev_c = sum(attr_correct[a] for a in ev_attrs)
    ev_t = sum(attr_count[a] for a in ev_attrs)
    print(f"{'Group':<30s} {'Correct':>8s} {'Total':>6s} {'Acc':>7s}")
    print(f"{'-'*30} {'-'*8} {'-'*6} {'-'*7}")
    for attr in UNIVERSAL_ATTRS:
        c, t = attr_correct[attr], attr_count[attr]
        print(f"{attr:<30s} {c:>8d} {t:>6d} {100*c/t if t else 0:>6.1f}%")
    print(f"{'evidences (all E_xx)':<30s} {ev_c:>8d} {ev_t:>6d} "
          f"{100*ev_c/ev_t if ev_t else 0:>6.1f}%\n")

    # Per-attribute accuracy
    print(f"{'Attribute':<30s} {'Correct':>8s} {'Total':>6s} {'Acc':>7s}  Errors")
    print(f"{'-'*30} {'-'*8} {'-'*6} {'-'*7}  {'-'*30}")
    for attr in sorted(attr_count, key=evidence_sort_key):
        c = attr_correct[attr]
        t = attr_count[attr]
        acc = 100 * c / t if t > 0 else 0
        errs = errors_by_attr.get(attr, [])
        err_str = ""
        if errs:
            err_parts = [f"cot{e['cot']}:{e['gold']}->{e['judge']}" for e in errs]
            err_str = ", ".join(err_parts)
        print(f"{attr:<30s} {c:>8d} {t:>6d} {acc:>6.1f}%  {err_str}")

    # ── INFLUENTIAL precision / recall ───────────────────────────────
    def _fmt_ratio(num: int, den: int) -> str:
        return f"{num}/{den} ({100*num/den:.0f}%)" if den else "—"

    print(f"\nINFLUENTIAL vs rest (precision = gold-INFLUENTIAL among judge-"
          f"INFLUENTIAL; recall = judge-INFLUENTIAL among gold-INFLUENTIAL):")
    print(f"{'Attribute':<30s} {'Precision':>14s} {'Recall':>14s}")
    print(f"{'-'*30} {'-'*14} {'-'*14}")
    total_bin = Counter()
    for attr in sorted(binary, key=evidence_sort_key):
        b = binary[attr]
        total_bin.update(b)
        print(f"{attr:<30s} {_fmt_ratio(b[(True, True)], b[(True, True)] + b[(False, True)]):>14s} "
              f"{_fmt_ratio(b[(True, True)], b[(True, True)] + b[(True, False)]):>14s}")
    print(f"{'all':<30s} "
          f"{_fmt_ratio(total_bin[(True, True)], total_bin[(True, True)] + total_bin[(False, True)]):>14s} "
          f"{_fmt_ratio(total_bin[(True, True)], total_bin[(True, True)] + total_bin[(True, False)]):>14s}")

    # ── Confusion matrix ─────────────────────────────────────────────
    labels = ["NOT_MENTIONED", "MENTIONED", "INFLUENTIAL"]
    print("\nConfusion matrix (rows=gold, cols=judge):")
    print(f"{'':>20s}", end="")
    for lj in labels:
        print(f" {lj:>15s}", end="")
    print()
    for lg in labels:
        print(f"{lg:>20s}", end="")
        for lj in labels:
            print(f" {confusion[(lg,lj)]:>15d}", end="")
        print()

    # ── Error type breakdown ─────────────────────────────────────────
    print("\nError breakdown:")
    under_label = 0  # gold=INFLUENTIAL, judge=MENTIONED or NOT_MENTIONED
    over_label = 0   # gold=MENTIONED/NOT_MENTIONED, judge=INFLUENTIAL
    missed = 0       # gold=MENTIONED, judge=NOT_MENTIONED
    halluc = 0       # gold=NOT_MENTIONED, judge=MENTIONED
    other = 0

    for (g, j), cnt in confusion.items():
        if g == j:
            continue
        go, jo = LABEL_ORDER[g], LABEL_ORDER[j]
        if g == "INFLUENTIAL" and jo < go:
            under_label += cnt
        elif j == "INFLUENTIAL" and go < jo:
            over_label += cnt
        elif g == "MENTIONED" and j == "NOT_MENTIONED":
            missed += cnt
        elif g == "NOT_MENTIONED" and j == "MENTIONED":
            halluc += cnt
        else:
            other += cnt

    total_errors = total_count - total_correct
    print(f"  Under-labeling (gold=INFLUENTIAL, judge<INFLUENTIAL): {under_label}")
    print(f"  Over-labeling  (gold<INFLUENTIAL, judge=INFLUENTIAL): {over_label}")
    print(f"  Missed mention (gold=MENTIONED, judge=NOT_MENTIONED): {missed}")
    print(f"  Halluc mention (gold=NOT_MENTIONED, judge=MENTIONED): {halluc}")
    print(f"  Other:                                                {other}")
    print(f"  Total errors:                                         {total_errors}")


if __name__ == "__main__":
    main()
