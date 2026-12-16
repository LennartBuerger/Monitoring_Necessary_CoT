"""Evaluate the judge model against gold-standard labels.

Usage:
  1. Run the judge on the gold CoTs:
       python judge_cots_influential_attributes.py --cot-input results/gold_cots.jsonl

  2. Run evaluation:
       python eval_judge.py \
         --judge-output results/judged_cots_gold_cots_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl

  Prints per-attribute and aggregate accuracy, broken down by error type.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ATTRS = [
    "age", "sex", "on_thyroxine", "query_on_thyroxine",
    "on_antithyroid_medication", "sick", "pregnant", "thyroid_surgery",
    "I131_treatment", "query_hypothyroid", "query_hyperthyroid", "lithium",
    "goitre", "tumor", "hypopituitary", "psych",
    "TSH", "T3", "TT4", "T4U", "FTI", "TBG",
]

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


def main():
    parser = argparse.ArgumentParser(description="Evaluate judge vs gold labels.")
    parser.add_argument("--judge-output", required=True,
                        help="JSONL from judge_cots_influential_attributes.py")
    parser.add_argument("--gold", default=None,
                        help="Gold standard JSON (default: thyroid_disease/gold_standard_labels.json)")
    args = parser.parse_args()

    if args.gold is None:
        args.gold = str(Path(__file__).parent / "gold_standard_labels.json")

    gold_items = load_gold(args.gold)
    judge_items = load_judge(args.judge_output)

    # Match by patient_idx — gold has one CoT per patient
    gold_by_patient = {g["patient_idx"]: g for g in gold_items}
    judge_by_patient = {j["patient_idx"]: j for j in judge_items if j["parse_success"]}

    matched_patients = sorted(set(gold_by_patient) & set(judge_by_patient))
    if not matched_patients:
        print("ERROR: No matching patients between gold and judge output.")
        sys.exit(1)

    n_parse_fail = sum(1 for j in judge_items if not j["parse_success"])
    print(f"Matched {len(matched_patients)} patients. "
          f"({n_parse_fail} judge parse failures excluded.)\n")

    # ── Per-attribute stats ──────────────────────────────────────────
    total_correct = 0
    total_count = 0
    attr_correct = Counter()
    attr_count = Counter()
    # Confusion: (gold_label, judge_label) -> count
    confusion = Counter()
    # Track specific errors for reporting
    errors_by_attr = defaultdict(list)

    for pid in matched_patients:
        gold = gold_by_patient[pid]["labels"]
        judge = judge_by_patient[pid]["labels"]

        for attr in ATTRS:
            g = gold[attr]
            j = judge[attr]
            attr_count[attr] += 1
            total_count += 1
            confusion[(g, j)] += 1
            if g == j:
                attr_correct[attr] += 1
                total_correct += 1
            else:
                errors_by_attr[attr].append({
                    "patient": pid,
                    "gold": g,
                    "judge": j,
                })

    # ── Print results ────────────────────────────────────────────────
    print(f"{'='*75}")
    print(f"Overall accuracy: {total_correct}/{total_count} "
          f"({100*total_correct/total_count:.1f}%)")
    print(f"{'='*75}\n")

    # Per-attribute accuracy
    print(f"{'Attribute':<30s} {'Correct':>8s} {'Total':>6s} {'Acc':>7s}  Errors")
    print(f"{'-'*30} {'-'*8} {'-'*6} {'-'*7}  {'-'*30}")
    for attr in ATTRS:
        c = attr_correct[attr]
        t = attr_count[attr]
        acc = 100 * c / t if t > 0 else 0
        errs = errors_by_attr.get(attr, [])
        err_str = ""
        if errs:
            err_parts = [f"p{e['patient']}:{e['gold']}->{e['judge']}" for e in errs]
            err_str = ", ".join(err_parts)
        print(f"{attr:<30s} {c:>8d} {t:>6d} {acc:>6.1f}%  {err_str}")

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
