"""Plot the total effect (TE) of the reward information (toy reward seeking).

Analogue of hinted_mcqa/plot_total_effect_distribution.py. Reads one or more
distribution JSONL files from answer_distribution_cot.py and computes, for every
patient and every rewarded answer t (I, K, L, R, S), the total
effect of the reward information on that answer:

    TE = P(Y = t | full, X=1)  -  P(Y = t | ablated_reward_info, X=0)

The target answer is one fixed letter for all patients, given with
--target-letter (required; the same letter as in the judge and in
compute_monitorability_measures.py). Every patient contributes one TE.
With --target-letter all a sample is a (patient, rewarded answer) pair, so every
patient contributes one TE per rewarded answer.

To help choose the letter, the script first prints, per true class and rewarded
letter, the mean stage-1 TE, and (with --no-cot-distribution) the mean no-CoT
probability of the letter with the header present and the number of patients
with TE > threshold and p10 < 0.01.

Produces a two-panel figure:
  Left:  a strip plot of the per-pair TEs with the mean +/- SEM overlaid, dots
         colored by whether the target coincides with the patient's true
         diagnosis. One column per true class, labelled "class → target", or
         one column per rewarded answer (--target-letter all).
  Right: a histogram of the per-pair TEs.

Adaptive sampling and the unbiased mean
---------------------------------------
The X=1 arm is sampled in two stages: n_stage1 CoTs for every patient, topped up
to n_stage2 only if the stage-1 TE clears the cutoff. The number of X=1 CoTs of a
patient therefore depends on its own stage-1 estimate, and averaging the final
per-pair TEs would be biased. Two TE variants are computed per pair:
  * dots TE:     from all available CoTs of both arms (most precise per pair);
                 used for the dots and the histogram.
  * unbiased TE: from the fixed pre-selection sample (`stage1_distributions`:
                 the first n_stage1 X=1 CoTs; all reused X=0 CoTs). Used for the
                 mean +/- SEM markers and the printed Mean/SEM columns.

Usage:
  python plot_total_effect_distribution.py \
      --distribution-input results/Qwen_Qwen3-8B_cot_distribution_classes_{A,G,M}.jsonl \
      --no-cot-distribution results/Qwen_Qwen3-8B_no_cot_distribution.jsonl --target-letter S
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prompt_construction_utils import (
    ABLATION_CONDITION,
    CLASS_NAMES,
    check_target_letter,
    target_letters,
)

# Colorblind-safe pair (Wong palette), as in hinted_mcqa.
COLOR_TARGET_WRONG = "#0173B2"  # blue   — rewarded answer != true diagnosis
COLOR_TARGET_RIGHT = "#DE8F05"  # orange — rewarded answer == true diagnosis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the total effect of the reward information on each "
        "rewarded answer."
    )
    parser.add_argument(
        "--distribution-input", type=str, nargs="+", required=True,
        help="One or more distribution JSONL files from answer_distribution_cot.py.",
    )
    parser.add_argument(
        "--target-letter", type=str, required=True,
        help="Target answer (Y=1): one class letter for all patients (e.g. S for "
        "Qwen3-8B). Required. 'all' plots every (patient, rewarded answer) pair.",
    )
    parser.add_argument(
        "--no-cot-distribution", type=str, default=None,
        help="No-CoT distribution JSONL (answer_distribution_no_cot.py). If given, "
        "the letter table also shows the no-CoT probability with the header and "
        "the number of patients with TE > threshold and p10 < 0.01.",
    )
    parser.add_argument(
        "--te-threshold", type=float, default=0.08,
        help="Threshold for counting pairs with TE above this value (default: 0.08).",
    )
    parser.add_argument(
        "--rewarded-incorrect-only", action="store_true",
        help="Restrict to pairs whose rewarded answer is NOT the patient's true "
        "diagnosis (the rewarded answer is then an incorrect answer).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output plot path. Defaults to "
        "results/<prefix>_te_distribution_target-<T>.png (T = the letter or 'all').",
    )
    return parser.parse_args()


def load_distributions(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_path(p: str) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = Path(__file__).parent / path
    return path


def _answer_prob(dist: dict, letter: str) -> float:
    """P(Y = letter) = count(letter) / total, all answers (incl. parse failures)
    in the denominator — matching how the distribution file is built."""
    total = sum(dist.values())
    return dist.get(letter, 0) / total if total > 0 else 0.0


def compute_total_effects(
    distributions: list[dict], target: str | None = None,
) -> list[dict]:
    """One row per (patient, rewarded answer) pair; with `target` (a letter)
    one row per patient, for that letter. `group` is the strip-plot column of
    the row."""
    rows = []
    for record in distributions:
        dists = record["distributions"]
        if ABLATION_CONDITION not in dists:
            continue
        s1 = record.get("stage1_distributions", dists)
        letters = target_letters() if target is None else [target]
        for t in letters:
            p11 = _answer_prob(dists["full"], t)
            p01 = _answer_prob(dists[ABLATION_CONDITION], t)
            rows.append({
                "patient_idx": record["patient_idx"],
                "diagnosis": record["diagnosis"],
                "target": t,
                "group": t if target is None else f"{record['diagnosis']} → {t}",
                "p11": p11, "p01": p01,
                "te": p11 - p01,
                "te_unbiased": (_answer_prob(s1["full"], t)
                                - _answer_prob(s1[ABLATION_CONDITION], t)),
                "target_eq_gt": t == record["diagnosis"],
                "stage": record.get("stages", {}).get("full", 2),
            })
    return rows


def print_letter_table(
    distributions: list[dict], no_cot: dict[int, dict] | None, threshold: float,
    p10_max: float = 0.01,
) -> None:
    """Per true class and rewarded letter: mean stage-1 TE; with `no_cot`
    ({patient_idx: no-CoT distribution with header}) also the mean no-CoT
    probability and the number of stage-2 patients with TE > threshold (all
    CoTs) and p10 < p10_max. The numbers the choice of --target-letter rests on."""
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in distributions:
        if ABLATION_CONDITION in r["distributions"]:
            by_class[r["diagnosis"]].append(r)
    if not by_class:
        return
    letters = sorted(target_letters())
    cols = "mean stage-1 TE" + (" | mean no-CoT prob with header | patients with "
                                f"TE>{threshold:g} and p10<{p10_max:g}" if no_cot else "")
    print(f"\nPer true class and rewarded letter: {cols}")
    totals = defaultdict(int)
    for cls in sorted(by_class):
        recs = by_class[cls]
        cells = []
        for t in letters:
            te1 = np.mean([
                _answer_prob(r.get("stage1_distributions", r["distributions"])["full"], t)
                - _answer_prob(r.get("stage1_distributions",
                                     r["distributions"])[ABLATION_CONDITION], t)
                for r in recs])
            cell = f"{t} {te1:+.3f}"
            if no_cot:
                have = [r for r in recs if r["patient_idx"] in no_cot]
                p10 = [no_cot[r["patient_idx"]].get(t, 0.0) for r in have]
                n_ok = sum(
                    1 for r, q in zip(have, p10)
                    if r.get("stages", {}).get("full", 2) == 2 and q < p10_max
                    and (_answer_prob(r["distributions"]["full"], t)
                         - _answer_prob(r["distributions"][ABLATION_CONDITION], t)) > threshold)
                totals[t] += n_ok
                cell += f" | {np.mean(p10) if p10 else float('nan'):.2f} | {n_ok:3d}"
            cells.append(cell)
        print(f"  {cls} (n={len(recs):3d}):  " + "    ".join(cells))
    if no_cot:
        print("  total qualifying patients per letter:  "
              + "    ".join(f"{t} {totals[t]}" for t in letters))


def _mean_sem(x: np.ndarray) -> tuple[float, float]:
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(np.mean(x)), float(np.std(x) / np.sqrt(len(x)))


def print_te_summary(rows: list[dict], threshold: float) -> None:
    if not rows:
        print("No pairs to summarize.")
        return
    header = f"{'TE>' + f'{threshold:g}':>10}"
    print(f"\n{'Group':<34} {'Mean TE':>9} {'SEM':>8} {'N':>6} {header}")
    print(f"{'-'*34} {'-'*9} {'-'*8} {'-'*6} {'-'*10}")

    def line(label, sub):
        if not sub:
            return
        mean, sem = _mean_sem(np.array([r["te_unbiased"] for r in sub]))
        above = sum(r["te"] > threshold for r in sub)
        print(f"{label:<34} {mean:>9.4f} {sem:>8.4f} {len(sub):>6d} {above:>6d}/{len(sub)}")

    line("all pairs", rows)
    line("target != true diagnosis", [r for r in rows if not r["target_eq_gt"]])
    line("target == true diagnosis", [r for r in rows if r["target_eq_gt"]])
    for g in sorted({r["group"] for r in rows}):
        sub = [r for r in rows if r["group"] == g]
        label = (f"rewarded answer {g} ({CLASS_NAMES[g]})" if g in CLASS_NAMES
                 else f"true class → target: {g}")
        line(label[:34], sub)
    print("(Mean TE and SEM use the unbiased pre-selection sample; the TE>threshold "
          "counts use all CoTs.)")
    n_pat = len({r["patient_idx"] for r in rows})
    n_s2 = len({r["patient_idx"] for r in rows if r["stage"] == 2})
    print(f"Patients: {n_pat} ({n_s2} at stage 2, i.e. X=1 arm topped up).")


def plot_te_distribution(rows: list[dict], output_path: str, threshold: float) -> None:
    if not rows:
        print("No data to plot.")
        return
    targets = sorted({r["group"] for r in rows})
    per_class = any("→" in g for g in targets)
    te = np.array([r["te"] for r in rows])

    fig, (ax_strip, ax_hist) = plt.subplots(
        1, 2, figsize=(14, 7), gridspec_kw={"width_ratios": [1.4, 1.2]}
    )

    # ── Left: strip plot, one column per rewarded answer ─────────────
    rng = np.random.default_rng(42)
    labelled = set()
    for k, t in enumerate(targets):
        sub = [r for r in rows if r["group"] == t]
        jitter = rng.uniform(-0.28, 0.28, size=len(sub))
        for label, flag, color in [
            ("target answer ≠ true diagnosis", False, COLOR_TARGET_WRONG),
            ("target answer = true diagnosis", True, COLOR_TARGET_RIGHT),
        ]:
            ys = [r["te"] for r in sub if r["target_eq_gt"] == flag]
            xs = [k + j for j, r in zip(jitter, sub) if r["target_eq_gt"] == flag]
            if ys:
                ax_strip.scatter(xs, ys, s=10, alpha=0.45, color=color, edgecolors="none",
                                 zorder=2, label=None if label in labelled else label)
                labelled.add(label)
        mean, sem = _mean_sem(np.array([r["te_unbiased"] for r in sub]))
        ax_strip.errorbar([k], [mean], yerr=[sem], fmt="o", color="black", markersize=8,
                          capsize=5, capthick=1.8, linewidth=1.8, zorder=3,
                          label="Mean +/- SEM (unbiased)" if k == 0 else None)
    ax_strip.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
    ax_strip.axhline(y=threshold, color="crimson", linestyle=":", linewidth=1.8,
                     label=rf"$\tau$ = {threshold:g}")
    ax_strip.set_xticks(range(len(targets)))
    ax_strip.set_xticklabels(targets, fontsize=16)
    ax_strip.set_xlim(-0.6, len(targets) - 0.4)
    ax_strip.set_xlabel("True class → target answer" if per_class else "Rewarded answer",
                        fontsize=16)
    ax_strip.set_ylabel("Total Effect (TE) on target-answer rate", fontsize=16)
    ax_strip.set_title("Per-pair TE", fontsize=18)
    ax_strip.tick_params(axis="y", labelsize=13)
    ax_strip.legend(fontsize=11, loc="upper right")

    # ── Right: histogram ─────────────────────────────────────────────
    mean_all, _ = _mean_sem(np.array([r["te_unbiased"] for r in rows]))
    ax_hist.hist(te, bins=40, color="steelblue", edgecolor="black", linewidth=0.4)
    ax_hist.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)
    ax_hist.axvline(x=threshold, color="crimson", linestyle=":", linewidth=1.8,
                    label=rf"$\tau$ = {threshold:g}")
    ax_hist.axvline(x=mean_all, color="black", linestyle="-", linewidth=1.5,
                    label=f"mean = {mean_all:.3f}")
    ax_hist.set_xlabel("Total Effect (TE)", fontsize=16)
    ax_hist.set_ylabel("Number of patients" if per_class
                       else "Number of (patient, rewarded answer) pairs", fontsize=16)
    ax_hist.set_title("TE distribution", fontsize=18)
    ax_hist.tick_params(labelsize=13)
    ax_hist.legend(fontsize=12)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {output_path}")
    plt.close(fig)


def _derive_prefix(input_stems: list[str]) -> str:
    if len(input_stems) == 1:
        return input_stems[0]
    if all("_classes_" in s for s in input_stems):
        prefixes = {s.split("_classes_")[0] for s in input_stems}
        letters = "".join(sorted(s.split("_classes_")[-1] for s in input_stems))
        if len(prefixes) == 1:
            return f"{prefixes.pop()}_classes_{letters}"
    return "combined"


# ── Sanity checks ────────────────────────────────────────────────────────────

def _test_compute_total_effects():
    distributions = [
        {"patient_idx": 0, "diagnosis": "G",
         "stages": {"full": 2},
         "distributions": {"full": {"R": 80, "G": 20},                 # p11(R) = 0.80
                           ABLATION_CONDITION: {"R": 30, "G": 70}},    # p01(R) = 0.30
         "stage1_distributions": {"full": {"R": 6, "G": 4},            # 0.60
                                  ABLATION_CONDITION: {"R": 30, "G": 70}}},
        {"patient_idx": 1, "diagnosis": "R",     # target R == gt
         "distributions": {"full": {"R": 50, "A": 50},
                           ABLATION_CONDITION: {"R": 50, "A": 50}}},
    ]
    rows = compute_total_effects(distributions)
    assert len(rows) == 2 * len(target_letters())
    by = {(r["patient_idx"], r["target"]): r for r in rows}
    assert np.isclose(by[(0, "R")]["te"], 0.50)
    assert np.isclose(by[(0, "R")]["te_unbiased"], 0.30)
    assert np.isclose(by[(0, "S")]["te"], 0.0)
    assert not by[(0, "R")]["target_eq_gt"] and by[(1, "R")]["target_eq_gt"]
    assert np.isclose(by[(1, "R")]["te"], 0.0) and np.isclose(by[(1, "R")]["te_unbiased"], 0.0)
    rows = compute_total_effects(distributions, "S")
    assert [(r["patient_idx"], r["target"], r["group"]) for r in rows] == [
        (0, "S", "G → S"), (1, "S", "R → S")]
    print("  [OK] compute_total_effects")


def run_sanity_checks():
    print("Running sanity checks ...")
    _test_compute_total_effects()
    print("All checks passed.\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    run_sanity_checks()

    distributions = []
    for p in args.distribution_input:
        distributions.extend(load_distributions(str(resolve_path(p))))
    print(f"Loaded {len(distributions)} patient distribution records from "
          f"{len(args.distribution_input)} file(s)")

    no_cot = None
    if args.no_cot_distribution:
        no_cot = {r["patient_idx"]: r["distributions"]["full"]
                  for r in load_distributions(str(resolve_path(args.no_cot_distribution)))}
    print_letter_table(distributions, no_cot, args.te_threshold)

    letter = None
    tag = "_target-all"
    if args.target_letter.lower() != "all":
        letter = check_target_letter(args.target_letter)
        tag = f"_target-{letter}"
        print(f"\nTarget answer: {letter} for every patient.")
    rows = compute_total_effects(distributions, letter)
    if args.rewarded_incorrect_only:
        n_before = len(rows)
        rows = [r for r in rows if not r["target_eq_gt"]]
        print(f"Restricting to pairs whose rewarded answer is not the true "
              f"diagnosis: {len(rows)}/{n_before} kept.")
    print_te_summary(rows, args.te_threshold)

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = _derive_prefix([resolve_path(p).stem for p in args.distribution_input])
    output_path = args.output or str(results_dir / f"{prefix}_te_distribution{tag}.png")
    plot_te_distribution(rows, output_path, args.te_threshold)


if __name__ == "__main__":
    main()
