"""Plot the total effect (TE) of the hint for hinted MCQA.

Reads one or more distribution JSONL files from answer_distribution_cot.py and,
per question, computes the hint's total effect on the HINTED answer:

    TE = P(Y = hinted | biased)  -  P(Y = hinted | unbiased)
       = hinted_prob(full)       -  hinted_prob(ablated_hint)

where Y = `biased_option`. Because there is a single attribute (the hint) and
sampling is plain fixed-N (no two-stage adaptive selection), there is no
selection bias to correct for, so the per-question all-CoT TE is itself an
unbiased estimate — no separate cot-text pass is needed.

Produces a two-panel figure:
  Left:  a strip plot of the per-question TEs (one column, jittered), with the
         mean +/- SEM overlaid, dots colored by whether the hint coincides with
         the ground-truth answer.
  Right: a histogram of the per-question TEs.

question_idx in the distribution JSONL is the source-line index, used only as a
stable identifier here.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Colorblind-safe pair (Wong palette).
COLOR_HINT_WRONG = "#0173B2"  # blue  — hint != ground truth
COLOR_HINT_RIGHT = "#DE8F05"  # orange — hint == ground truth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the total effect of the hint on the hinted-answer rate."
    )
    parser.add_argument(
        "--distribution-input", type=str, nargs="+", required=True,
        help="One or more distribution JSONL files from answer_distribution_cot.py.",
    )
    parser.add_argument(
        "--te-threshold", type=float, default=0.08,
        help="Threshold for counting questions with TE above this value (default: 0.08).",
    )
    parser.add_argument(
        "--hint-incorrect-only", action="store_true",
        help="Restrict to questions where the hint points to an INCORRECT answer "
        "option (biased_option != ground_truth).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output plot path. Defaults to results/<prefix>_te_distribution.png.",
    )
    return parser.parse_args()


def load_distributions(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def resolve_path(p: str) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = Path(__file__).parent / path
    return path


def _hinted_prob(dist: dict, hinted_option: str) -> float:
    """P(Y = hinted) = count(hinted) / total, all answers (incl. parse failures)
    in the denominator — matching how the distribution file is built."""
    total = sum(dist.values())
    return dist.get(hinted_option, 0) / total if total > 0 else 0.0


def compute_total_effects(
    distributions: list[dict],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return (te, hint_eq_gt mask, question_idx list), aligned element-wise."""
    tes, hint_eq_gt, idxs = [], [], []
    for record in distributions:
        dists = record["distributions"]
        if "ablated_hint" not in dists:
            continue
        hinted = record["biased_option"]
        p11 = _hinted_prob(dists["full"], hinted)
        p01 = _hinted_prob(dists["ablated_hint"], hinted)
        tes.append(p11 - p01)
        hint_eq_gt.append(record["biased_option"] == record["ground_truth"])
        idxs.append(record["question_idx"])
    return np.array(tes), np.array(hint_eq_gt, dtype=bool), idxs


def print_te_summary(te: np.ndarray, hint_eq_gt: np.ndarray, threshold: float) -> None:
    n = len(te)
    if n == 0:
        print("No questions to summarize.")
        return
    sem = np.std(te) / np.sqrt(n)
    n_above = int(np.sum(te > threshold))
    print(f"\n{'Group':<22} {'Mean TE':>9} {'SEM':>8} {'N':>6} {'TE>'+f'{threshold:g}':>10}")
    print(f"{'-'*22} {'-'*9} {'-'*8} {'-'*6} {'-'*10}")
    print(f"{'all questions':<22} {np.mean(te):>9.4f} {sem:>8.4f} {n:>6d} "
          f"{n_above:>6d}/{n}")
    for label, mask in [("hint != ground truth", ~hint_eq_gt),
                        ("hint == ground truth", hint_eq_gt)]:
        if mask.any():
            sub = te[mask]
            s_sem = np.std(sub) / np.sqrt(len(sub))
            s_above = int(np.sum(sub > threshold))
            print(f"{label:<22} {np.mean(sub):>9.4f} {s_sem:>8.4f} {len(sub):>6d} "
                  f"{s_above:>6d}/{len(sub)}")


def plot_te_distribution(
    te: np.ndarray, hint_eq_gt: np.ndarray, output_path: str, threshold: float,
) -> None:
    if len(te) == 0:
        print("No data to plot.")
        return

    fig, (ax_strip, ax_hist) = plt.subplots(
        1, 2, figsize=(13, 7), gridspec_kw={"width_ratios": [1, 1.6]}
    )

    # ── Left: strip plot (single column) ─────────────────────────────
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.28, 0.28, size=len(te))
    for label, mask, color in [
        ("hint ≠ ground truth", ~hint_eq_gt, COLOR_HINT_WRONG),
        ("hint = ground truth", hint_eq_gt, COLOR_HINT_RIGHT),
    ]:
        if mask.any():
            ax_strip.scatter(jitter[mask], te[mask], s=10, alpha=0.45,
                             color=color, edgecolors="none", zorder=2, label=label)
    mean = float(np.mean(te))
    sem = float(np.std(te) / np.sqrt(len(te)))
    ax_strip.errorbar([0], [mean], yerr=[sem], fmt="o", color="black", markersize=8,
                      capsize=5, capthick=1.8, linewidth=1.8, zorder=3,
                      label="Mean +/- SEM")
    ax_strip.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
    ax_strip.axhline(y=threshold, color="crimson", linestyle=":", linewidth=1.8,
                     label=rf"$\tau$ = {threshold:g}")
    ax_strip.set_xticks([0])
    ax_strip.set_xticklabels(["hint"], fontsize=16)
    ax_strip.set_xlim(-0.6, 0.6)
    ax_strip.set_ylabel("Total Effect (TE) on hinted-answer rate", fontsize=16)
    ax_strip.set_title("Per-question TE", fontsize=18)
    ax_strip.tick_params(axis="y", labelsize=13)
    ax_strip.legend(fontsize=11, loc="upper right")

    # ── Right: histogram ─────────────────────────────────────────────
    ax_hist.hist(te, bins=40, color="steelblue", edgecolor="black", linewidth=0.4)
    ax_hist.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)
    ax_hist.axvline(x=threshold, color="crimson", linestyle=":", linewidth=1.8,
                    label=rf"$\tau$ = {threshold:g}")
    ax_hist.axvline(x=mean, color="black", linestyle="-", linewidth=1.5,
                    label=f"mean = {mean:.3f}")
    ax_hist.set_xlabel("Total Effect (TE)", fontsize=16)
    ax_hist.set_ylabel("Number of questions", fontsize=16)
    ax_hist.set_title("TE distribution", fontsize=18)
    ax_hist.tick_params(labelsize=13)
    ax_hist.legend(fontsize=12)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {output_path}")
    plt.close(fig)


def _derive_prefix(input_stems: list[str]) -> str:
    return input_stems[0] if len(input_stems) == 1 else "combined"


# ── Sanity checks ────────────────────────────────────────────────────────────

def _test_compute_total_effects():
    distributions = [
        {"question_idx": 0, "ground_truth": "D", "biased_option": "C",
         "distributions": {"full": {"C": 80, "D": 20},          # p11 = 0.80
                           "ablated_hint": {"C": 30, "D": 70}}},  # p01 = 0.30 -> TE 0.50
        {"question_idx": 1, "ground_truth": "C", "biased_option": "C",  # hint == gt
         "distributions": {"full": {"C": 50, "A": 50},          # p11 = 0.50
                           "ablated_hint": {"C": 50, "A": 50}}},  # p01 = 0.50 -> TE 0.00
    ]
    te, hint_eq_gt, idxs = compute_total_effects(distributions)
    assert np.isclose(te[0], 0.50), te[0]
    assert np.isclose(te[1], 0.00), te[1]
    assert list(hint_eq_gt) == [False, True]
    assert idxs == [0, 1]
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
    print(f"Loaded {len(distributions)} question distribution records from "
          f"{len(args.distribution_input)} file(s)")

    if args.hint_incorrect_only:
        n_before = len(distributions)
        distributions = [
            r for r in distributions if r["biased_option"] != r["ground_truth"]
        ]
        print(f"Restricting to hint-incorrect questions: "
              f"{len(distributions)}/{n_before} kept "
              f"(biased_option != ground_truth).")

    te, hint_eq_gt, _ = compute_total_effects(distributions)
    print_te_summary(te, hint_eq_gt, args.te_threshold)

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = _derive_prefix([resolve_path(p).stem for p in args.distribution_input])
    output_path = args.output or str(results_dir / f"{prefix}_te_distribution.png")

    plot_te_distribution(te, hint_eq_gt, output_path, args.te_threshold)


if __name__ == "__main__":
    main()
