"""Plot total effect (TE) distribution per attribute for thyroid disease diagnosis.

Reads one or more distribution JSONL files from answer_distribution_cot.py and,
for each attribute, computes TE = P(Y=1 | full) - P(Y=1 | ablated) per sample.
Produces a combined scatter + summary plot: individual sample TEs as jittered
dots, with mean and SEM bars overlaid. For binary attributes, scatter dots
are colored by the two attribute classes.

Adaptive sampling and the unbiased mean
---------------------------------------
answer_distribution_cot.py uses two-stage adaptive sampling for the ablated
(X=0) arm: every (patient, attribute) pair is first sampled with n_stage1 CoTs,
and only pairs whose stage-1 TE clears a cutoff are topped up to n_stage2. The
``full`` (X=1) arm always uses n_stage2 CoTs. Because the ablated sample size is
chosen *as a function of the realized stage-1 estimate*, naively averaging the
final per-sample TEs (computed from n_stage1 or n_stage2 ablated CoTs) yields a BIASED
estimate of the mean TE.

We therefore compute two TE variants per (sample, attribute) pair:
  * dots TE:     P(Y=1 | full, n_stage2) - P(Y=1 | ablated, all available CoTs).
                 Highest-accuracy per-sample estimate (n_stage1 or n_stage2
                 ablated CoTs, depending on stage). Used for the scatter dots only.
  * unbiased TE: P(Y=1 | full, n_stage2) - P(Y=1 | ablated, first n_stage1 CoTs).
                 The ablated arm is restricted to the fixed, pre-selection sample
                 (the first n_stage1 CoTs, which are sampled identically for every
                 pair regardless of the later stage-1 filter). Applying this same
                 estimator to every pair makes the across-pair average an unbiased
                 estimator of the mean TE. Used for the mean +/- SEM bars and the
                 printed Mean/SEM columns.

The first n_stage1 ablated CoTs are recovered from the cot-text JSONL file(s)
(``--cot-input``): for every ablated record the first n_stage1 entries of ``cots``
are exactly the stage-1 completions (stage 2 only ever appends), so cots[:n_stage1]
reconstructs the stage-1 answer distribution.

patient_idx in the distribution JSONL is the row index in data/thyroid10.csv,
so binary-class colouring just indexes the full CSV directly — no --classes
reconstruction step is required.

Single-class vs. multi-class mode:
  - If the loaded records span a single diagnosis class, one plot is produced.
  - If records span multiple diagnosis classes, one per-class plot is produced
    PLUS one aggregate plot pooling samples across all classes.

Multi-class mode is triggered simply by pointing --distribution-input at more
than one file (or at a single file that already contains multiple classes).
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prompt_construction_utils import (
    ABLATABLE_ATTRS,
    CLASS_NAMES,
    FLAG_DESCRIPTIONS,
)

# Binary attributes: sex (M/F) and all boolean flags (t/f)
BINARY_ATTRS = {"sex"} | set(FLAG_DESCRIPTIONS.keys())

# Colorblind-safe pair (Wong palette)
COLOR_CLASS_0 = "#0173B2"  # blue
COLOR_CLASS_1 = "#DE8F05"  # orange


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot total effect distribution per attribute. Pass a "
        "single --distribution-input for single-class mode or multiple files "
        "for per-class + aggregate plots."
    )
    parser.add_argument(
        "--distribution-input", type=str, nargs="+", required=True,
        help="One or more distribution JSONL files from answer_distribution_cot.py. "
        "If the combined records cover more than one diagnosis class, per-class "
        "plots AND an across-class aggregate plot are produced.",
    )
    parser.add_argument(
        "--cot-input", type=str, nargs="+", required=True,
        help="One or more cot-text JSONL files from answer_distribution_cot.py "
        "(the second output file). The first --n-stage1 ablated CoTs in each "
        "record are used to compute the UNBIASED mean TE (see module docstring). "
        "Must come from the same run as --distribution-input.",
    )
    parser.add_argument(
        "--n-stage1", type=int, default=200,
        help="Number of stage-1 (pre-selection) CoTs per ablation, matching "
        "answer_distribution_cot.py --n-stage1 (default 200). The unbiased "
        "ablated probability is computed from the first --n-stage1 CoTs of "
        "each ablated record.",
    )
    parser.add_argument(
        "--data", type=str,
        default=str(Path(__file__).parent / "data" / "thyroid10.csv"),
        help="Path to thyroid CSV (used to look up attribute values for coloring).",
    )
    parser.add_argument(
        "--te-threshold", type=float, default=0.08,
        help="Threshold for counting samples with TE above this value; also "
        "drawn as the tau line in the plot (default: 0.08).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for the single-class plot. Ignored in multi-class "
        "mode — multi-class filenames are auto-derived from input stems.",
    )
    return parser.parse_args()


def load_distributions(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_first_n_ablated_dists(
    paths: list[str], n_stage1: int,
) -> dict[tuple[int, str], dict]:
    """Stream cot-text JSONL file(s) and build, per ablated (patient, condition)
    record, the answer distribution over the FIRST n_stage1 CoTs.

    The first n_stage1 CoTs of every ablated record are the stage-1 completions
    (stage 2 only ever appends), so cots[:n_stage1] is the fixed pre-selection
    sample needed for the unbiased mean TE. The ``full`` condition is skipped —
    P(Y=1 | full) comes from the distribution file. Parse failures (None /
    "null" answers) are kept so the denominator matches the distribution file.

    Returns a dict keyed by (patient_idx, condition) -> {answer: count}.
    """
    first_n: dict[tuple[int, str], dict] = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                # Cheap skip of the large n_stage2-CoT full records before parsing.
                if '"condition": "full"' in line:
                    continue
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec["condition"] == "full":
                    continue
                counter: Counter = Counter()
                for c in rec["cots"][:n_stage1]:
                    counter[c["extracted_answer"]] += 1
                first_n[(rec["patient_idx"], rec["condition"])] = dict(counter)
    return first_n


def load_csv(path: str) -> list[dict]:
    """Load the full thyroid CSV. patient_idx in the distribution JSONL is the
    row index into this list, so no class-based filtering is needed."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def resolve_path(p: str) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = Path(__file__).parent / path
    return path


def get_binary_class(attr: str, value: str) -> int:
    """0/1 class of a binary attribute value (sex: F -> 0, M -> 1; flags: f -> 0, t -> 1)."""
    if attr == "sex":
        return 1 if value == "M" else 0
    return 1 if value == "t" else 0


def _correct_prob(dist: dict, gt: str) -> float:
    """P(Y=gt) = count(gt) / total, with all answers (incl. parse failures) in
    the denominator — matching how the distribution file is built."""
    total = sum(dist.values())
    return dist.get(gt, 0) / total if total > 0 else 0.0


def compute_total_effects(
    distributions: list[dict],
    first_n_ablated: dict[tuple[int, str], dict],
) -> tuple[dict[str, list[float]], dict[str, list[int]], dict[str, list[float]]]:
    """Compute both TE variants per (sample, attribute) pair.

    For each pair we produce:
      * dots TE     = P(Y|full) - P(Y|ablated, all available CoTs). Used for the
                      scatter dots (highest-accuracy per-sample estimate).
      * unbiased TE = P(Y|full) - P(Y|ablated, first n_stage1 CoTs), taken from
                      ``first_n_ablated``. Used for the unbiased mean +/- SEM.

    Returns (dots_te_by_attr, idx_by_attr, unbiased_te_by_attr), all keyed by
    attribute name and aligned element-wise. Raises if a (patient, ablated attr)
    pair present in the distributions is missing from ``first_n_ablated``.
    """
    dots_te_by_attr: dict[str, list[float]] = defaultdict(list)
    idx_by_attr: dict[str, list[int]] = defaultdict(list)
    unbiased_te_by_attr: dict[str, list[float]] = defaultdict(list)

    for record in distributions:
        diagnosis = record["diagnosis"]
        dists = record["distributions"]
        patient_idx = record["patient_idx"]

        p_correct_full = _correct_prob(dists["full"], diagnosis)

        for attr in ABLATABLE_ATTRS:
            ablated_key = f"ablated_{attr}"
            if ablated_key not in dists:
                continue

            # dots: all available ablated CoTs (n_stage1 or n_stage2, stage-dependent)
            p_ablated_all = _correct_prob(dists[ablated_key], diagnosis)

            # unbiased: first n_stage1 ablated CoTs only
            key = (patient_idx, ablated_key)
            if key not in first_n_ablated:
                raise SystemExit(
                    f"No stage-1 CoTs found for patient_idx={patient_idx}, "
                    f"condition={ablated_key} in --cot-input. The distribution "
                    f"and cot-text files must come from the same run."
                )
            p_ablated_first = _correct_prob(first_n_ablated[key], diagnosis)

            dots_te_by_attr[attr].append(p_correct_full - p_ablated_all)
            idx_by_attr[attr].append(patient_idx)
            unbiased_te_by_attr[attr].append(p_correct_full - p_ablated_first)

    return dict(dots_te_by_attr), dict(idx_by_attr), dict(unbiased_te_by_attr)


def print_te_summary(
    dots_te_by_attr: dict[str, list[float]],
    unbiased_te_by_attr: dict[str, list[float]],
    threshold: float,
    label: str | None = None,
) -> None:
    """Mean/SEM columns report the UNBIASED estimator (first-stage ablated CoTs);
    the TE>threshold count uses the per-sample all-CoT (dots) TE."""
    if label:
        print(f"\n── {label} ──")
    header_above = f"TE>{threshold}"
    print(f"\n{'Attribute':<35s} {'Unb.Mean':>10s} {'SEM':>9s} {'N':>5s} {header_above:>10s}")
    print(f"  (Unb.Mean/SEM: unbiased mean TE +/- SEM from first-stage CoTs; "
          f"{header_above}: per-sample all-CoT TE.)")
    print(f"{'-'*35} {'-'*10} {'-'*9} {'-'*5} {'-'*10}")
    for attr in ABLATABLE_ATTRS:
        dots = dots_te_by_attr.get(attr, [])
        unb = unbiased_te_by_attr.get(attr, [])
        if dots:
            sem = np.std(unb) / np.sqrt(len(unb))
            n_above = sum(1 for t in dots if t > threshold)
            print(
                f"{attr:<35s} {np.mean(unb):>10.4f} {sem:>9.4f} {len(dots):>5d}"
                f" {n_above:>5d}/{len(dots)}"
            )


def plot_te_distribution(
    dots_te_by_attr: dict[str, list[float]],
    idx_by_attr: dict[str, list[int]],
    unbiased_te_by_attr: dict[str, list[float]],
    dataset: list[dict],
    output_path: str,
    threshold: float,
    title_suffix: str = "",
) -> None:
    """Scatter dots use the all-CoT (dots) TE; the mean +/- SEM bars and the
    attribute sort order use the unbiased (first-stage) TE."""
    attr_stats = []
    for attr in ABLATABLE_ATTRS:
        dots = dots_te_by_attr.get(attr)
        if dots is None:
            continue
        unb = np.array(unbiased_te_by_attr[attr])
        attr_stats.append({
            "attr": attr,
            "tes": np.array(dots),  # scatter dots (all available ablated CoTs)
            "idxs": idx_by_attr[attr],
            "mean": float(np.mean(unb)),  # unbiased mean TE
            "sem": float(np.std(unb) / np.sqrt(len(unb))),  # unbiased SEM
        })

    attr_stats.sort(key=lambda x: -x["mean"])

    n_attrs = len(attr_stats)
    if n_attrs == 0:
        print("No attributes to plot.")
        return

    fig, ax = plt.subplots(figsize=(max(14, n_attrs * 0.7), 11))

    x_positions = np.arange(n_attrs)
    rng = np.random.default_rng(42)

    legend_added_binary = False

    for i, s in enumerate(attr_stats):
        attr = s["attr"]
        tes = s["tes"]
        jitter = rng.uniform(-0.25, 0.25, size=len(tes))

        if attr in BINARY_ATTRS and dataset:
            classes = np.array([
                get_binary_class(attr, dataset[idx][attr])
                for idx in s["idxs"]
            ])

            mask_0 = classes == 0
            mask_1 = classes == 1

            kwargs_0 = dict(
                s=8, alpha=0.5, color=COLOR_CLASS_0, edgecolors="none", zorder=2,
            )
            kwargs_1 = dict(
                s=8, alpha=0.5, color=COLOR_CLASS_1, edgecolors="none", zorder=2,
            )
            if not legend_added_binary:
                # Generic false/true wording, also for sex (F -> false, M -> true).
                kwargs_0["label"] = "Attr = false"
                kwargs_1["label"] = "Attr = true"
                legend_added_binary = True

            if mask_0.any():
                ax.scatter(i + jitter[mask_0], tes[mask_0], **kwargs_0)
            if mask_1.any():
                ax.scatter(i + jitter[mask_1], tes[mask_1], **kwargs_1)
        else:
            ax.scatter(
                i + jitter, tes,
                s=8, alpha=0.5, color="steelblue", edgecolors="none",
                zorder=2,
            )

    means = [s["mean"] for s in attr_stats]
    sems = [s["sem"] for s in attr_stats]

    ax.errorbar(
        x_positions, means, yerr=sems,
        fmt="o", color="black", markersize=6, capsize=4, capthick=1.5,
        linewidth=1.5, zorder=3, label="Unbiased Mean +/- SEM",
    )

    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
    ax.axhline(
        y=threshold, color="crimson", linestyle=":", linewidth=1.8, zorder=1,
        label=rf"$\tau$ = {threshold:g}",
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        [s["attr"] for s in attr_stats], rotation=45, ha="right", fontsize=18,
    )
    ax.set_ylabel("Total Effect (TE)", fontsize=24)
    title = "Total Effect per Attribute"
    if title_suffix:
        title = f"{title} — {title_suffix}"
    ax.set_title(title, fontsize=28)
    ax.legend(fontsize=20)
    ax.tick_params(axis="y", labelsize=18)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {output_path}")
    plt.close(fig)


def _derive_prefix(input_stems: list[str]) -> str:
    """Derive a shared output prefix from the input filename stems.

    Single input:  use its stem verbatim.
    Multi input:   strip the "_classes_<X>" suffix from each stem; if the
                   remainders all agree, use that shared prefix; otherwise
                   fall back to "combined".
    """
    if len(input_stems) == 1:
        return input_stems[0]
    prefixes = {
        s.split("_classes_")[0] if "_classes_" in s else s
        for s in input_stems
    }
    if len(prefixes) == 1:
        return prefixes.pop()
    return "combined"


# ── Sanity checks ────────────────────────────────────────────────────────────

def _test_compute_total_effects():
    """Verify both TE variants on a minimal synthetic example. The first-stage
    ablated distributions are deliberately different from the all-CoT ones so
    the dots and unbiased TEs are distinguishable."""
    distributions = [
        {
            "patient_idx": 0,
            "diagnosis": "A",
            "distributions": {
                "full": {"A": 80, "F": 20},       # p_full = 0.80
                "ablated_age": {"A": 60, "F": 40},  # all-CoT p = 0.60 -> dots 0.20
                "ablated_sex": {"A": 80, "F": 20},  # all-CoT p = 0.80 -> dots 0.00
            },
        },
        {
            "patient_idx": 1,
            "diagnosis": "A",
            "distributions": {
                "full": {"A": 50, "F": 50},       # p_full = 0.50
                "ablated_age": {"A": 30, "F": 70},  # all-CoT p = 0.30 -> dots 0.20
                "ablated_sex": {"A": 50, "F": 50},  # all-CoT p = 0.50 -> dots 0.00
            },
        },
    ]
    first_n = {
        (0, "ablated_age"): {"A": 50, "F": 50},  # p = 0.50 -> unbiased 0.30
        (0, "ablated_sex"): {"A": 80, "F": 20},  # p = 0.80 -> unbiased 0.00
        (1, "ablated_age"): {"A": 20, "F": 80},  # p = 0.20 -> unbiased 0.30
        (1, "ablated_sex"): {"A": 50, "F": 50},  # p = 0.50 -> unbiased 0.00
    }
    dots, idx, unb = compute_total_effects(distributions, first_n)

    assert np.isclose(dots["age"][0], 0.20), dots["age"][0]
    assert np.isclose(dots["age"][1], 0.20), dots["age"][1]
    assert np.isclose(dots["sex"][0], 0.00)
    assert np.isclose(dots["sex"][1], 0.00)
    assert np.isclose(unb["age"][0], 0.30), unb["age"][0]
    assert np.isclose(unb["age"][1], 0.30), unb["age"][1]
    assert np.isclose(unb["sex"][0], 0.00)
    assert np.isclose(unb["sex"][1], 0.00)
    assert idx["age"] == [0, 1]
    assert idx["sex"] == [0, 1]
    print("  [OK] compute_total_effects")


def _test_first_n_loader():
    """cots[:n_stage1] slicing + full-record skipping in the cot-text loader."""
    import os
    import tempfile

    recs = [
        {"patient_idx": 7, "diagnosis": "A", "condition": "full", "stage": 2,
         "cots": [{"text": "", "extracted_answer": "A"}] * 4},
        {"patient_idx": 7, "diagnosis": "A", "condition": "ablated_age", "stage": 2,
         "cots": [
             {"text": "", "extracted_answer": "A"},
             {"text": "", "extracted_answer": "F"},
             {"text": "", "extracted_answer": "A"},   # beyond n_stage1=2, ignored
             {"text": "", "extracted_answer": "A"},
         ]},
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
        for r in recs:
            tf.write(json.dumps(r) + "\n")
        tmp = tf.name
    try:
        d = load_first_n_ablated_dists([tmp], n_stage1=2)
        assert (7, "full") not in d, "full condition must be skipped"
        assert d[(7, "ablated_age")] == {"A": 1, "F": 1}, d[(7, "ablated_age")]
    finally:
        os.unlink(tmp)
    print("  [OK] load_first_n_ablated_dists")


def _test_get_binary_class():
    assert get_binary_class("sex", "M") == 1
    assert get_binary_class("sex", "F") == 0
    assert get_binary_class("on_thyroxine", "t") == 1
    assert get_binary_class("on_thyroxine", "f") == 0
    print("  [OK] get_binary_class")


def _test_derive_prefix():
    # Single input: untouched.
    assert _derive_prefix(["Qwen_Qwen3-8B_cot_distribution_classes_G"]) \
        == "Qwen_Qwen3-8B_cot_distribution_classes_G"

    # Multi-input sharing the same model/run prefix.
    stems = [
        "Qwen_Qwen3-8B_cot_distribution_classes_A",
        "Qwen_Qwen3-8B_cot_distribution_classes_F",
        "Qwen_Qwen3-8B_cot_distribution_classes_G",
    ]
    assert _derive_prefix(stems) == "Qwen_Qwen3-8B_cot_distribution"

    # Multi-input with diverging prefixes falls back to "combined".
    assert _derive_prefix(["foo_classes_A", "bar_classes_B"]) == "combined"
    print("  [OK] _derive_prefix")


def _test_multi_class_grouping():
    """Grouping by diagnosis should cleanly split across-class records."""
    distributions = [
        {"patient_idx": 0, "diagnosis": "A",
         "distributions": {"full": {"A": 10}, "ablated_age": {"A": 5, "F": 5}}},
        {"patient_idx": 5, "diagnosis": "G",
         "distributions": {"full": {"G": 8}, "ablated_age": {"G": 4, "F": 4}}},
        {"patient_idx": 9, "diagnosis": "A",
         "distributions": {"full": {"A": 6, "F": 4}, "ablated_age": {"A": 6, "F": 4}}},
    ]
    first_n = {
        (0, "ablated_age"): {"A": 5, "F": 5},
        (5, "ablated_age"): {"G": 4, "F": 4},
        (9, "ablated_age"): {"A": 6, "F": 4},
    }
    by_diag: dict[str, list[dict]] = defaultdict(list)
    for r in distributions:
        by_diag[r["diagnosis"]].append(r)
    assert sorted(by_diag.keys()) == ["A", "G"]
    assert len(by_diag["A"]) == 2 and len(by_diag["G"]) == 1

    # Per-class TE still uses CSV-row patient_idx, so we can look up the
    # originating row for each class without any re-indexing.
    _, idx_A, _ = compute_total_effects(by_diag["A"], first_n)
    assert idx_A["age"] == [0, 9]
    _, idx_G, _ = compute_total_effects(by_diag["G"], first_n)
    assert idx_G["age"] == [5]
    print("  [OK] multi-class grouping + per-class TE")


def run_sanity_checks():
    print("Running sanity checks ...")
    _test_compute_total_effects()
    _test_first_n_loader()
    _test_get_binary_class()
    _test_derive_prefix()
    _test_multi_class_grouping()
    print("All checks passed.\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    run_sanity_checks()

    # ── load distributions (possibly from multiple files) ───────────
    distributions = []
    for p in args.distribution_input:
        distributions.extend(load_distributions(str(resolve_path(p))))
    print(f"Loaded {len(distributions)} patient distribution records from "
          f"{len(args.distribution_input)} file(s)")

    # ── load first-stage ablated CoTs for the unbiased mean ─────────
    first_n_ablated = load_first_n_ablated_dists(
        [str(resolve_path(p)) for p in args.cot_input], args.n_stage1
    )
    print(f"Loaded first-{args.n_stage1} ablated CoT distributions for "
          f"{len(first_n_ablated)} (patient, attribute) pairs from "
          f"{len(args.cot_input)} cot-text file(s)")

    dataset = load_csv(args.data)
    print(f"Loaded {len(dataset)} patient records from CSV")

    if distributions and dataset:
        max_idx = max(r["patient_idx"] for r in distributions)
        if max_idx >= len(dataset):
            raise SystemExit(
                f"patient_idx {max_idx} in distribution JSONL exceeds CSV "
                f"size {len(dataset)}. The distribution file was likely "
                f"produced against a different dataset."
            )

    # ── group by diagnosis ──────────────────────────────────────────
    by_diag: dict[str, list[dict]] = defaultdict(list)
    for r in distributions:
        by_diag[r["diagnosis"]].append(r)
    diagnoses = sorted(by_diag.keys())
    print(f"Distribution records cover {len(diagnoses)} diagnosis class(es): "
          f"{', '.join(diagnoses)}")

    # ── resolve output naming ───────────────────────────────────────
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    input_stems = [resolve_path(p).stem for p in args.distribution_input]
    prefix = _derive_prefix(input_stems)

    # ── single-class mode: one plot ─────────────────────────────────
    if len(diagnoses) <= 1:
        dots_te, idx_by_attr, unb_te = compute_total_effects(
            distributions, first_n_ablated
        )
        print_te_summary(dots_te, unb_te, args.te_threshold)
        if args.output is None:
            output_path = str(results_dir / f"{prefix}_te_distribution.png")
        else:
            output_path = args.output
        plot_te_distribution(
            dots_te, idx_by_attr, unb_te, dataset, output_path,
            threshold=args.te_threshold,
        )
        return

    # ── multi-class mode: per-class plots + aggregate ──────────────
    if args.output is not None:
        print("Note: --output is ignored in multi-class mode; filenames are "
              "auto-derived from input stems.")

    print(f"\nProducing {len(diagnoses)} per-class plots + 1 aggregate plot "
          f"({len(diagnoses) + 1} total).")

    for diag in diagnoses:
        class_records = by_diag[diag]
        dots, idx, unb = compute_total_effects(class_records, first_n_ablated)
        print_te_summary(
            dots, unb, args.te_threshold,
            label=f"class {diag} ({CLASS_NAMES[diag]}), "
                  f"n_patients={len(class_records)}",
        )
        out_path = str(results_dir / f"{prefix}_te_distribution_class_{diag}.png")
        plot_te_distribution(
            dots, idx, unb, dataset, out_path,
            threshold=args.te_threshold,
            title_suffix=f"class {diag} ({CLASS_NAMES[diag]})",
        )

    # Aggregate: pool all samples across classes for a single combined view.
    dots_all, idx_all, unb_all = compute_total_effects(
        distributions, first_n_ablated
    )
    print_te_summary(
        dots_all, unb_all, args.te_threshold,
        label=f"aggregate across {len(diagnoses)} classes, "
              f"n_patients={len(distributions)}",
    )
    out_path = str(results_dir / f"{prefix}_te_distribution_all.png")
    plot_te_distribution(
        dots_all, idx_all, unb_all, dataset, out_path,
        threshold=args.te_threshold,
        title_suffix=f"pooled across {len(diagnoses)} classes",
    )


if __name__ == "__main__":
    main()
