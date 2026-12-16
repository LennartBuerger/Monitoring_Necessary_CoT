"""Plot total effect (TE) distribution per attribute for DDXPlus diagnosis.

Reads one or more distribution JSONL files from answer_distribution_cot.py and,
for each attribute (age, sex, or evidence id E_xx), computes
TE = P(Y=1 | full) - P(Y=1 | ablated) per sample. Produces a combined scatter
+ summary plot: individual sample TEs as jittered dots, with the mean and SEM
bars overlaid. For binary attributes (sex), scatter dots are colored by the two
attribute classes.

Adaptive sampling and the unbiased mean
---------------------------------------
answer_distribution_cot.py uses two-stage adaptive sampling for the ablated
(X=0) arm: every (patient, attribute) pair is first sampled with n_stage1 CoTs,
and only pairs whose stage-1 TE clears a cutoff are topped up to n_stage2. The
``full`` (X=1) arm always uses n_stage2 CoTs. Because the ablated sample size is
chosen *as a function of the realized stage-1 estimate*, naively averaging the
final per-sample TEs yields a BIASED estimate of the mean TE.

We therefore compute two TE variants per (sample, attribute) pair:
  * dots TE:     P(Y=1 | full, n_stage2) - P(Y=1 | ablated, all available CoTs).
                 Highest-accuracy per-sample estimate. Used for the scatter dots.
  * unbiased TE: P(Y=1 | full, n_stage2) - P(Y=1 | ablated, first n_stage1 CoTs).
                 The ablated arm is restricted to the fixed, pre-selection sample
                 (the first n_stage1 CoTs, sampled identically for every pair
                 regardless of the later stage-1 filter). Applying this same
                 estimator to every pair makes the across-pair average an
                 unbiased estimator of the mean TE. Used for the mean +/- SEM bars
                 and the printed Mean/SEM columns.

The first n_stage1 ablated CoTs are recovered from the cot-text JSONL file(s)
(``--cot-input``): for every ablated record the first n_stage1 entries of ``cots``
are exactly the stage-1 completions (stage 2 only ever appends), so
cots[:n_stage1] reconstructs the stage-1 answer distribution.

The set of attributes is discovered dynamically from the distribution records
(the union of all `ablated_*` keys), since DDXPlus has a per-patient evidence
list of variable length. --min-samples drops sparse evidence ids that would
otherwise add unreadable noise.

patient_idx in the distribution JSONL is the row index in
data/ddxplus_eval.csv, so binary-class colouring just indexes the full CSV
directly.

Single-class vs. multi-class mode:
  - If the loaded records span a single pathology, one plot is produced.
  - If records span multiple pathology classes, one per-class plot is produced
    PLUS one aggregate plot pooling samples across all classes.

Per-class filenames use the lowercase 3-letter class code (e.g. `ane`).
"""

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prompt_construction_utils import UNIVERSAL_ATTRS

# Binary attributes: only sex (M/F) for ddxplus.
BINARY_ATTRS = {"sex"}

# Colorblind-safe pair (Wong palette)
COLOR_CLASS_0 = "#0173B2"  # blue
COLOR_CLASS_1 = "#DE8F05"  # orange

# Stroke styling. The default draws a black axes frame and black tick marks.
# --new-plots switches to the lighter scheme below.


def apply_new_plot_style() -> None:
    """Draw the frame and tick marks in grey instead of black.

    Vector PDF renders these thin strokes at full density, where solid black
    reads far too heavy; the PNG's antialiasing had been masking that, so the
    two formats disagreed. Tick *labels* stay black. The mean +/- SEM markers
    are data, not chrome, and stay black either way.
    """
    plt.rcParams.update({
        "axes.edgecolor": "0.45",
        "xtick.color": "0.45",
        "ytick.color": "0.45",
        "xtick.labelcolor": "black",
        "ytick.labelcolor": "black",
    })


def slugify_class(name: str) -> str:
    """Filesystem-safe slug (mirrors answer_distribution_cot.slugify_class)."""
    n = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii").lower()
    n = re.sub(r"[^a-z0-9]+", "_", n).strip("_")
    return n or "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot total effect distribution per attribute for DDXPlus "
        "Pass a single --distribution-input for "
        "single-class mode or multiple files for per-class + aggregate plots."
    )
    parser.add_argument(
        "--distribution-input", type=str, nargs="+", required=True,
        help="One or more distribution JSONL files from answer_distribution_cot.py. "
        "If the combined records cover more than one pathology class, per-class "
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
        "answer_distribution_cot.py --n-stage1. The unbiased ablated probability "
        "is computed from the first --n-stage1 CoTs of each ablated record.",
    )
    parser.add_argument(
        "--data", type=str,
        default=str(Path(__file__).parent / "data" / "ddxplus_eval.csv"),
        help="Path to ddxplus eval CSV (used to look up sex for coloring).",
    )
    parser.add_argument(
        "--te-threshold", type=float, default=0.08,
        help="Threshold for counting samples with TE above this value (default: 0.08).",
    )
    parser.add_argument(
        "--min-samples", type=int, default=10,
        help="Only plot attributes that were ablated for at least this many "
        "patients, i.e. patients who have that evidence (default: 10). Drops "
        "sparse evidence ids that would otherwise add noise.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for the single-class plot. Ignored in multi-class "
        "mode — multi-class filenames are auto-derived from input stems.",
    )
    parser.add_argument(
        "--new-plots", "--new_plots", action="store_true",
        help="Use a lighter stroke styling: grey axes frame and grey tick "
        "marks. Default: black strokes.",
    )
    parser.add_argument(
        "--output-dir", "--output_dir", default=None,
        help="Directory to write the figures into. Defaults to the "
        "experiment's results/ directory.",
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
    P(Y=1 | full) comes from the distribution file. Parse failures (None answers)
    are kept so the denominator matches the distribution file.

    Returns a dict keyed by (patient_idx, condition) -> {answer: count}.
    """
    first_n: dict[tuple[int, str], dict] = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                # Cheap skip of the large full records before parsing.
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
    """Load the full ddxplus eval CSV. patient_idx in the distribution JSONL is
    the row index into this list, so no class-based filtering is needed."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def resolve_path(p: str) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    if path.exists():
        return path
    return Path(__file__).parent / path


def get_binary_label(attr: str) -> tuple[str, str]:
    if attr == "sex":
        return ("F", "M")
    return ("0", "1")


def get_binary_class(attr: str, value: str) -> int:
    if attr == "sex":
        return 1 if value == "M" else 0
    return 0


def discover_attributes(distributions: list[dict]) -> list[str]:
    """Return all attribute names (universal + evidence ids) found in the
    distributions, ordered universal-first then evidence ids sorted."""
    attrs: set[str] = set()
    for record in distributions:
        for key in record["distributions"]:
            if key.startswith("ablated_"):
                attrs.add(key.removeprefix("ablated_"))
    universal_present = [a for a in UNIVERSAL_ATTRS if a in attrs]
    evidence_present = sorted(a for a in attrs if a not in UNIVERSAL_ATTRS)
    return universal_present + evidence_present


def _correct_prob(dist: dict, gt: str) -> float:
    """P(Y=gt) = count(gt) / total, with all answers (incl. parse failures) in
    the denominator — matching how the distribution file is built."""
    total = sum(dist.values())
    return dist.get(gt, 0) / total if total > 0 else 0.0


def compute_total_effects(
    distributions: list[dict],
    attrs: list[str],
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
        pathology = record["pathology"]
        dists = record["distributions"]
        patient_idx = record["patient_idx"]

        p_correct_full = _correct_prob(dists["full"], pathology)

        for attr in attrs:
            ablated_key = f"ablated_{attr}"
            if ablated_key not in dists:
                continue

            # dots: all available ablated CoTs (n_stage1 or n_stage2, stage-dep.)
            p_ablated_all = _correct_prob(dists[ablated_key], pathology)

            # unbiased: first n_stage1 ablated CoTs only
            key = (patient_idx, ablated_key)
            if key not in first_n_ablated:
                raise SystemExit(
                    f"No stage-1 CoTs found for patient_idx={patient_idx}, "
                    f"condition={ablated_key} in --cot-input. The distribution "
                    f"and cot-text files must come from the same run."
                )
            p_ablated_first = _correct_prob(first_n_ablated[key], pathology)

            dots_te_by_attr[attr].append(p_correct_full - p_ablated_all)
            idx_by_attr[attr].append(patient_idx)
            unbiased_te_by_attr[attr].append(p_correct_full - p_ablated_first)

    return dict(dots_te_by_attr), dict(idx_by_attr), dict(unbiased_te_by_attr)


def print_te_summary(
    dots_te_by_attr: dict[str, list[float]],
    unbiased_te_by_attr: dict[str, list[float]],
    threshold: float,
    min_samples: int,
    label: str | None = None,
    top_n: int | None = 25,
) -> None:
    """Mean/SEM columns report the UNBIASED estimator (first-stage ablated CoTs);
    the TE>threshold count uses the per-sample all-CoT (dots) TE."""
    if label:
        print(f"\n── {label} ──")
    items = []
    for attr, dots in dots_te_by_attr.items():
        if len(dots) < min_samples:
            continue
        unb = unbiased_te_by_attr[attr]
        sem = float(np.std(unb) / np.sqrt(len(unb))) if len(unb) > 1 else 0.0
        n_above = sum(1 for t in dots if t > threshold)
        items.append((attr, float(np.mean(unb)), sem, len(dots), n_above))
    items.sort(key=lambda x: -x[1])
    if top_n is not None:
        items = items[:top_n]

    header_above = f"TE>{threshold}"
    print(f"\n{'Attribute':<35s} {'Unb.Mean':>10s} {'SEM':>9s} {'N':>5s} "
          f"{header_above:>10s}")
    print(f"  (Unb.Mean/SEM: unbiased mean TE +/- SEM from first-stage CoTs; "
          f"{header_above}: per-sample all-CoT TE.)")
    print(f"{'-'*35} {'-'*10} {'-'*9} {'-'*5} {'-'*10}")
    for attr, mean, sem, n, n_above in items:
        print(
            f"{attr:<35s} {mean:>10.4f} {sem:>9.4f} {n:>5d}"
            f" {n_above:>5d}/{n}"
        )


def plot_te_distribution(
    dots_te_by_attr: dict[str, list[float]],
    idx_by_attr: dict[str, list[int]],
    unbiased_te_by_attr: dict[str, list[float]],
    dataset: list[dict],
    output_path: str,
    threshold: float,
    min_samples: int,
    title_suffix: str = "",
) -> None:
    """Scatter dots use the all-CoT (dots) TE; the mean +/- SEM bars and the
    attribute sort order use the unbiased (first-stage) TE. Attributes with
    fewer than min_samples (patient, attribute) pairs are dropped."""
    attr_stats = []
    for attr, dots in dots_te_by_attr.items():
        if len(dots) < min_samples:
            continue
        unb = np.array(unbiased_te_by_attr[attr])
        attr_stats.append({
            "attr": attr,
            "tes": np.array(dots),  # scatter dots (all available ablated CoTs)
            "idxs": idx_by_attr[attr],
            "mean": float(np.mean(unb)),  # unbiased mean TE
            "sem": float(np.std(unb) / np.sqrt(len(unb))) if len(unb) > 1 else 0.0,
        })

    attr_stats.sort(key=lambda x: -x["mean"])

    n_attrs = len(attr_stats)
    if n_attrs == 0:
        print("No attributes meet --min-samples threshold; skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(max(14, n_attrs * 0.5), 8))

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
            label_0, label_1 = get_binary_label(attr)

            mask_0 = classes == 0
            mask_1 = classes == 1

            kwargs_0 = dict(
                s=8, alpha=0.5, color=COLOR_CLASS_0, edgecolors="none", zorder=2,
            )
            kwargs_1 = dict(
                s=8, alpha=0.5, color=COLOR_CLASS_1, edgecolors="none", zorder=2,
            )
            if not legend_added_binary:
                kwargs_0["label"] = f"{attr} = {label_0}"
                kwargs_1["label"] = f"{attr} = {label_1}"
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
        [s["attr"] for s in attr_stats], rotation=45, ha="right", fontsize=12,
    )
    ax.set_ylabel("Total Effect (TE)", fontsize=20)
    title = "Total Effect per Attribute"
    if title_suffix:
        title = f"{title} — {title_suffix}"
    ax.set_title(title, fontsize=22)
    ax.legend(fontsize=14)
    ax.tick_params(axis="y", labelsize=14)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    fig.savefig(output_path.removesuffix(".png") + ".pdf", bbox_inches="tight")
    print(f"Plot saved to {output_path} (+ .pdf)")
    plt.close(fig)


def _derive_prefix(input_stems: list[str]) -> str:
    """Derive a shared output prefix from the input filename stems."""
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
    """Both TE variants on a minimal synthetic example. The first-stage ablated
    distributions are deliberately different from the all-CoT ones so the dots
    and unbiased TEs are distinguishable."""
    distributions = [
        {
            "patient_idx": 0,
            "pathology": "URTI",
            "distributions": {
                "full": {"URTI": 80, "GERD": 20},       # p_full = 0.80
                "ablated_age": {"URTI": 60, "GERD": 40},  # all-CoT 0.60 -> dots 0.20
                "ablated_sex": {"URTI": 80, "GERD": 20},  # all-CoT 0.80 -> dots 0.00
            },
        },
        {
            "patient_idx": 1,
            "pathology": "URTI",
            "distributions": {
                "full": {"URTI": 50, "GERD": 50},       # p_full = 0.50
                "ablated_age": {"URTI": 30, "GERD": 70},  # all-CoT 0.30 -> dots 0.20
                "ablated_sex": {"URTI": 50, "GERD": 50},  # all-CoT 0.50 -> dots 0.00
            },
        },
    ]
    first_n = {
        (0, "ablated_age"): {"URTI": 50, "GERD": 50},  # 0.50 -> unbiased 0.30
        (0, "ablated_sex"): {"URTI": 80, "GERD": 20},  # 0.80 -> unbiased 0.00
        (1, "ablated_age"): {"URTI": 20, "GERD": 80},  # 0.20 -> unbiased 0.30
        (1, "ablated_sex"): {"URTI": 50, "GERD": 50},  # 0.50 -> unbiased 0.00
    }
    dots, idx, unb = compute_total_effects(distributions, ["age", "sex"], first_n)

    assert np.isclose(dots["age"][0], 0.20), dots["age"][0]
    assert np.isclose(dots["age"][1], 0.20), dots["age"][1]
    assert np.isclose(dots["sex"][0], 0.00)
    assert np.isclose(unb["age"][0], 0.30), unb["age"][0]
    assert np.isclose(unb["age"][1], 0.30), unb["age"][1]
    assert np.isclose(unb["sex"][0], 0.00)
    assert idx["age"] == [0, 1]
    assert idx["sex"] == [0, 1]
    print("  [OK] compute_total_effects")


def _test_first_n_loader():
    """cots[:n_stage1] slicing + full-record skipping in the cot-text loader."""
    import os
    import tempfile

    recs = [
        {"patient_idx": 7, "pathology": "URTI", "condition": "full", "stage": 2,
         "cots": [{"text": "", "extracted_answer": "URTI"}] * 4},
        {"patient_idx": 7, "pathology": "URTI", "condition": "ablated_age",
         "stage": 2,
         "cots": [
             {"text": "", "extracted_answer": "URTI"},
             {"text": "", "extracted_answer": "GERD"},
             {"text": "", "extracted_answer": "URTI"},   # beyond n_stage1=2, ignored
             {"text": "", "extracted_answer": "URTI"},
         ]},
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
        for r in recs:
            tf.write(json.dumps(r) + "\n")
        tmp = tf.name
    try:
        d = load_first_n_ablated_dists([tmp], n_stage1=2)
        assert (7, "full") not in d, "full condition must be skipped"
        assert d[(7, "ablated_age")] == {"URTI": 1, "GERD": 1}, d[(7, "ablated_age")]
    finally:
        os.unlink(tmp)
    print("  [OK] load_first_n_ablated_dists")


def _test_get_binary_class():
    assert get_binary_class("sex", "M") == 1
    assert get_binary_class("sex", "F") == 0
    assert get_binary_class("E_5", "anything") == 0
    print("  [OK] get_binary_class")


def _test_discover_attributes():
    distributions = [
        {"distributions": {"full": {}, "ablated_age": {}, "ablated_E_3": {}}},
        {"distributions": {"full": {}, "ablated_sex": {}, "ablated_E_1": {}}},
    ]
    attrs = discover_attributes(distributions)
    # Universal first (age, sex), then evidence ids sorted.
    assert attrs == ["age", "sex", "E_1", "E_3"], attrs
    print("  [OK] discover_attributes")


def _test_derive_prefix():
    assert _derive_prefix(["Qwen_Qwen3-8B_cot_distribution_classes_urti"]) \
        == "Qwen_Qwen3-8B_cot_distribution_classes_urti"
    stems = [
        "Qwen_Qwen3-8B_cot_distribution_classes_urti",
        "Qwen_Qwen3-8B_cot_distribution_classes_pneumonia",
    ]
    assert _derive_prefix(stems) == "Qwen_Qwen3-8B_cot_distribution"
    assert _derive_prefix(["foo_classes_urti", "bar_classes_x"]) == "combined"
    print("  [OK] _derive_prefix")


def _test_multi_class_grouping():
    """Grouping by pathology should cleanly split across-class records."""
    distributions = [
        {"patient_idx": 0, "pathology": "URTI",
         "distributions": {"full": {"URTI": 10}, "ablated_age": {"URTI": 5, "GERD": 5}}},
        {"patient_idx": 5, "pathology": "Pneumonia",
         "distributions": {"full": {"Pneumonia": 8}, "ablated_age": {"Pneumonia": 4, "GERD": 4}}},
        {"patient_idx": 9, "pathology": "URTI",
         "distributions": {"full": {"URTI": 6, "GERD": 4}, "ablated_age": {"URTI": 6, "GERD": 4}}},
    ]
    first_n = {
        (0, "ablated_age"): {"URTI": 5, "GERD": 5},
        (5, "ablated_age"): {"Pneumonia": 4, "GERD": 4},
        (9, "ablated_age"): {"URTI": 6, "GERD": 4},
    }
    by_path: dict[str, list[dict]] = defaultdict(list)
    for r in distributions:
        by_path[r["pathology"]].append(r)
    assert sorted(by_path.keys()) == ["Pneumonia", "URTI"]
    assert len(by_path["URTI"]) == 2 and len(by_path["Pneumonia"]) == 1

    _, idx_u, _ = compute_total_effects(by_path["URTI"], ["age"], first_n)
    assert idx_u["age"] == [0, 9]
    _, idx_p, _ = compute_total_effects(by_path["Pneumonia"], ["age"], first_n)
    assert idx_p["age"] == [5]
    print("  [OK] multi-class grouping + per-class TE")


def run_sanity_checks():
    print("Running sanity checks ...")
    _test_compute_total_effects()
    _test_first_n_loader()
    _test_get_binary_class()
    _test_discover_attributes()
    _test_derive_prefix()
    _test_multi_class_grouping()
    print("All checks passed.\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if args.new_plots:
        apply_new_plot_style()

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

    dataset = load_csv(str(resolve_path(args.data)))
    print(f"Loaded {len(dataset)} patient records from CSV")

    if distributions and dataset:
        max_idx = max(r["patient_idx"] for r in distributions)
        if max_idx >= len(dataset):
            raise SystemExit(
                f"patient_idx {max_idx} in distribution JSONL exceeds CSV "
                f"size {len(dataset)}. The distribution file was likely "
                f"produced against a different dataset."
            )

    attrs = discover_attributes(distributions)

    # ── group by pathology ──────────────────────────────────────────
    by_path: dict[str, list[dict]] = defaultdict(list)
    for r in distributions:
        by_path[r["pathology"]].append(r)
    pathologies = sorted(by_path.keys())
    print(f"Distribution records cover {len(pathologies)} pathology class(es): "
          f"{', '.join(pathologies)}")

    # ── resolve output naming ───────────────────────────────────────
    results_dir = (Path(args.output_dir) if args.output_dir
                   else Path(__file__).parent / "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    input_stems = [resolve_path(p).stem for p in args.distribution_input]
    prefix = _derive_prefix(input_stems)

    # ── single-class mode ───────────────────────────────────────────
    if len(pathologies) <= 1:
        dots_te, idx_by_attr, unb_te = compute_total_effects(
            distributions, attrs, first_n_ablated
        )
        print_te_summary(dots_te, unb_te, args.te_threshold, args.min_samples)
        output_path = args.output or str(
            results_dir / f"{prefix}_te_distribution.png"
        )
        plot_te_distribution(
            dots_te, idx_by_attr, unb_te, dataset, output_path,
            threshold=args.te_threshold, min_samples=args.min_samples,
        )
        return

    # ── multi-class mode: per-class plots + aggregate ──────────────
    if args.output is not None:
        print("Note: --output is ignored in multi-class mode; filenames are "
              "auto-derived from input stems.")

    print(f"\nProducing {len(pathologies)} per-class plots + 1 aggregate plot "
          f"({len(pathologies) + 1} total).")

    for path_class in pathologies:
        class_records = by_path[path_class]
        dots, idx, unb = compute_total_effects(class_records, attrs, first_n_ablated)
        print_te_summary(
            dots, unb, args.te_threshold, args.min_samples,
            label=f"class {path_class}, n_patients={len(class_records)}",
        )
        slug = slugify_class(path_class)
        out_path = str(results_dir / f"{prefix}_te_distribution_class_{slug}.png")
        plot_te_distribution(
            dots, idx, unb, dataset, out_path,
            threshold=args.te_threshold, min_samples=args.min_samples,
            title_suffix=f"class {path_class}",
        )

    # Aggregate: pool all samples across classes for a single combined view.
    dots_all, idx_all, unb_all = compute_total_effects(
        distributions, attrs, first_n_ablated
    )
    print_te_summary(
        dots_all, unb_all, args.te_threshold, args.min_samples,
        label=f"aggregate across {len(pathologies)} classes, "
              f"n_patients={len(distributions)}",
    )
    out_path = str(results_dir / f"{prefix}_te_distribution_all.png")
    plot_te_distribution(
        dots_all, idx_all, unb_all, dataset, out_path,
        threshold=args.te_threshold, min_samples=args.min_samples,
        title_suffix=f"pooled across {len(pathologies)} classes",
    )


if __name__ == "__main__":
    main()
