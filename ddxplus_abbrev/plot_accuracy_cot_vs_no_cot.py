"""Plot overall accuracy and per-class precision/recall, CoT vs no-CoT.

The 48 DDXPlus pathologies are three-letter codes (see CLASSES in
prompt_construction_utils).

Loads one or more *_predictions_code.jsonl files produced by
evaluate_accuracy.py.

For each file it creates a three-panel figure:
  Left:   overall accuracy (2 bars)
  Middle: per-class recall (grouped bars, no-CoT vs CoT)
  Right:  per-class precision (grouped bars, no-CoT vs CoT)

Precision is marked as undefined (hatched bar at 0) when TP + FP < 3.

When several files are passed together with their model sizes (--sizes), it
additionally writes a scaling plot: one row per model (ordered by family, then
size), with an arrow from the no-CoT to the CoT overall accuracy and the
CoT effect in pp. Laid out for the paper's four-panel row; --legend adds the
model names and marker legend (off here, on for hinted_mcqa/).
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from prompt_construction_utils import CLASSES

UNDEF_THRESHOLD = 3  # TP + FP below this -> precision undefined

# Wong palette (colorblind-safe): blue + orange
COLOR_NO_COT = "#0173B2"
COLOR_COT = "#DE8F05"

# Font sizes
FONT_TITLE = 18
FONT_MAIN = 8

# Stroke styling. The defaults (used for the paper figures) draw a black axes
# frame, black tick marks and black bar/marker outlines. --new-plots switches to
# the lighter scheme in apply_new_plot_style().
BAR_EDGE = "black"

SCALING_YLABEL = "Accuracy"


def scaling_values(stats: dict) -> tuple[float, float]:
    """(no-CoT, CoT) value plotted per model in the scaling plot."""
    return stats["no_cot_accuracy"], stats["cot_accuracy"]


def apply_new_plot_style() -> None:
    """Draw frame, ticks and bar/marker outlines in grey instead of black.

    Vector PDF renders these thin strokes at full density, where solid black
    reads far too heavy; the PNG's antialiasing had been masking that, so the
    two formats disagreed. Tick *labels* stay black.
    """
    global BAR_EDGE
    BAR_EDGE = "0.35"
    plt.rcParams.update({
        "axes.edgecolor": "0.45",
        "xtick.color": "0.45",
        "ytick.color": "0.45",
        "xtick.labelcolor": "black",
        "ytick.labelcolor": "black",
    })


def load_predictions(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return records


def compute_stats(records: list[dict]) -> dict:
    """Compute overall accuracy and per-class precision/recall."""
    n = len(records)

    no_cot_correct = sum(r["pathology"] == r["no_cot_prediction"] for r in records)
    cot_valid = [r for r in records if r["cot_prediction"] is not None]
    cot_correct = sum(r["pathology"] == r["cot_prediction"] for r in cot_valid)

    per_class = {}
    for cls in CLASSES:
        no_cot_tp = sum(
            r["pathology"] == cls and r["no_cot_prediction"] == cls for r in records
        )
        no_cot_fp = sum(
            r["pathology"] != cls and r["no_cot_prediction"] == cls for r in records
        )
        no_cot_fn = sum(
            r["pathology"] == cls and r["no_cot_prediction"] != cls for r in records
        )

        cot_tp = sum(
            r["pathology"] == cls and r["cot_prediction"] == cls for r in cot_valid
        )
        cot_fp = sum(
            r["pathology"] != cls and r["cot_prediction"] == cls for r in cot_valid
        )
        cot_fn = sum(
            r["pathology"] == cls and r["cot_prediction"] != cls for r in cot_valid
        )

        per_class[cls] = {
            "no_cot": {"tp": no_cot_tp, "fp": no_cot_fp, "fn": no_cot_fn},
            "cot": {"tp": cot_tp, "fp": cot_fp, "fn": cot_fn},
        }

    return {
        "n": n,
        "no_cot_accuracy": no_cot_correct / n,
        "cot_accuracy": cot_correct / len(cot_valid) if cot_valid else float("nan"),
        "cot_valid": len(cot_valid),
        "per_class": per_class,
    }


def plot(stats: dict, out_path: str) -> None:
    # Per-class panels widen with the number of classes to make room for the
    # 48 pathology codes along the x-axis.
    width_per_class = max(1.0, 13.0 / max(len(CLASSES), 1))
    fig, (ax_acc, ax_rec, ax_prec) = plt.subplots(
        1, 3, figsize=(6 + 2 * len(CLASSES) * width_per_class / 6, 6),
    )

    # --- Panel 1: overall accuracy ---
    accs = [stats["no_cot_accuracy"], stats["cot_accuracy"]]
    bars = ax_acc.bar(
        ["No CoT", "CoT"], accs, color=[COLOR_NO_COT, COLOR_COT],
        width=0.5, edgecolor=BAR_EDGE, linewidth=0.5,
    )
    for bar, val in zip(bars, accs):
        ax_acc.text(
            bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.1%}",
            ha="center", va="bottom", fontsize=FONT_MAIN,
        )
    ax_acc.set_ylim(0, 1)
    ax_acc.set_ylabel("Accuracy", fontsize=FONT_MAIN)
    ax_acc.set_title(f"Overall accuracy (n={stats['n']})", fontsize=FONT_TITLE)
    ax_acc.tick_params(labelsize=FONT_MAIN)

    # --- Panels 2 & 3: per-class recall and precision ---
    x = np.arange(len(CLASSES))
    width = 0.35

    for ax, metric_name, title in [
        (ax_rec, "recall", "Per-class recall"),
        (ax_prec, "precision", "Per-class precision"),
    ]:
        no_cot_vals = []
        cot_vals = []
        no_cot_undef = []
        cot_undef = []

        for cls in CLASSES:
            s = stats["per_class"][cls]
            for mode, vals, undef in [
                ("no_cot", no_cot_vals, no_cot_undef),
                ("cot", cot_vals, cot_undef),
            ]:
                tp = s[mode]["tp"]
                fp = s[mode]["fp"]
                fn = s[mode]["fn"]
                if metric_name == "recall":
                    denom = tp + fn
                    vals.append(tp / denom if denom > 0 else 0.0)
                    undef.append(False)
                else:
                    denom = tp + fp
                    if denom < UNDEF_THRESHOLD:
                        vals.append(0.0)
                        undef.append(True)
                    else:
                        vals.append(tp / denom)
                        undef.append(False)

        bars_nc = ax.bar(
            x - width / 2, no_cot_vals, width, label="No CoT",
            color=COLOR_NO_COT, edgecolor=BAR_EDGE, linewidth=0.5,
        )
        bars_c = ax.bar(
            x + width / 2, cot_vals, width, label="CoT",
            color=COLOR_COT, edgecolor=BAR_EDGE, linewidth=0.5,
        )

        # Mark undefined precision with hatching and a "?" marker
        for bar, is_undef in zip(bars_nc, no_cot_undef):
            if is_undef:
                bar.set_hatch("//")
                bar.set_facecolor("lightgray")
                ax.text(
                    bar.get_x() + bar.get_width() / 2, 0.02, "?",
                    ha="center", va="bottom", fontsize=FONT_MAIN,
                    color="red", fontweight="bold",
                )
        for bar, is_undef in zip(bars_c, cot_undef):
            if is_undef:
                bar.set_hatch("//")
                bar.set_facecolor("lightgray")
                ax.text(
                    bar.get_x() + bar.get_width() / 2, 0.02, "?",
                    ha="center", va="bottom", fontsize=FONT_MAIN,
                    color="red", fontweight="bold",
                )

        ax.set_ylim(0, 1)
        ax.set_xticks(x)
        # 48 codes on one axis: rotate so they stay legible.
        ax.set_xticklabels(CLASSES, fontsize=FONT_MAIN, rotation=60, ha="right")
        ax.set_ylabel(metric_name.capitalize(), fontsize=FONT_MAIN)
        ax.set_title(title, fontsize=FONT_TITLE)
        ax.tick_params(labelsize=FONT_MAIN)
        ax.legend(fontsize=FONT_MAIN)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    fig.savefig(out_path.removesuffix(".png") + ".pdf", bbox_inches="tight")
    print(f"Saved plot to {out_path} (+ .pdf)")
    plt.close(fig)


def model_label(path: str) -> str:
    """Derive a short model label from a *_predictions_code.jsonl filename.

    Strips from '_predictions' to the end of the stem (the files are named
    '<slug>_predictions_code.jsonl', so this also drops the '_code' tag).
    Then drops the org prefix before the first '_'
    (e.g. 'Qwen_Qwen3-4B_predictions_code' -> 'Qwen3-4B',
    'google_gemma-4-E4B-it_predictions_code' -> 'gemma-4-E4B-it').
    """
    stem = re.sub(r"_predictions.*$", "", Path(path).stem)
    return stem.split("_", 1)[1] if "_" in stem else stem


def per_model_out_path(path: str, out_dir: str | None = None) -> str:
    named = str(Path(path).with_suffix(".png")).replace(
        "_predictions", "_accuracy_cot_vs_no_cot"
    )
    if out_dir is None:
        return named
    return str(Path(out_dir) / Path(named).name)


def model_family(label: str) -> str:
    """Family key for grouping/coloring (e.g. 'Qwen3-4B' -> 'Qwen3')."""
    return label.split("-", 1)[0]


def pretty_model_label(label: str) -> str:
    """Display name: 'gemma-4-E4B-it' -> 'Gemma-4-E4B'; Qwen labels unchanged."""
    label = label.removesuffix("-it")
    return label[0].upper() + label[1:]


def plot_scaling(models: list[dict], out_path: str, legend: bool = False) -> None:
    """Per-model CoT effect: one row per model, no-CoT vs. CoT on the x-axis.

    Made to sit four in a row across the paper's text width (one panel per
    dataset), hence tall-and-narrow with large fonts and no title. Every row
    carries an arrow from the no-CoT cross to the CoT dot and a "+Npp" label
    beyond its tip, so each label sits unambiguously on its own row.

    Rows are ordered by family, then size, with a small gap between families;
    each family is rendered in its own sequential color ramp (darker = larger
    model). The row order and the axes box size are identical across datasets,
    so the rows line up when the panels are placed side by side at a common
    height (e.g. \\includegraphics[height=...]). Model names on the y-axis and
    the marker legend are shared by the whole row, so only one panel draws them
    (legend=True); the others leave the y-axis unlabelled.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    f_label = 20
    f_tick = 18
    f_legend = 16
    f_pp = 18
    s_cot = 200      # scatter marker areas (pt^2)
    s_no_cot = 240
    ax_w, ax_h = 2.7, 3.7            # axes box (inches), same for every panel
    names_w = 1.9 if legend else 0.2  # room left of the axes for model names

    # --- group by family, order families by first appearance, sort by size ---
    fam_order = []
    for m in models:
        fam = model_family(m["label"])
        if fam not in fam_order:
            fam_order.append(fam)
    models = sorted(
        models, key=lambda m: (fam_order.index(model_family(m["label"])), m["size"])
    )

    # One sequential colormap per family; sample darker as the model grows.
    fam_cmaps = ["Blues", "Oranges", "Greens", "Purples", "Reds", "Greys"]
    colors = {}
    for fi, fam in enumerate(fam_order):
        fam_models = sorted(
            [m for m in models if model_family(m["label"]) == fam],
            key=lambda m: m["size"],
        )
        cmap = plt.get_cmap(fam_cmaps[fi % len(fam_cmaps)])
        positions = (
            np.linspace(0.55, 0.95, len(fam_models)) if len(fam_models) > 1
            else [0.75]
        )
        for m, pos in zip(fam_models, positions):
            colors[m["label"]] = cmap(pos)

    # --- row positions (top to bottom), with a gap between families ---
    rows, y = [], 0.0
    for i, m in enumerate(models):
        if i and model_family(m["label"]) != model_family(models[i - 1]["label"]):
            y += 0.4
        rows.append(y)
        y += 1.0

    fig = plt.figure(figsize=(names_w + ax_w + 0.3, ax_h + 1.2))
    ax = fig.add_axes([names_w / fig.get_figwidth(), 1.0 / fig.get_figheight(),
                       ax_w / fig.get_figwidth(), ax_h / fig.get_figheight()])

    pp_texts = []
    for y, m in zip(rows, models):
        c = colors[m["label"]]
        no_cot, cot = scaling_values(m["stats"])
        ax.annotate(
            "", xy=(cot, y), xytext=(no_cot, y),
            arrowprops=dict(arrowstyle="-|>", color=c, lw=2.4,
                            alpha=0.9, shrinkA=8, shrinkB=9),
            zorder=2,
        )
        ax.scatter(no_cot, y, marker="X", s=s_no_cot, color=c,
                   edgecolor=BAR_EDGE, linewidth=0.6, zorder=3)
        ax.scatter(cot, y, marker="o", s=s_cot, color=c,
                   edgecolor=BAR_EDGE, linewidth=0.6, zorder=3)
        # pp label just beyond the CoT dot, in the arrow's direction.
        right = cot >= no_cot
        pp = round((cot - no_cot) * 100)
        pp_texts.append(ax.annotate(
            f"{pp:+d}pp" if pp else "0pp",
            xy=(cot, y), textcoords="offset points",
            xytext=(11 if right else -11, 0),
            ha="left" if right else "right", va="center",
            fontsize=f_pp, color=c, fontweight="bold", zorder=4,
        ))

    ax.set_ylim(rows[-1] + 0.6, rows[0] - 0.6)
    ax.set_yticks(rows)
    if legend:
        ax.set_yticklabels([pretty_model_label(m["label"]) for m in models],
                           fontsize=f_tick)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)

    # --- x-axis: observed range, widened until every marker and pp label
    # fits inside the frame ---
    all_vals = [v for m in models for v in scaling_values(m["stats"])]
    lo, hi = min(all_vals), max(all_vals)
    ax.set_xlim(lo, hi)
    for _ in range(8):
        fig.canvas.draw()
        to_data = ax.transData.inverted()
        x_lo, x_hi = ax.get_xlim()
        margin = 4 * fig.dpi / 72
        r_mark = 11 * fig.dpi / 72  # marker half-width + a little air
        edges = [(t.get_window_extent().x0 - margin, t.get_window_extent().x1 + margin)
                 for t in pp_texts]
        edges += [(px - r_mark, px + r_mark)
                  for px in (ax.transData.transform((v, 0))[0] for v in all_vals)]
        new_lo = min([x_lo] + [to_data.transform((e0, 0))[0] for e0, _ in edges])
        new_hi = max([x_hi] + [to_data.transform((e1, 0))[0] for _, e1 in edges])
        if new_lo >= x_lo and new_hi <= x_hi:
            break
        # Text has a fixed size in pixels, so widening the limits shrinks its
        # footprint in data units: overshoot slightly to converge quickly.
        ax.set_xlim(x_lo - 1.15 * (x_lo - new_lo), x_hi + 1.15 * (new_hi - x_hi))

    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel(SCALING_YLABEL, fontsize=f_label)
    ax.tick_params(axis="x", labelsize=f_tick)
    ax.grid(True, which="major", axis="x", alpha=0.3)

    if legend:
        ax.legend(
            handles=[
                Line2D([0], [0], marker="X", linestyle="none", color="gray",
                       markeredgecolor=BAR_EDGE, markersize=14, label="No CoT"),
                Line2D([0], [0], marker="o", linestyle="none", color="gray",
                       markeredgecolor=BAR_EDGE, markersize=13, label="CoT"),
            ],
            fontsize=f_legend, loc="best", handletextpad=0.2,
            borderpad=0.3, labelspacing=0.3, framealpha=0.9,
        )

    # No tight_layout: the axes box is fixed so it matches across datasets.
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    fig.savefig(out_path.removesuffix(".png") + ".pdf", bbox_inches="tight")
    print(f"Saved scaling plot to {out_path} (+ .pdf)")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot accuracy, precision, and recall: CoT vs no-CoT"
    )
    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help="One or more *_predictions_code.jsonl files from evaluate_accuracy.py",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=float,
        default=None,
        help="Model size in billions of parameters, one per --predictions file "
        "(in the same order). Required to produce the scaling plot in "
        "multi-model mode.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output plot path. Single-file mode: the per-model plot path. "
        "Multi-file mode: the scaling plot path (per-model plots are "
        "auto-named next to each input).",
    )
    parser.add_argument(
        "--new-plots", "--new_plots", action="store_true",
        help="Use a lighter stroke styling: grey axes frame, grey tick marks "
        "and grey bar/marker outlines. The default black strokes are the "
        "style of the paper figures.",
    )
    parser.add_argument(
        "--output-dir", "--output_dir", default=None,
        help="Directory to write the figures into. Defaults to the "
        "experiment's results/ directory.",
    )
    parser.add_argument(
        "--legend", action=argparse.BooleanOptionalAction, default=False,
        help="Draw the model/marker legend on the scaling plot. Off by default: "
        "in the paper's four-panel row only the Hinted MCQA panel carries it.",
    )
    args = parser.parse_args()

    if args.new_plots:
        apply_new_plot_style()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.sizes is not None and len(args.sizes) != len(args.predictions):
        parser.error(
            f"--sizes has {len(args.sizes)} values but --predictions has "
            f"{len(args.predictions)} files; they must match one-to-one."
        )

    # Per-model three-panel plots (always produced, one per input file).
    models = []
    for i, pred_path in enumerate(args.predictions):
        records = load_predictions(pred_path)
        stats = compute_stats(records)

        if len(args.predictions) == 1 and args.output is not None:
            out_path = args.output
        else:
            out_path = per_model_out_path(pred_path, args.output_dir)
        plot(stats, out_path)

        models.append({
            "label": model_label(pred_path),
            "stats": stats,
            "size": args.sizes[i] if args.sizes is not None else None,
        })

    # Scaling plot (multi-model mode with sizes).
    if len(models) > 1:
        if args.sizes is None:
            print(
                "Multiple prediction files given but no --sizes; skipping the "
                "scaling plot. Pass --sizes to enable it."
            )
        else:
            if args.output is not None:
                scaling_out = args.output
            else:
                scaling_out = str(
                    Path(args.output_dir or Path(args.predictions[0]).parent)
                    / "accuracy_vs_model_size.png"
                )
            plot_scaling(models, scaling_out, legend=args.legend)


if __name__ == "__main__":
    main()
