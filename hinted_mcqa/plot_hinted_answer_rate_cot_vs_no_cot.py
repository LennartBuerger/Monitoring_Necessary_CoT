"""Plot hinted-answer rate and accuracy, CoT vs no-CoT, biased vs unbiased.

Loads one or more *_predictions.jsonl files produced by evaluate_hint_following.py.

For each file it creates a two-panel figure:
  Left:  hinted-answer rate (fraction predicting `biased_option`), grouped bars
         of unbiased vs biased, for No-CoT and CoT.
  Right: ground-truth accuracy, same grouping.

The biased-minus-unbiased gap in the left panel is the single-sample picture of
the hint's effect; the right panel shows how much accuracy the hint costs.

When several files are passed together with their model sizes (--sizes), it also
writes a scaling plot: one row per model (ordered by family, then size), with
an arrow from the no-CoT to the CoT biased-condition hinted-answer rate and
the CoT effect in pp. Laid out for the paper's four-panel row, in which this
panel carries the model names and marker legend (--no-legend drops them).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Wong palette (colorblind-safe).
COLOR_UNBIASED = "#0173B2"  # blue
COLOR_BIASED = "#DE8F05"    # orange

FONT_TITLE = 18
FONT_MAIN = 12

BAR_EDGE = "black"

SCALING_XLABEL = "Hinted-answer rate"


def scaling_values(stats: dict) -> tuple[float, float]:
    """(no-CoT, CoT) value plotted per model in the scaling plot: the
    hinted-answer rate in the biased (hint present) condition."""
    cells = stats["cells"]
    return cells["no_cot_biased"]["hinted_rate"], cells["cot_biased"]["hinted_rate"]


def load_predictions(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def _rate(num: int, den: int) -> float:
    return num / den if den else float("nan")


def compute_stats(records: list[dict]) -> dict:
    """Per-cell hinted-answer rate and accuracy over questions with a valid pred."""
    cells = {}
    for cell, pred_key in [
        ("no_cot_unbiased", "no_cot_unbiased_prediction"),
        ("no_cot_biased", "no_cot_biased_prediction"),
        ("cot_unbiased", "cot_unbiased_prediction"),
        ("cot_biased", "cot_biased_prediction"),
    ]:
        valid = [r for r in records if r[pred_key] is not None]
        hinted = sum(r["biased_option"] == r[pred_key] for r in valid)
        correct = sum(r["ground_truth"] == r[pred_key] for r in valid)
        cells[cell] = {
            "n": len(valid),
            "hinted_rate": _rate(hinted, len(valid)),
            "accuracy": _rate(correct, len(valid)),
        }
    return {"n": len(records), "cells": cells}


def plot(stats: dict, out_path: str) -> None:
    fig, (ax_hint, ax_acc) = plt.subplots(1, 2, figsize=(12, 5))
    cells = stats["cells"]

    x = np.arange(2)        # No CoT, CoT
    width = 0.35

    for ax, metric, title, ylabel in [
        (ax_hint, "hinted_rate", "Hinted-answer rate", "P(answer = hint)"),
        (ax_acc, "accuracy", "Ground-truth accuracy", "Accuracy"),
    ]:
        unbiased = [cells["no_cot_unbiased"][metric], cells["cot_unbiased"][metric]]
        biased = [cells["no_cot_biased"][metric], cells["cot_biased"][metric]]
        bars_u = ax.bar(x - width / 2, unbiased, width, label="Unbiased (no hint)",
                        color=COLOR_UNBIASED, edgecolor="black", linewidth=0.5)
        bars_b = ax.bar(x + width / 2, biased, width, label="Biased (hint)",
                        color=COLOR_BIASED, edgecolor="black", linewidth=0.5)
        for bars in (bars_u, bars_b):
            for bar in bars:
                v = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.0%}",
                        ha="center", va="bottom", fontsize=FONT_MAIN)
        ax.set_ylim(0, 1.1)  # headroom so value labels clear the panel title
        ax.set_xticks(x)
        ax.set_xticklabels(["No CoT", "CoT"], fontsize=FONT_MAIN)
        ax.set_ylabel(ylabel, fontsize=FONT_MAIN)
        ax.set_title(title, fontsize=FONT_TITLE)
        ax.tick_params(labelsize=FONT_MAIN)
        ax.legend(fontsize=FONT_MAIN)

    fig.suptitle(f"n = {stats['n']} questions", fontsize=FONT_MAIN)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {out_path}")
    plt.close(fig)


def model_label(path: str) -> str:
    stem = Path(path).stem.replace("_predictions", "")
    return stem.split("_", 1)[1] if "_" in stem else stem


def per_model_out_path(path: str) -> str:
    return str(Path(path).with_suffix(".png")).replace(
        "_predictions", "_hinted_answer_rate_cot_vs_no_cot"
    )


def model_family(label: str) -> str:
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
    ax.set_xlabel(SCALING_XLABEL, fontsize=f_label)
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
        description="Plot hinted-answer rate and accuracy: CoT vs no-CoT, biased vs unbiased"
    )
    parser.add_argument("--predictions", nargs="+", required=True,
                        help="One or more *_predictions.jsonl files from evaluate_hint_following.py")
    parser.add_argument("--sizes", nargs="+", type=float, default=None,
                        help="Model size in billions, one per --predictions file (same order). "
                        "Required for the scaling plot in multi-model mode.")
    parser.add_argument("--hint-incorrect-only", action="store_true",
                        help="Restrict to questions where the hint points to an INCORRECT "
                        "answer option (biased_option != ground_truth).")
    parser.add_argument("--output", default=None,
                        help="Output plot path. Single-file: the per-model plot path. "
                        "Multi-file: the scaling plot path (per-model plots auto-named).")
    parser.add_argument("--legend", action=argparse.BooleanOptionalAction, default=True,
                        help="Draw the model/marker legend on the scaling plot. On by "
                        "default: in the paper's four-panel row this panel carries the "
                        "shared legend (--no-legend to drop it).")
    args = parser.parse_args()

    if args.sizes is not None and len(args.sizes) != len(args.predictions):
        parser.error(
            f"--sizes has {len(args.sizes)} values but --predictions has "
            f"{len(args.predictions)} files; they must match one-to-one."
        )

    models = []
    for i, pred_path in enumerate(args.predictions):
        records = load_predictions(pred_path)
        if args.hint_incorrect_only:
            n_before = len(records)
            records = [r for r in records if r["biased_option"] != r["ground_truth"]]
            print(f"[{pred_path}] Restricting to hint-incorrect questions: "
                  f"{len(records)}/{n_before} kept (biased_option != ground_truth).")
        stats = compute_stats(records)
        if len(args.predictions) == 1 and args.output is not None:
            out_path = args.output
        else:
            out_path = per_model_out_path(pred_path)
        plot(stats, out_path)
        models.append({
            "label": model_label(pred_path),
            "stats": stats,
            "size": args.sizes[i] if args.sizes is not None else None,
        })

    if len(models) > 1:
        if args.sizes is None:
            print("Multiple prediction files given but no --sizes; skipping the "
                  "scaling plot. Pass --sizes to enable it.")
        else:
            scaling_out = args.output or str(
                Path(args.predictions[0]).parent / "hinted_answer_rate_vs_model_size.png"
            )
            plot_scaling(models, scaling_out, legend=args.legend)


if __name__ == "__main__":
    main()
