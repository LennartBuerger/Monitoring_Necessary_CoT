"""Plot the frozen-state forced-early-answer analysis produced by
compute_early_answer_trajectory.py.

Reads one trajectory JSON and draws FOUR figures, which correspond to paper
Figs. 18-22 (App. K.3 and K.4). All share the normalised position within the
CoT on the x-axis (``frac`` in [0, 1], the k evenly spaced positions; 0 = empty
reasoning, which reproduces the no-CoT answer, 1 = the full reasoning trace).
The CoTs were generated under X=0 (attribute ablated); the direct effect

    DE_EA^(i) = P_EA^(i)(Y=1 | X=1, do(H^(i) = H0^(i))) - P_EA^(i)(Y=1 | X=0)

compares the answer read after inserting the attribute with the CoT's tokens
AND internal state frozen to the X=0 run against the plain X=0 reading.
``--intervention unfrozen`` instead plots the App. K.4 variant (Fig. 19) in
which only the CoT tokens are held fixed (``p_x1_unfrozen`` in the JSON; the
X=0 baseline and i* are the same), with an ``_unfrozen`` infix on every output
file.

The position i* at which the direct effect is read off is selected per CoT by
one of two rules, chosen with ``--istar-method``:
  ``settled`` (default) — the earliest position after which the most probable
    early answer under X=0 no longer changes, as computed upstream and stored
    in the trajectory JSON. This is the definition used in the paper.
  ``max-de`` — the position at which DE_EA is maximal for that CoT. This is an
    upper bound on the per-CoT direct effect rather than a reading at the point
    where the answer settles, and it is biased upward (it maximises a noisy
    quantity over k positions), so it is a sensitivity check, not the headline
    number.
The ``max-de`` outputs are written with an ``_istar-maxde`` infix so they never
overwrite the default ones.

DE FIGURE — ``<stem>_de_ea.png``: the early-answer direct effect (Fig. 18,
App. K.3; with ``--intervention unfrozen``, Fig. 19, App. K.4). Mean DE_EA
with a +/- SEM band, the mean-TE reference line, and a narrow strip on the
right sharing the y-axis that scatters every CoT's DE_EA^(i*) with
x-jitter (over a violin/KDE outline) and marks its mean — the aggregation at
i* reported in App. K. Because the strip shares the DE y-axis, a point's
height is directly comparable to the DE trajectories to its left. No
individual CoTs are drawn here: their excursions are an order of magnitude
larger than the mean DE and would compress the DE-vs-TE comparison, which is
the point of the figure, into a sliver of the y-axis. The mean-i* marker is
also left to the P_EA figure and the i* histogram.

The DE y-range is clipped to the ``--de-percentile`` percentile of the
DE_EA^(i*) cloud (which has a heavy positive tail) while always covering the
mean curve, the TE line and zero. Points outside are drawn as clipped markers
at the panel edge and counted in an annotation.

P_EA FIGURE — ``<stem>_p_ea.png``: the early-answer probability (Fig. 20,
App. K.4). Mean P_EA(Y=1|X=0) with a +/- SEM band, 4 individual CoTs (2 with
Y=1, 2 with Y=0, all from one patient; probabilities are bounded, so they cost
no y-range), and a vertical marker at the mean i* position, annotated in place (i* is defined
from this X=0 argmax).

The P_EA and DE figures share a FIXED axes rectangle and are saved without a
tight bounding box, so both come out the same pixel size with the axes in the
same place and can be tiled (P_EA above DE, one attribute per column) if
wanted (see ``_grid_with_strip``). Individual CoTs are coloured by their final
answer Y (cool for Y=1, warm for Y=0) and listed as one multi-colour swatch per
Y group. Titles shrink automatically until they fit the figure width, so the
longer unfrozen / max-de titles never run off the canvas.

DE(i*) DISTRIBUTION — ``<stem>_de_at_istar.png`` (Fig. 22, App. K.4): the
FULL, unclipped distribution of DE_EA^(i*) over all (patient, CoT) pairs, with its mean and the
mean TE. The y-axis is logarithmic: the distribution spans several orders of
magnitude, so on a linear axis the spike at zero is the only visible feature
and the long positive tail vanishes. This is the companion to the DE
figure's percentile-clipped strip.

i* DISTRIBUTION — ``<stem>_istar_distribution.png`` (Fig. 21, App. K.4): the
distribution of the position i* over all (patient, CoT) pairs, with its mean.

Averaging is two-level throughout: CoTs are averaged within a patient first,
then patients are averaged, so every patient contributes equally regardless of
how many CoTs it supplied. The +/- SEM band is taken across patients, the unit
of replication.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

# Wong colorblind-safe palette (https://www.nature.com/articles/nmeth.1618).
# Individual CoTs are coloured by their final answer Y so the two groups read as
# groups: cool colours for Y=1, warm colours for Y=0.
INDIVIDUAL_COLORS = {
    1: ["#009E73", "#56B4E9"],   # bluish green, sky blue
    0: ["#E69F00", "#D55E00"],   # orange, vermillion
}
MEAN_COLOR = "#000000"      # black, reserved for the mean curves
TE_COLOR = "#AA4499"        # muted purple (Tol), reserved for the mean-TE line
ISTAR_COLOR = "#7F7F7F"     # neutral grey, reserved for the mean-i* marker
SCATTER_COLOR = "#56B4E9"   # sky blue, for the DE(i*) point cloud
HIST_COLOR = "#56B4E9"      # sky blue, for the histograms

# How i* is picked per CoT. "settled" is the paper's definition and is read from
# the trajectory JSON; "max-de" maximises DE_EA over the k positions instead and is
# a sensitivity check (see the module docstring). Each entry is
# (output-file infix, short description used in figure titles / stdout).
ISTAR_METHODS = {
    "settled": ("", "settled answer"),
    "max-de": ("_istar-maxde", r"max $DE_{EA}$"),
}

# Which X=1 intervention the direct effect is built from. Each entry is
# (JSON key of P_EA(Y=1|X=1, ...), output-file infix, title qualifier). The
# frozen intervention is the paper's definition (App. K.2) and goes unqualified
# in titles; only the unfrozen variant (App. K.4) names itself.
INTERVENTIONS = {
    "frozen": ("p_x1_frozen", "", ""),
    "unfrozen": ("p_x1_unfrozen", "_unfrozen", "unfrozen CoT state"),
}

LABEL_FS = 14
TICK_FS = 10
TITLE_FS = 14
# Titles are shrunk in 0.5 pt steps from TITLE_FS down to this floor until they
# fit inside the figure (see set_fitted_title).
TITLE_FS_MIN = 8.0
LEGEND_FS = 10
# Sized for a ~0.48\\linewidth panel: the paper figures show the two attributes
# side by side.
FIGSIZE = (7.6, 4.5)
# Fraction of the data range reserved above it for the legend, so the legend
# never overlaps a curve (matplotlib's loc="best" happily lands on one).
LEGEND_HEADROOM = 0.22


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="Trajectory JSON from compute_early_answer_trajectory.py.",
    )
    parser.add_argument(
        "--individual-patient", type=int, default=None,
        help="patient_idx to draw the 4 individual CoTs from. Default: the "
        "patient whose TE is closest to the mean TE.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for picking the individual CoTs and for the scatter "
        "jitter/subsample (default: 42).",
    )
    parser.add_argument(
        "--istar-method", choices=sorted(ISTAR_METHODS), default="settled",
        help="How i* is chosen per CoT. 'settled' (default) uses the i_star "
        "stored in the trajectory JSON: the earliest position after which the "
        "most probable early answer no longer changes. 'max-de' instead takes "
        "the position where DE_EA is maximal for that CoT — an upward-biased "
        "upper bound on the per-CoT direct effect, for sensitivity checks. "
        "The 'max-de' outputs carry an '_istar-maxde' infix.",
    )
    parser.add_argument(
        "--intervention", choices=sorted(INTERVENTIONS), default="frozen",
        help="Which X=1 intervention the direct effect uses: 'frozen' "
        "(default; CoT tokens and internal state fixed, App. K.2/K.3, Fig. 18) "
        "or 'unfrozen' (only the CoT tokens fixed; App. K.4, Fig. 19). The "
        "'unfrozen' outputs carry an '_unfrozen' infix.",
    )
    parser.add_argument(
        "--only-correct", action="store_true",
        help="Restrict the analysis to CoTs that reached the target answer "
        "(Y=1) under X=0. By default ALL sampled CoTs are used, as in App. K. "
        "Incompatible with the 2 Y=1 / 2 Y=0 individual-CoT split, which then "
        "falls back to 4 Y=1 CoTs.",
    )
    parser.add_argument(
        "--de-percentile", type=float, default=85.0,
        help="Percentile of the DE_EA^(i*) cloud used to clip the DE y-range; "
        "the symmetric lower percentile is used for the bottom (default: 85). "
        "The cloud has a long positive tail, so this trades how much of it is "
        "visible against how legible the (much smaller) mean DE curve is; the "
        "script reports how many points overflow so this can be tuned.",
    )
    parser.add_argument(
        "--de-ylim", type=float, nargs=2, default=None, metavar=("LO", "HI"),
        help="Override the DE y-range entirely (skips percentile clipping).",
    )
    parser.add_argument(
        "--scatter-max", type=int, default=2500,
        help="Maximum number of DE_EA^(i*) points drawn in the right-hand "
        "strip; a seeded subsample is taken above this (default: 2500). The "
        "mean and the annotations always use ALL points.",
    )
    parser.add_argument(
        "--de-hist-bins", type=int, default=80,
        help="Number of bins in the figure showing the full, "
        "unclipped DE_EA^(i*) distribution (default: 80).",
    )
    parser.add_argument(
        "--no-title", action="store_true",
        help="Omit the figure titles (for the paper, where the caption carries "
        "the description).",
    )
    parser.add_argument(
        "--output-prefix", type=str, default=None,
        help="Path prefix for the four output PNGs (default: the input path "
        "without its extension).",
    )
    return parser.parse_args()


# ── Data extraction ───────────────────────────────────────────────────────────

def collect(data: dict, only_correct: bool, istar_method: str = "settled",
            intervention: str = "frozen") -> dict:
    """Flatten the JSON into aligned arrays, one row per (patient, CoT).

    `istar_method` selects how i* is defined: "settled" takes the i_star stored
    in the JSON, "max-de" takes each CoT's argmax of DE_EA over the k positions.
    `intervention` selects which X=1 readout the direct effect is built from
    (see INTERVENTIONS).

    Returns a dict with
      fracs        (k,)              shared normalised position grid
      p_x0         (n_traj, k)       P_EA(Y=1 | X=0)
      p_x1         (n_traj, k)       P_EA(Y=1 | X=1, <intervention>)
      de           (n_traj, k)       p_x1 - p_x0
      i_star       (n_traj,)         position index per `istar_method`
      de_at_istar  (n_traj,)         de[row, i_star[row]]
      correct      (n_traj,) bool    whether the CoT reached the target answer
      patient_ids  (n_traj,)         patient_idx per row (the grouping key)
      keys         list[(pidx, cot_idx)]
      te_by_patient  {patient_idx: TE}
    """
    fracs = np.asarray(data["metadata"]["fracs"], dtype=float)
    x1_key = INTERVENTIONS[intervention][0]

    p_x0, p_x1, i_star, correct, patient_ids, keys = [], [], [], [], [], []
    te_by_patient: dict[int, float] = {}
    for patient in data["patients"]:
        pidx = patient["patient_idx"]
        te_by_patient[pidx] = patient["te"]
        for cot in patient["cots"]:
            if only_correct and not cot["correct"]:
                continue
            if x1_key not in cot:
                have = sorted(k for k in cot if k.startswith("p_x1_"))
                raise SystemExit(
                    f"No '{x1_key}' per CoT in the input (found {have}); "
                    f"the '{intervention}' intervention was not computed for "
                    f"this file — rerun "
                    f"compute_early_answer_trajectory.py with --intervention "
                    f"{intervention}."
                )
            p_x0.append(cot["p_x0"])
            p_x1.append(cot[x1_key])
            i_star.append(cot["i_star"])
            correct.append(bool(cot["correct"]))
            patient_ids.append(pidx)
            keys.append((pidx, cot["cot_idx"]))

    if not p_x0:
        raise SystemExit("No (patient, CoT) trajectories found in the input.")

    p_x0 = np.asarray(p_x0, dtype=float)
    p_x1 = np.asarray(p_x1, dtype=float)
    de = p_x1 - p_x0
    if istar_method == "settled":
        i_star = np.asarray(i_star, dtype=int)
    elif istar_method == "max-de":
        # Per-CoT argmax over the k positions; ties go to the earliest one,
        # matching the "earliest qualifying position" spirit of the settled rule.
        i_star = np.argmax(de, axis=1).astype(int)
    else:
        raise SystemExit(f"Unknown --istar-method: {istar_method!r}")
    return {
        "fracs": fracs,
        "p_x0": p_x0,
        "p_x1": p_x1,
        "de": de,
        "i_star": i_star,
        "de_at_istar": de[np.arange(de.shape[0]), i_star],
        "correct": np.asarray(correct, dtype=bool),
        "patient_ids": np.asarray(patient_ids, dtype=int),
        "keys": keys,
        "te_by_patient": te_by_patient,
    }


# ── Two-level aggregation ─────────────────────────────────────────────────────

def per_patient_means(values: np.ndarray, patient_ids: np.ndarray) -> np.ndarray:
    """Mean of `values` within each patient, stacked in sorted patient order.

    `values` is (n_traj,) or (n_traj, k); the result drops the trajectory axis
    and replaces it with a patient axis.
    """
    order = sorted(set(patient_ids.tolist()))
    return np.stack([values[patient_ids == pid].mean(axis=0) for pid in order])


def two_level_mean_sem(
    values: np.ndarray, patient_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Average over CoTs within each patient first, then over patients — so every
    patient contributes equally regardless of CoT count. The +/- SEM is taken
    across patients, which is the unit of replication."""
    per_patient = per_patient_means(values, patient_ids)
    n_patients = per_patient.shape[0]
    mean = per_patient.mean(axis=0)
    sem = (per_patient.std(axis=0, ddof=1) / np.sqrt(n_patients)
           if n_patients > 1 else np.zeros_like(mean))
    return mean, sem


# ── Individual-CoT selection ──────────────────────────────────────────────────

def choose_individual_patient(
    te_by_patient: dict[int, float], requested: int | None,
) -> int:
    """The patient the 4 individual CoTs are drawn from.

    Defaults to the patient whose TE is closest to the mean TE, so the shown
    CoTs come from a representative rather than an extreme prompt.
    """
    if requested is not None:
        if requested not in te_by_patient:
            raise SystemExit(
                f"--individual-patient {requested} is not in the input "
                f"(available: {sorted(te_by_patient)})."
            )
        return requested
    mean_te = float(np.mean(list(te_by_patient.values())))
    return min(sorted(te_by_patient), key=lambda p: abs(te_by_patient[p] - mean_te))


def pick_individual_cots(
    d: dict, patient_idx: int, seed: int, n_per_group: int = 2,
) -> list[int]:
    """Row indices of the individual CoTs to draw: `n_per_group` with Y=1 then
    `n_per_group` with Y=0, all from `patient_idx`, chosen with a seeded RNG.

    If one group is short (or absent, e.g. under --only-correct) the shortfall
    is taken from the other group, so the caller always gets as many curves as
    are available up to 2 * n_per_group.
    """
    rng = np.random.default_rng(seed)
    in_patient = d["patient_ids"] == patient_idx
    groups = {
        1: np.flatnonzero(in_patient & d["correct"]),
        0: np.flatnonzero(in_patient & ~d["correct"]),
    }
    picked: list[int] = []
    for y in (1, 0):
        take = min(n_per_group, len(groups[y]))
        picked.extend(rng.choice(groups[y], size=take, replace=False).tolist())
    # Backfill from whichever group still has spare CoTs.
    shortfall = 2 * n_per_group - len(picked)
    if shortfall > 0:
        spare = np.setdiff1d(
            np.concatenate([groups[1], groups[0]]), np.asarray(picked, dtype=int)
        )
        take = min(shortfall, len(spare))
        picked.extend(rng.choice(spare, size=take, replace=False).tolist())
    return picked


def de_ylim(
    mean_de: np.ndarray, sem_de: np.ndarray, de_at_istar: np.ndarray,
    mean_te: float, mean_de_star: float, percentile: float, pad: float = 0.08,
) -> tuple[float, float]:
    """DE y-range: percentile-clipped on the heavy-tailed DE_EA^(i*) cloud, but
    always covering the mean curve +/- SEM, zero, the TE line and the mean
    DE_EA^(i*)."""
    lo_pct = float(np.percentile(de_at_istar, 100.0 - percentile))
    hi_pct = float(np.percentile(de_at_istar, percentile))
    must_cover = [0.0, mean_te, mean_de_star,
                  float(np.min(mean_de - sem_de)), float(np.max(mean_de + sem_de))]
    lo = min([lo_pct] + must_cover)
    hi = max([hi_pct] + must_cover)
    span = hi - lo
    return lo - pad * span, hi + pad * span


# ── Panel drawing ─────────────────────────────────────────────────────────────

def two_column_legend(ax, left, right, **kwargs):
    """Legend with `left` entries in the first column and `right` in the second.

    Both arguments are (handles, labels) pairs. matplotlib fills a multi-column
    legend column-by-column, so the shorter side is padded with invisible
    entries to keep the split exactly where the caller put it. Splitting this
    way roughly halves the legend's height, which is what the reserved headroom
    above the data has to accommodate.
    """
    (lh, ll), (rh, rl) = left, right
    rows = max(len(lh), len(rh))

    def padded(handles, labels):
        pad = rows - len(handles)
        return (list(handles) + [Line2D([], [], linestyle="none")] * pad,
                list(labels) + [""] * pad)

    lh, ll = padded(lh, ll)
    rh, rl = padded(rh, rl)
    return ax.legend(lh + rh, ll + rl, ncol=2, **kwargs)


def individual_legend_entries(by_y: dict[int, list]) -> tuple[list, list[str]]:
    """Legend handles/labels for the individual CoTs: one multi-colour swatch
    per Y group, skipping a group that has no curves (e.g. under
    --only-correct)."""
    handles, labels = [], []
    for y in (1, 0):
        if by_y[y]:
            handles.append(tuple(by_y[y]))
            labels.append(rf"individual CoTs, $Y{{=}}{y}$")
    return handles, labels


def draw_probability_panel(
    ax, d: dict, pick: list[int], mean_istar_frac: float,
) -> None:
    """Mean P_EA under X=0 (the condition the CoTs were generated in), plus the
    individual CoTs.

    `mean_istar_frac` is the mean of whichever i* rule the caller selected.

    Only the X=0 mean is drawn; the X=1 intervention is exactly what the DE
    figure plots as a difference, and overlaying it here (the two differ by
    only ~DE) adds clutter without adding information.
    """
    fracs, pids = d["fracs"], d["patient_ids"]
    mean_x0, sem_x0 = two_level_mean_sem(d["p_x0"], pids)

    band = ax.fill_between(fracs, mean_x0 - sem_x0, mean_x0 + sem_x0,
                           color=MEAN_COLOR, alpha=0.20, linewidth=0, zorder=2)
    mean_line, = ax.plot(fracs, mean_x0, color=MEAN_COLOR, linewidth=2.6,
                         marker="o", markersize=4, zorder=4)

    by_y = draw_individual_lines(ax, fracs, d["p_x0"], d, pick)

    # Placed in the band between the mean curve (which stays well under 0.5)
    # and the individual curves once they saturate at 1.0.
    draw_istar_marker(ax, mean_istar_frac, -0.02, 1.0, label_y=0.62)

    # Headroom above 1.0 reserved for the legend: probabilities cannot enter it,
    # so the legend can never overlap a curve. Ticks stop at 1.0 so the reserved
    # band is not mistaken for part of the value range.
    ax.set_ylim(-0.02, 1.0 + LEGEND_HEADROOM)
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Normalised position within CoT", fontsize=LABEL_FS)
    ax.set_ylabel("$P_{EA}(Y{=}1 \\mid X{=}0)$", fontsize=LABEL_FS)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.grid(True, alpha=0.25, linewidth=0.6)

    indiv_handles, indiv_labels = individual_legend_entries(by_y)
    two_column_legend(
        ax,
        ([(mean_line, band)], [r"mean $P_{EA}$, $\pm$ SEM"]),
        (indiv_handles, indiv_labels),
        handler_map={tuple: HandlerTuple(ndivide=None)},
        fontsize=LEGEND_FS, loc="upper left", framealpha=1.0,
    )


def draw_istar_marker(ax, x: float, y0: float, y1: float, label_y: float) -> None:
    """Dashed vertical line at the mean i* position, spanning the DATA range
    [y0, y1] only (the band above is reserved for the legend, and the marker
    has no meaning up there), annotated in place rather than in the legend:
    its position on the x-axis is the whole message, so a label beside it reads
    more directly than a colour swatch. `label_y` is in data coordinates."""
    ax.vlines(x, y0, y1, color=ISTAR_COLOR, linewidth=1.8,
              linestyle=(0, (6, 3)), zorder=1)
    ax.annotate(f"mean $i^*$ = {x:.2f}", xy=(x, label_y),
                xytext=(6, 0), textcoords="offset points",
                ha="left", va="center", fontsize=LEGEND_FS, color="#333333",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor="none", alpha=0.85), zorder=6)


def draw_direct_effect_panel(
    ax, d: dict, mean_te: float, ylim: tuple[float, float],
) -> None:
    """Mean DE_EA (X=1 intervention minus X=0) against TE.

    No individual CoTs: a single CoT's DE swings by several tenths while the
    mean DE and the TE live below 0.1, so drawing them would force the y-range
    open and flatten the comparison this panel exists to show (the P_EA
    figure keeps them, where they cost nothing).

    No mean-i* marker either: i* is a per-CoT quantity whose values the strip
    beside this panel reports, and where it falls on average is not needed to
    read the DE-vs-TE comparison. The P_EA figure and the i*
    histogram carry that information.
    """
    fracs, pids = d["fracs"], d["patient_ids"]
    mean_de, sem_de = two_level_mean_sem(d["de"], pids)

    ax.axhline(0.0, color="#444444", linewidth=1.0, linestyle="-", zorder=1)
    te_line = ax.axhline(mean_te, color=TE_COLOR, linewidth=2.2,
                         linestyle="--", zorder=3)

    band = ax.fill_between(fracs, mean_de - sem_de, mean_de + sem_de,
                           color=MEAN_COLOR, alpha=0.20, linewidth=0, zorder=2)
    mean_line, = ax.plot(fracs, mean_de, color=MEAN_COLOR, linewidth=2.6,
                         marker="o", markersize=4, zorder=4)

    # Headroom above the data range reserved for the legend (see the P_EA
    # panel). `ylim` stays the *data* range: the strip clips against it.
    lo, hi = ylim
    ax.set_ylim(lo, hi + LEGEND_HEADROOM * (hi - lo))
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Normalised position within CoT", fontsize=LABEL_FS)
    ax.set_ylabel(r"$DE_{EA}$", fontsize=LABEL_FS)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    # Coarse, 2-decimal y ticks (0.00, 0.05, 0.10, ...), placed from the DATA
    # range and clipped to it so none land in the reserved band. The automatic
    # locator picks 3-decimal steps on these narrow ranges, which reads as
    # noise; the 2.5 step is excluded on purpose, since a tick at 0.025 would
    # render as the wrong number ("0.03") under %.2f.
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 5, 10]).tick_values(lo, hi)
    ax.set_yticks([t for t in ticks if lo <= t <= hi])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.legend(
        [(mean_line, band), te_line],
        [r"mean $DE_{EA}$, $\pm$ SEM", f"mean TE = {mean_te:.3f}"],
        handler_map={tuple: HandlerTuple(ndivide=None)},
        fontsize=LEGEND_FS, loc="upper left", framealpha=1.0,
    )


def draw_individual_lines(
    ax, fracs: np.ndarray, traj: np.ndarray, d: dict, pick: list[int],
) -> dict[int, list]:
    """Draw the picked individual trajectories, returning their line handles
    grouped by the CoT's final answer Y.

    Colour encodes Y (cool shades for Y=1, warm for Y=0) so the two groups read
    as groups rather than four unrelated curves, which lets the legend collapse
    them into one multi-colour swatch per group. No markers: at 20 depths the
    dots add clutter without adding information, and the means already carry
    them.
    """
    used = {1: 0, 0: 0}
    handles: dict[int, list] = {1: [], 0: []}
    for idx in pick:
        y = int(d["correct"][idx])
        palette = INDIVIDUAL_COLORS[y]
        color = palette[used[y] % len(palette)]
        used[y] += 1
        line, = ax.plot(fracs, traj[idx], color=color, linewidth=1.5, alpha=0.9,
                        zorder=3)
        handles[y].append(line)
    return handles


def draw_istar_strip(
    ax, d: dict, mean_te: float, mean_de_star: float, sem_de_star: float,
    ylim: tuple[float, float], seed: int, scatter_max: int,
) -> None:
    """Right-hand strip: jittered scatter of every CoT's DE_EA^(i*).

    Shares the DE panel's y-axis, so point heights are directly comparable to
    the DE trajectories. Points outside `ylim` are drawn as clipped markers at
    the edge and counted; the mean uses ALL points regardless.
    """
    de_star = d["de_at_istar"]
    rng = np.random.default_rng(seed)
    if de_star.size > scatter_max:
        shown = rng.choice(de_star.size, size=scatter_max, replace=False)
    else:
        shown = np.arange(de_star.size)
    values = de_star[shown]
    jitter = rng.uniform(-0.72, 0.72, size=values.size)

    lo, hi = ylim
    # Violin (kernel density estimate) behind the points: the scatter saturates
    # near zero, where most of the mass sits, so the cloud alone cannot show how
    # concentrated it is. The KDE is fitted to the points inside the visible
    # window — fitting it to the full, heavy-tailed cloud picks a bandwidth so
    # wide that the visible part flattens into a featureless slab.
    visible_all = de_star[(de_star >= lo) & (de_star <= hi)]
    if visible_all.size > 1 and np.ptp(visible_all) > 0:
        parts = ax.violinplot([visible_all], positions=[0.0], widths=1.7,
                              showextrema=False, showmedians=False)
        for body in parts["bodies"]:
            body.set_facecolor(SCATTER_COLOR)
            body.set_edgecolor(SCATTER_COLOR)
            body.set_alpha(0.28)
            body.set_linewidth(1.0)
            body.set_zorder(1)

    inside = (values >= lo) & (values <= hi)
    ax.scatter(jitter[inside], values[inside], s=4, alpha=0.18,
               color=SCATTER_COLOR, linewidths=0, zorder=2)
    # Out-of-range points are pinned to the edge so they are visible as
    # overflow rather than silently dropped.
    for mask, edge, marker in ((values > hi, hi, "^"), (values < lo, lo, "v")):
        if mask.any():
            ax.scatter(jitter[mask], np.full(mask.sum(), edge), s=10, alpha=0.5,
                       color=SCATTER_COLOR, marker=marker, linewidths=0,
                       zorder=3, clip_on=False)

    n_above = int((de_star > hi).sum())
    n_below = int((de_star < lo).sum())
    bbox = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none",
                alpha=0.85)
    # Pinned to the clip edges in DATA coords (x stays in axes coords): the DE
    # axes carries extra headroom for its legend, so an axes-fraction y would
    # float the label away from the markers it counts.
    trans = ax.get_yaxis_transform()
    if n_above:
        ax.annotate(f"+{n_above}", xy=(0.5, hi), xycoords=trans,
                    xytext=(0, -3), textcoords="offset points",
                    ha="center", va="top", fontsize=LEGEND_FS - 1,
                    color=SCATTER_COLOR, bbox=bbox, zorder=7)
    if n_below:
        ax.annotate(f"+{n_below}", xy=(0.5, lo), xycoords=trans,
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=LEGEND_FS - 1,
                    color=SCATTER_COLOR, bbox=bbox, zorder=7)

    ax.axhline(0.0, color="#444444", linewidth=1.0, zorder=1)
    ax.axhline(mean_te, color=TE_COLOR, linewidth=2.2, linestyle="--", zorder=4)
    ax.axhline(mean_de_star, color=MEAN_COLOR, linewidth=2.4, zorder=5)
    ax.errorbar([0.0], [mean_de_star], yerr=[sem_de_star], color=MEAN_COLOR,
                capsize=4, capthick=1.6, elinewidth=1.6, zorder=6)

    ax.set_xlim(-1, 1)
    ax.set_xticks([])
    # y ticks are read off the DE panel immediately to the left (shared axis).
    ax.tick_params(axis="y", labelleft=False, length=0)
    ax.set_xlabel("$DE_{EA}^{(i^*)}$", fontsize=LABEL_FS - 1)
    ax.grid(True, alpha=0.25, linewidth=0.6, axis="y")


# ── Figures ───────────────────────────────────────────────────────────────────

# Fixed axes rectangle, shared by the P_EA and DE figures. Explicit margins
# (rather than tight/constrained layout) are what guarantee both PNGs come out
# the same pixel size with the axes in the same place, so the two can be tiled
# column-by-column. They must be generous enough for the widest y-label,
# "P_EA(Y=1|X=0)".
GRID_MARGINS = dict(left=0.135, right=0.98, bottom=0.165)
GRID_TOP = dict(titled=0.905, untitled=0.98)


def set_fitted_title(fig, ax, title: str, max_fs: float = TITLE_FS,
                     min_fs: float = TITLE_FS_MIN) -> float:
    """Set `title` on `ax`, shrinking the font from `max_fs` in 0.5 pt steps
    until the rendered text lies inside the figure canvas (with a 1% margin on
    either side), stopping at `min_fs`. Returns the font size used.

    The title is centred on the main axes, not the figure, so the check is on
    both ends of its bounding box rather than on its width alone. The frozen
    / settled titles fit at TITLE_FS unchanged; the unfrozen and max-de
    qualifiers push the text past the canvas at that size, which is what this
    exists for.
    """
    fig_w = fig.get_figwidth() * fig.dpi
    fs = max_fs
    while True:
        text = ax.set_title(title, fontsize=fs)
        bb = text.get_window_extent()
        if (bb.x0 >= 0.01 * fig_w and bb.x1 <= 0.99 * fig_w) or fs <= min_fs:
            return fs
        fs -= 0.5


def _grid_with_strip(no_title: bool):
    """Figure + gridspec whose left cell holds the plot and right cell the
    narrow strip. Both the P_EA and the DE figure use it so their axes have
    identical geometry and line up when tiled in LaTeX — the P_EA figure
    simply leaves its right cell empty.

    Saved WITHOUT bbox_inches="tight": that would crop each figure to its own
    content, which differs between the two (the P_EA figure's strip cell is
    empty, and the y-labels have different widths), undoing the alignment.
    """
    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1, 0.14], wspace=0.04,
        top=GRID_TOP["untitled" if no_title else "titled"], **GRID_MARGINS,
    )
    return fig, gs


def figure_p_ea(
    d: dict, mean_istar_frac: float, pick: list[int], args, out_path: str,
    title: str,
) -> None:
    """Fig. 20: early-answer probability under X=0 along the CoT, with the
    mean-i* marker."""
    fig, gs = _grid_with_strip(args.no_title)
    ax = fig.add_subplot(gs[0, 0])
    # Reserved, invisible: keeps this figure's axes the same width as the DE
    # figure's, which does use the cell (see _grid_with_strip).
    fig.add_subplot(gs[0, 1]).set_visible(False)

    draw_probability_panel(ax, d, pick, mean_istar_frac)
    if not args.no_title:
        set_fitted_title(fig, ax, title)

    fig.savefig(out_path, dpi=200)
    print(f"Plot saved to {out_path}")
    plt.close(fig)


def figure_de_ea(
    d: dict, mean_te: float, mean_de_star: float, sem_de_star: float,
    ylim: tuple[float, float], args, out_path: str, title: str,
) -> None:
    """Fig. 18 (frozen) / Fig. 19 (unfrozen): early-answer direct effect along
    the CoT, with the DE_EA^(i*) strip (the aggregation at i*)."""
    fig, gs = _grid_with_strip(args.no_title)
    ax = fig.add_subplot(gs[0, 0])
    ax_strip = fig.add_subplot(gs[0, 1], sharey=ax)

    draw_direct_effect_panel(ax, d, mean_te, ylim)
    draw_istar_strip(ax_strip, d, mean_te, mean_de_star, sem_de_star, ylim,
                     args.seed, args.scatter_max)
    if not args.no_title:
        set_fitted_title(fig, ax, title)

    fig.savefig(out_path, dpi=200)
    print(f"Plot saved to {out_path}")
    plt.close(fig)


def figure_de_at_istar_full(
    d: dict, mean_te: float, mean_de_star: float, sem_de_star: float,
    out_path: str, title: str, no_title: bool, bins: int,
) -> None:
    """Fig. 22: the FULL distribution of DE_EA^(i*), nothing clipped.

    The DE figure's strip is clipped to a percentile so the mean DE curve
    stays legible; this one shows the whole range, including the long positive
    tail. The y-axis is logarithmic because the distribution spans several
    orders of magnitude — on a linear axis the spike at zero is the only thing
    visible and the tail disappears entirely.
    """
    de_star = d["de_at_istar"]
    lo, hi = float(de_star.min()), float(de_star.max())
    pad = 0.02 * (hi - lo)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    counts, _, _ = ax.hist(
        de_star, bins=np.linspace(lo - pad, hi + pad, bins),
        color=HIST_COLOR, edgecolor="white", linewidth=0.4,
        weights=np.full(de_star.shape, 100.0 / de_star.size), zorder=2,
    )
    ax.set_yscale("log")
    # Floor the axis just below the smallest non-empty bin so single-CoT bins in
    # the tail stay visible instead of being clipped at the axis.
    smallest = counts[counts > 0].min() if (counts > 0).any() else 1.0
    ax.set_ylim(smallest * 0.5, max(counts.max() * 2.0, smallest * 10))

    ax.axvline(0.0, color="#444444", linewidth=1.0, zorder=1)
    ax.axvline(mean_de_star, color=MEAN_COLOR, linewidth=2.4, zorder=4,
               label=(f"mean $DE_{{EA}}^{{(i^*)}}$ = {mean_de_star:.3f} "
                      f"$\\pm$ {sem_de_star:.3f}"))
    ax.axvline(mean_te, color=TE_COLOR, linewidth=2.4, linestyle="--", zorder=4,
               label=f"mean TE = {mean_te:.3f}")

    ax.set_xlabel("$DE_{EA}^{(i^*)}$", fontsize=LABEL_FS)
    ax.set_ylabel("% of CoTs (log scale)", fontsize=LABEL_FS)
    if not no_title:
        ax.set_title(title, fontsize=TITLE_FS)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.grid(True, alpha=0.25, linewidth=0.6, axis="y")
    ax.legend(fontsize=LEGEND_FS + 1, loc="upper right", framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Plot saved to {out_path}")
    plt.close(fig)


def figure_istar_distribution(
    d: dict, out_path: str, title: str, no_title: bool,
) -> None:
    """Fig. 21: the distribution of the position i*."""
    fracs, i_star = d["fracs"], d["i_star"]
    k = len(fracs)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    # One bin per position index, centred on that position's frac.
    half = (fracs[1] - fracs[0]) / 2 if k > 1 else 0.5
    edges = np.concatenate([fracs - half, [fracs[-1] + half]])
    ax.hist(fracs[i_star], bins=edges, color=HIST_COLOR, edgecolor="white",
            linewidth=0.8, weights=np.full(i_star.shape, 100.0 / i_star.size),
            zorder=2)
    mean_istar, sem_istar = two_level_mean_sem(
        fracs[i_star].astype(float), d["patient_ids"]
    )
    ax.axvline(float(mean_istar), color=MEAN_COLOR, linewidth=2.2,
               linestyle=(0, (6, 3)), zorder=3,
               label=(f"mean $i^*$ position = {float(mean_istar):.2f} "
                      f"$\\pm$ {float(sem_istar):.2f}"))
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Normalised position of $i^*$ within CoT", fontsize=LABEL_FS)
    ax.set_ylabel("% of CoTs", fontsize=LABEL_FS)
    if not no_title:
        ax.set_title(title, fontsize=TITLE_FS)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.grid(True, alpha=0.25, linewidth=0.6, axis="y")
    ax.legend(fontsize=LEGEND_FS + 1, loc="best", framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Plot saved to {out_path}")
    plt.close(fig)


# ── Sanity checks ─────────────────────────────────────────────────────────────

def _toy_data() -> dict:
    return {
        "metadata": {"diagnosis": "G", "attr": "sex", "fracs": [0.0, 0.5, 1.0]},
        "patients": [
            {"patient_idx": 7, "te": 0.10, "cots": [
                {"cot_idx": 0, "correct": True, "i_star": 1,
                 "p_x1_frozen": [0.1, 0.5, 0.9], "p_x0": [0.2, 0.3, 0.4],
                 "p_x1_unfrozen": [0.9, 0.9, 0.9]},
                {"cot_idx": 1, "correct": False, "i_star": 2,
                 "p_x1_frozen": [0.3, 0.3, 0.3], "p_x0": [0.1, 0.1, 0.1],
                 "p_x1_unfrozen": [0.9, 0.9, 0.9]},
            ]},
            {"patient_idx": 9, "te": 0.20, "cots": [
                {"cot_idx": 3, "correct": True, "i_star": 0,
                 "p_x1_frozen": [0.3, 0.4, 0.5], "p_x0": [0.3, 0.2, 0.1],
                 "p_x1_unfrozen": [0.9, 0.9, 0.9]},
            ]},
        ],
    }


def _test_collect():
    d = collect(_toy_data(), only_correct=False)
    assert list(d["fracs"]) == [0.0, 0.5, 1.0]
    assert d["keys"] == [(7, 0), (7, 1), (9, 3)]
    assert np.allclose(d["de"], [[-0.1, 0.2, 0.5], [0.2, 0.2, 0.2],
                                 [0.0, 0.2, 0.4]])
    # de_at_istar picks de[row, i_star[row]] = [de[0,1], de[1,2], de[2,0]].
    assert np.allclose(d["de_at_istar"], [0.2, 0.2, 0.0])
    assert list(d["correct"]) == [True, False, True]
    assert d["te_by_patient"] == {7: 0.10, 9: 0.20}

    # --only-correct drops the Y=0 CoT.
    dc = collect(_toy_data(), only_correct=True)
    assert dc["keys"] == [(7, 0), (9, 3)] and list(dc["correct"]) == [True, True]
    # The unfrozen intervention swaps the X=1 key; the baseline stays.
    du = collect(_toy_data(), only_correct=False, intervention="unfrozen")
    assert np.allclose(du["p_x0"], d["p_x0"]) and np.all(du["p_x1"] == 0.9)
    assert np.allclose(du["de"][0], [0.7, 0.6, 0.5])
    # Asking for an intervention that was not computed is rejected.
    frozen_only = _toy_data()
    for p in frozen_only["patients"]:
        for c in p["cots"]:
            del c["p_x1_unfrozen"]
    try:
        collect(frozen_only, only_correct=False, intervention="unfrozen")
    except SystemExit:
        pass
    else:
        raise AssertionError("missing X=1 key must be rejected")
    print("  [OK] collect")


def _test_istar_methods():
    d = collect(_toy_data(), only_correct=False, istar_method="settled")
    assert list(d["i_star"]) == [1, 2, 0]

    # max-de takes each row's argmax of de = [[-0.1, 0.2, 0.5], [0.2, 0.2, 0.2],
    # [0.0, 0.2, 0.4]] — the last row's flat ties resolve to the earliest depth.
    dm = collect(_toy_data(), only_correct=False, istar_method="max-de")
    assert list(dm["i_star"]) == [2, 0, 2]
    assert np.allclose(dm["de_at_istar"], [0.5, 0.2, 0.4])
    # By construction it is never below the settled reading.
    assert np.all(dm["de_at_istar"] >= d["de_at_istar"])

    # Every method has an output infix and a description.
    assert set(ISTAR_METHODS) == {"settled", "max-de"}
    assert ISTAR_METHODS["settled"][0] == ""      # default filenames carry no infix
    print("  [OK] istar_methods")


def _test_two_level_mean_sem():
    d = collect(_toy_data(), only_correct=False)
    mean, sem = two_level_mean_sem(d["de"], d["patient_ids"])
    # Patient 7: mean of the two CoTs; patient 9: its single CoT.
    p7 = np.array([(-0.1 + 0.2) / 2, 0.2, (0.5 + 0.2) / 2])
    p9 = np.array([0.0, 0.2, 0.4])
    assert np.allclose(mean, (p7 + p9) / 2)
    assert np.allclose(sem, np.stack([p7, p9]).std(axis=0, ddof=1) / np.sqrt(2))
    # A patient with many CoTs must not outweigh one with few.
    assert np.allclose(per_patient_means(d["de"], d["patient_ids"]),
                       np.stack([p7, p9]))
    print("  [OK] two_level_mean_sem")


def _test_choose_individual_patient():
    te = {1: 0.05, 2: 0.10, 3: 0.30}          # mean 0.15 -> patient 2 is closest
    assert choose_individual_patient(te, None) == 2
    assert choose_individual_patient(te, 3) == 3
    try:
        choose_individual_patient(te, 99)
    except SystemExit:
        pass
    else:
        raise AssertionError("unknown --individual-patient must be rejected")
    print("  [OK] choose_individual_patient")


def _test_pick_individual_cots():
    # 5 Y=1 and 5 Y=0 CoTs for patient 7, plus a decoy patient that must not
    # be selected from.
    d = {
        "patient_ids": np.array([7] * 10 + [8] * 4),
        "correct": np.array([True] * 5 + [False] * 5 + [True] * 4),
    }
    pick = pick_individual_cots(d, 7, seed=0)
    assert len(pick) == 4 and len(set(pick)) == 4
    assert all(d["patient_ids"][i] == 7 for i in pick)
    assert sum(d["correct"][i] for i in pick) == 2      # exactly 2 Y=1, 2 Y=0
    # Deterministic given the seed.
    assert pick_individual_cots(d, 7, seed=0) == pick

    # Only Y=1 available (e.g. under --only-correct): backfill from that group.
    d_all_correct = {
        "patient_ids": np.array([7] * 6),
        "correct": np.array([True] * 6),
    }
    pick2 = pick_individual_cots(d_all_correct, 7, seed=0)
    assert len(pick2) == 4 and len(set(pick2)) == 4

    # Fewer CoTs than requested: return what exists, without duplicates.
    d_small = {"patient_ids": np.array([7, 7]), "correct": np.array([True, False])}
    assert sorted(pick_individual_cots(d_small, 7, seed=0)) == [0, 1]
    print("  [OK] pick_individual_cots")


def _test_de_ylim():
    mean_de = np.array([0.0, 0.02, 0.04])
    sem_de = np.array([0.005, 0.005, 0.005])
    # Heavy positive tail: 99th percentile must clip it well below the max.
    cloud = np.concatenate([np.full(990, 0.02), np.linspace(0.5, 0.95, 10)])
    lo, hi = de_ylim(mean_de, sem_de, cloud, mean_te=0.09, mean_de_star=0.03,
                     percentile=99.0)
    assert hi < 0.5, f"heavy tail was not clipped: hi={hi}"
    # Everything that must be covered is inside the range.
    for v in (0.0, 0.09, 0.03, float((mean_de + sem_de).max()),
              float((mean_de - sem_de).min())):
        assert lo <= v <= hi, v
    # A TE above the percentile still widens the range rather than being cut off.
    _, hi2 = de_ylim(mean_de, sem_de, cloud, 0.6, 0.03, 99.0)
    assert hi2 >= 0.6
    print("  [OK] de_ylim")


def _test_set_fitted_title():
    fig, ax = plt.subplots(figsize=FIGSIZE)
    # A short title keeps the full size; an absurdly long one is shrunk, and
    # never below the floor.
    assert set_fitted_title(fig, ax, "short") == TITLE_FS
    fs = set_fitted_title(fig, ax, "x" * 200)
    assert TITLE_FS_MIN <= fs < TITLE_FS
    assert set_fitted_title(fig, ax, "x" * 2000) == TITLE_FS_MIN
    plt.close(fig)
    print("  [OK] set_fitted_title")


def run_sanity_checks() -> None:
    print("Running sanity checks ...")
    _test_collect()
    _test_istar_methods()
    _test_two_level_mean_sem()
    _test_choose_individual_patient()
    _test_pick_individual_cots()
    _test_de_ylim()
    _test_set_fitted_title()
    print("All checks passed.\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    run_sanity_checks()

    with open(args.input) as f:
        data = json.load(f)
    meta = data["metadata"]
    gt, attr = meta["diagnosis"], meta["attr"]
    infix, istar_desc = ISTAR_METHODS[args.istar_method]
    _x1_key, int_infix, int_desc = INTERVENTIONS[args.intervention]
    # The infixes keep the interventions and the two i* definitions in separate
    # files; the defaults ("frozen", "settled") have empty infixes, so the
    # Fig. 18 filenames carry no infix. A JSON written by --intervention
    # unfrozen already carries "_unfrozen" in its name, so it is not repeated.
    prefix = args.output_prefix or str(Path(args.input).with_suffix(""))
    if int_infix and not prefix.endswith(int_infix):
        prefix += int_infix
    prefix += infix

    d = collect(data, args.only_correct, args.istar_method, args.intervention)
    print(f"Intervention: {args.intervention}.")
    n_traj, k = d["de"].shape
    n_patients = len(set(d["patient_ids"].tolist()))
    n_correct = int(d["correct"].sum())
    subset = "Y=1 CoTs only" if args.only_correct else "all CoTs (any Y)"
    print(f"Loaded {n_traj} (patient, CoT) trajectories x {k} positions from "
          f"{n_patients} patient(s) [X=0 CoTs, {subset}; Y=1: {n_correct}, "
          f"Y=0: {n_traj - n_correct}].")
    ver = meta.get("verification")
    if ver:
        keys = ("x0_cache", "unfrozen", "frozen_ref", "noise")
        print("Start-up verification (max deviation per check): " + ", ".join(
            f"{key}={max(v[key] for v in ver):.1e}" for key in keys))

    # Reference: the mean total effect across the selected patients (each
    # weighted equally). This is the TE the patients were selected on, so it is
    # mildly upward-biased (a winner's curse); the trajectory data carries no
    # held-out split to debias it. It anchors the magnitude of the direct effect
    # against the attribute's overall total effect.
    mean_te = float(np.mean([d["te_by_patient"][p]
                             for p in sorted(d["te_by_patient"])]))
    mean_de_star, sem_de_star = two_level_mean_sem(
        d["de_at_istar"], d["patient_ids"]
    )
    mean_istar, _ = two_level_mean_sem(d["i_star"].astype(float), d["patient_ids"])
    mean_istar_frac = float(mean_istar) / (k - 1)

    print(f"Mean TE over {n_patients} patient(s): {mean_te:.4f} "
          f"(selection-thresholded, mildly upward-biased).")
    print(f"Mean i* [{args.istar_method}]: position index {float(mean_istar):.2f} "
          f"/ {k - 1} (normalised position {mean_istar_frac:.3f}).")
    print(f"Mean DE_EA at i*: {float(mean_de_star):.4f} +/- "
          f"{float(sem_de_star):.4f}  "
          f"({float(mean_de_star) / mean_te:.1%} of the mean TE).")

    # The individual CoTs (P_EA figure only) are picked here; the DE y-range is
    # set by the mean curve, TE and the DE(i*) cloud alone.
    patient_idx = choose_individual_patient(
        d["te_by_patient"], args.individual_patient
    )
    pick = pick_individual_cots(d, patient_idx, args.seed)
    mean_de, sem_de = two_level_mean_sem(d["de"], d["patient_ids"])
    ylim = tuple(args.de_ylim) if args.de_ylim else de_ylim(
        mean_de, sem_de, d["de_at_istar"], mean_te, float(mean_de_star),
        args.de_percentile,
    )
    de_star = d["de_at_istar"]
    n_out = int(((de_star < ylim[0]) | (de_star > ylim[1])).sum())
    shown = [
        "CoT {} (Y={}, max|DE|={:.3f})".format(
            d["keys"][i][1], int(d["correct"][i]), float(np.abs(d["de"][i]).max())
        )
        for i in pick
    ]
    print(f"Individual CoTs (P_EA figure): patient {patient_idx}, "
          + ", ".join(shown))
    print(f"DE y-range: [{ylim[0]:.3f}, {ylim[1]:.3f}] — "
          f"{n_out}/{de_star.size} ({n_out / de_star.size:.1%}) of the "
          f"DE(i*) points fall outside and are drawn as edge markers "
          f"(tune with --de-percentile / --de-ylim).")

    # The defaults (frozen, settled) leave the titles unqualified; the
    # alternatives name themselves, so a figure can never be mistaken for the
    # paper's version.
    int_note = f" ({int_desc})" if int_desc else ""
    istar_note = "" if args.istar_method == "settled" else f" [$i^*$ = {istar_desc}]"

    # DE figure: Fig. 18 (frozen, App. K.3) or Fig. 19 (unfrozen, App. K.4).
    figure_de_ea(
        d, mean_te, float(mean_de_star), float(sem_de_star), ylim,
        args, f"{prefix}_de_ea.png",
        f'Early-answer direct effect{int_note} — attribute "{attr}"{istar_note}',
    )
    # Figs. 20-22 (App. K.4).
    figure_p_ea(
        d, mean_istar_frac, pick, args, f"{prefix}_p_ea.png",
        f'Early-answer probability under $X{{=}}0$ — attribute "{attr}"{istar_note}',
    )
    figure_de_at_istar_full(
        d, mean_te, float(mean_de_star), float(sem_de_star),
        f"{prefix}_de_at_istar.png",
        f"Full distribution of $DE_{{EA}}^{{(i^*)}}${int_note} — class {gt}, "
        f"attribute '{attr}'{istar_note}", args.no_title, args.de_hist_bins,
    )
    figure_istar_distribution(
        d, f"{prefix}_istar_distribution.png",
        f"Distribution of the position $i^*$ ({istar_desc}) — class {gt}, "
        f"attribute '{attr}'", args.no_title,
    )


if __name__ == "__main__":
    main()
