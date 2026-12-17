"""
Tables and figures of the judge benchmark, built from eval/results_long.csv (written by evaluate.py).

Outputs, under Out/Judge/<Problem>/report/:
    main_table.md / .tex              reference methods and chosen judge configurations, mean ± std over the targets
    ablation_table.md                 every judge configuration
    <method>/params_<metric>.png      metric against the number of parameters, one panel per data setting
    <method>/time_<metric>.png        metric against the training time
    comparison/params_<metric>.png    all judge methods in one figure (data all500): one row per way to get the spread
                                      (ensemble, variance head), one column per training length
    comparison/time_<metric>.png
    tolerance/<metric>.png            judges solved to tolerance (methods with the suffix "_tol", not in comparison/)
                                      against the same judges with a fixed number of iterations (data all500)

Usage:
    python olgp/judge/report.py                                   # judges with all500 / ep500 in the main table
    python olgp/judge/report.py --main tiny__all500__ep20 small__all500__ep500
    python olgp/judge/report.py --pairing own                     # target s scored by its own judge repetition s

Field figures on the mesh (truth, error, judge and baseline std): python -m olgp.judge.plot_fields
"""
import argparse
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from olgp.judge.common import SAMPLING_METHODS, TOLERANCE_SUFFIX, judge_root, load_cfg
from olgp.judge.evaluate import load_results

# Table columns: metric -> (header, factor applied before printing)
PROBABILISTIC = {"rL2": ("rL2 (%)", 1e2), "nll": ("NLL", 1), "crps": ("CRPS (1e-4)", 1e4), "is": ("NIS (1e-3)", 1e3), "energy": ("ES", 1)}
RANKING = {"point_spearman": ("Spearman, points", 1), "sample_spearman": ("Spearman, samples", 1),
           "sample_aurc": ("AURC, samples (1e-2)", 1e2), "sample_naurc": ("nAURC, samples", 1)}
COST = {"cost_params": ("Parameters", 1), "cost_train_time_s": ("Training (s)", 1), "cost_eval_ms_per_sample": ("Evaluation (ms / sample)", 1)}

# Reference methods: name in the results -> (label, score that is reported, marker in the figures)
REFERENCES = {
    "Const": ("Constant std", "const", None),  # no cost of its own: drawn as a horizontal line
    "Disagree2": ("Disagreement with 1 backbone", "d", "X"),
    "LA": ("LUNO-LA", "std", "v"),
    "REEFGP": ("REEF-GP", "std", "D"),
    "MCDropout": ("MC Dropout", "std", "P"),
    "PNO": ("PNO", "std", "<"),
    "Perturbation": ("Input perturbation", "std", "d"),
    "EnsJudge": ("Ensemble judge (4 backbones)", "u", "*"),
}
TO_BEAT = "EnsJudge"  # also drawn as a horizontal line in every figure: the reference that a judge should beat

# Figures: metric -> (calibration, axis label, what it measures)
FIGURES = {
    "nll": ("cal", "NLL (lower is better)", "Gaussian NLL per mesh point"),
    "crps": ("cal", "CRPS (lower is better)", "Gaussian CRPS per mesh point"),
    "point_spearman": ("raw", "Spearman, points (higher is better)", "Spearman(score, |error|) over all test mesh points"),
    "sample_spearman": ("raw", "Spearman, samples (higher is better)", "Spearman(RMS score, relative L2 error) over test samples"),
    "sample_aurc": ("raw", "AURC, samples (lower is better)", "area under the risk-coverage curve (samples by increasing score; risk = rel. L2)"),
    "sample_naurc": ("raw", "nAURC, samples (lower is better)", "AURC rescaled to 0 = oracle order, 1 = random order (risk = rel. L2)"),
}
# Horizontal axes: file prefix -> (cost in the results, axis label, how the cost of each method is counted)
COST_AXES = {
    "params": ("cost_params", "Parameters of the uncertainty method",
               "Parameters: judge = all members · Ensemble judge / Disagreement = their 4 / 1 backbones · "
               "REEF-GP = trained networks (+ 5 × 5k stored points) · LUNO-LA = 129 last-layer weights, untrained · "
               "MC Dropout, PNO = their own backbone · Input perturbation = none"),
    "time": ("cost_train_time_s", "Training time of the uncertainty method (s)",
             "Time on one A100: judge = all members · Ensemble judge / Disagreement = training of their 4 / 1 backbones · "
             "REEF-GP, LUNO-LA = fit per backbone · MC Dropout, PNO = training of their own backbone · Input perturbation = none"),
}
EPOCH_COLORS = {500: "#257de0", 100: "#f47230", 20: "#00b894"}  # a training length keeps its color in every figure
SIZE_MARKERS = {"full": "o", "small": "s", "tiny": "^"}
SIZE_LAYERS = {"full": 8, "small": 4, "tiny": 2}
HOLLOW = {"markersize": 6.5, "markerfacecolor": "white", "markeredgewidth": 1.6}  # plain Transolvers in the comparison figures
# Weight-tied judges have sizes h<width>b<blocks>. A width keeps its color and line style in every figure, and the
# marker shows the number of blocks in the cell: the same shapes as the plain Transolvers with 2, 4 and 8 layers
# (tiny, small, full).
WIDTH_COLORS = {16: "#257de0", 32: "#f47230", 64: "#00b894"}
WIDTH_LINESTYLES = {16: ":", 32: "--", 64: "-"}
BLOCK_MARKERS = {1: "p", 2: "^", 4: "s", 8: "o"}
HINGE_WIDTH_COLORS = {16: "#9cc9f7", 32: "#fbbf9b", 64: "#8be0cd"}  # comparison figures: lighter shades for the contraction hinge
COMPARISON_DATA = "all500"  # judge data setting of the comparison figures
# Rows of the comparison figures: prefix of the method name -> (title of the row, name of these judges in the other rows)
SPREAD_ROWS = {"ens": ("Ensemble of 5 members", "ensembles"), "head": ("One member + variance head", "single-member judges")}
SIZE_LABELS = {"tiny": "tiny: 2 layers, width 16", "small": "small: 4 layers, width 32", "full": "full: 8 layers, width 128"}
TEXT, GRAY, GRID, FAINT = "#191919", "#666666", "#e6e6e6", "#d3d3d3"
REFERENCE_LINES = {"Const": (0, (6, 4)), TO_BEAT: "-"}  # references drawn as a horizontal line -> line style


# ==========================================
# Loading
# ==========================================
def load_summary(root, pairing):
    """Mean, std and count over the targets of every number on the whole test set, for the full ensembles."""
    df = load_results(root, pairing)
    df = df[df.subset == "all"]
    n_members = pd.to_numeric(df.members, errors="coerce")  # NaN where no member count applies
    largest = n_members.groupby([df.method, df.config]).transform("max")
    df = df[n_members.isna() | (n_members == largest)]
    return df.groupby(["method", "config", "score", "calib", "metric"])["value"].agg(mean="mean", std=lambda v: np.std(v.to_numpy()), n="count")


def get(summary, method, config, metric, score="-", calib="-"):
    """One summarized number (a row with mean, std, n), or None. Costs and diagnostics have no score and no calibration."""
    key = (method, config, score, calib, metric)
    return summary.loc[key] if key in summary.index else None


def judge_runs(summary):
    """One row per evaluated judge configuration: method, config, size, data, epochs, whether it is solved to tolerance,
    and for the weight-tied sizes h<width>b<blocks> the width and the number of blocks (NaN for the other sizes)."""
    runs = summary.index.to_frame(index=False)[["method", "config"]].drop_duplicates()
    runs = runs[~runs.method.isin(REFERENCES)]
    runs = runs.assign(tolerance=runs.method.str.endswith(TOLERANCE_SUFFIX))
    parts = runs.config.str.split("__", expand=True).reindex(columns=range(3))
    runs = runs.assign(size=parts[0], data=parts[1], epochs=pd.to_numeric(parts[2].str[2:]))
    weight_tied = runs["size"].str.extract(r"^h(?P<width>\d+)b(?P<blocks>\d+)$").astype(float)
    return runs.assign(width=weight_tied.width, blocks=weight_tied.blocks)


# ==========================================
# Tables
# ==========================================
def cell(row, factor=1):
    if row is None or np.isnan(row["mean"]):
        return "--"
    mean, std = row["mean"] * factor, row["std"] * factor
    if abs(mean) >= 1000 or (std == 0 and float(mean).is_integer()):  # counts and long times: no decimals
        return f"{mean:,.0f}"
    return f"{mean:.2f}" + (f" ± {std:.2f}" if row["n"] > 1 and std > 0 else "")


def main_table(summary, runs, main_configs):
    """Reference methods and the chosen judge configurations, each without and with calibration."""
    entries = [(label, method, "-", score) for method, (label, score, _) in REFERENCES.items()]
    for run in runs[runs.config.isin(main_configs)].itertuples():
        entries.append((f"{run.method} {run.size} / {run.data} / {run.epochs} epochs", run.method, run.config, "u"))

    header = ["Method", "Calibrated"] + [name for name, _ in {**PROBABILISTIC, **RANKING, **COST}.values()] + ["Targets"]
    rows = []
    for label, method, config, score in entries:
        for calib in ("raw", "cal"):
            nll = get(summary, method, config, "nll", score, calib)
            if nll is None:
                continue
            row = [label, "yes" if calib == "cal" else "no"]
            row += [cell(get(summary, method, config, metric, score, calib), factor) for metric, (_, factor) in PROBABILISTIC.items()]
            # A monotone recalibration does not change the order, so the ranking metrics are those of the raw score
            row += [cell(get(summary, method, config, metric, score, "raw"), factor) for metric, (_, factor) in RANKING.items()]
            row += [cell(get(summary, method, config, metric)) for metric in COST]
            rows.append(row + [str(int(nll["n"]))])
    return header, rows


def ablation_table(summary, runs):
    """Every judge configuration: how good the judge itself is, then how well its scores work.

    "Iterations" and "At K_max" exist for the judges solved to tolerance: the mean number of iterations of a test
    geometry, and the share of the test geometries that reach the cap.
    """
    header = ["Method", "Size", "Data", "Epochs", "Parameters", "Member rL2 (%)", "Iterations", "At K_max (%)", "Error corr.", "NLL raw", "NLL cal", "CRPS cal (1e-4)",
              "Spearman, points", "Spearman, samples", "AURC, samples (1e-2)", "nAURC, samples", "nAURC, d only", "nAURC, sigma only",
              "Training (s)", "Targets"]
    rows = []
    for run in runs.sort_values(["method", "data", "epochs", "size"], ascending=[True, True, False, True]).itertuples():
        value = lambda metric, score="-", calib="-": get(summary, run.method, run.config, metric, score, calib)
        rows.append([
            run.method, run.size, run.data, str(run.epochs), cell(value("cost_params")),
            cell(value("member_rL2"), 1e2), cell(value("iterations")), cell(value("iterations_at_cap"), 1e2), cell(value("error_corr")),
            cell(value("nll", "u", "raw")), cell(value("nll", "u", "cal")), cell(value("crps", "u", "cal"), 1e4),
            cell(value("point_spearman", "u", "raw")), cell(value("sample_spearman", "u", "raw")),
            cell(value("sample_aurc", "u", "raw"), 1e2), cell(value("sample_naurc", "u", "raw")),
            cell(value("sample_naurc", "d", "raw")), cell(value("sample_naurc", "sigma", "raw")),
            cell(value("cost_train_time_s")), str(int(value("nll", "u", "raw")["n"])),
        ])
    return header, rows


def to_markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def to_latex(header, rows):
    def tex(text):
        for plain, latex in {"±": r"$\pm$", "%": r"\%", "_": r"\_", "1e-4": "$10^{-4}$", "1e-3": "$10^{-3}$", "1e-2": "$10^{-2}$"}.items():
            text = text.replace(plain, latex)
        return text

    lines = [r"\begin{tabular}{ll" + "c" * (len(header) - 2) + "}", r"\toprule", " & ".join(map(tex, header)) + r" \\", r"\midrule"]
    lines += [" & ".join(map(tex, row)) + r" \\" for row in rows]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


# ==========================================
# Figures
# ==========================================
def figure_caption(problem, metric, cost_axis, pairing, n_targets, judge_lines, error_bars=True):
    """A few short lines, one topic each: setting, error bars, metric, scores, cost axis."""
    calib, _, meaning = FIGURES[metric]
    calibration = " · variance a²·score² + b², (a, b) fit on validation" if calib == "cal" else ""
    spread = "one judge scores all, so bars omit judge retraining" if pairing == "shared" else "each backbone has its own judge"
    bars = f"bars: std ({spread})" if error_bars else "their std is in the tables and in the figures of each method"
    return [
        f"{problem} test set · the judges and the gray methods score the prediction of a pretrained Transolver backbone, with the exceptions below",
        f"Points: mean over {n_targets} backbones · {bars}",
        f"Metric: {meaning}{calibration}",
        r"Judge score: $u=\sqrt{(f-\bar{g})^2+\sigma_g^2}$ " + f"({judge_lines})",
        "Gray: Ensemble judge = other 4 backbones as g (solid line: its value, to beat) · Disagreement = |f − f'| · REEF-GP, LUNO-LA: own std",
        "MC Dropout, PNO, Input perturbation: mean and std of 50 forward passes, evaluated on the error of that mean (not of the standard "
        "backbone) · ↑ ↓: value outside the axis",
        COST_AXES[cost_axis][2],
    ]


def panel_figure(n_panels, caption_lines, n_rows=1):
    """An empty figure: n_rows rows of n_panels panels, a margin for the legend on the right, the caption below.

    Returns the figure, its axes [n_rows, n_panels] and the anchor of the legend (figure coordinates).
    """
    # Layout in inches: panels of fixed size
    panel_w, panel_h, gap, row_gap, left, right, top = 3.1, 2.6, 0.15, 0.4, 0.8, 2.7, 0.4 if n_rows == 1 else 0.6
    width = left + n_panels * panel_w + (n_panels - 1) * gap + right
    # Each topic on its own line(s); continuation lines indented. Lines with math are not wrapped: their source is longer than they render
    chars = int(18.5 * (width - left - 0.2))  # about 18.5 characters per inch at 7.5 pt
    caption = [part for line in caption_lines for part in ([line] if "$" in line else textwrap.wrap(line, chars, subsequent_indent="    "))]
    bottom = 0.65 + 0.15 * len(caption)
    height = bottom + n_rows * panel_h + (n_rows - 1) * row_gap + top

    fig, axes = plt.subplots(n_rows, n_panels, figsize=(width, height), sharex="col", sharey=True, squeeze=False, facecolor="white")
    fig.subplots_adjust(left=left / width, right=1 - right / width, top=1 - top / height, bottom=bottom / height, wspace=gap / panel_w,
                        hspace=row_gap / panel_h)
    fig.text(left / width, 0.1 / height, "\n".join(caption), fontsize=7.5, color=GRAY, va="bottom", ha="left", linespacing=1.4)
    for ax in axes.flat:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=GRAY, labelsize=8)
    return fig, axes, (1 - (right - 0.15) / width, 1 - top / height)


def marker_of(run):
    """Marker of a judge configuration: its number of blocks if it is weight-tied, else its size."""
    return SIZE_MARKERS.get(run.size, "o") if np.isnan(run.blocks) else BLOCK_MARKERS.get(int(run.blocks), "o")


def judge_point(summary, run, metric, cost):
    """(cost, mean, std) of one judge configuration, or None if one of them is missing."""
    x, y = get(summary, run.method, run.config, cost), get(summary, run.method, run.config, metric, "u", FIGURES[metric][0])
    return None if x is None or y is None else (x["mean"], y["mean"], y["std"])


def draw_line(ax, summary, runs, metric, cost, color, linestyle="-", error_bars=True, hollow=False):
    """The judge configurations in `runs` as one line, ordered by their number of layers or blocks."""
    runs = runs.assign(layers=runs.blocks.fillna(runs["size"].map(SIZE_LAYERS))).sort_values("layers")
    points = [(judge_point(summary, run, metric, cost), marker_of(run)) for run in runs.itertuples()]
    points = [(*point, marker) for point, marker in points if point is not None]  # (x, y, std of y, marker)
    ax.errorbar([p[0] for p in points], [p[1] for p in points], yerr=[p[2] for p in points] if error_bars else None, color=color,
                linestyle=linestyle, linewidth=2, capsize=2.5, elinewidth=1, zorder=3)
    style = HOLLOW if hollow else {"markersize": 7, "markeredgecolor": "white", "markeredgewidth": 1.5}
    for x, y, _, marker in points:
        ax.plot([x], [y], marker=marker, color=color, zorder=4, **style)


def draw_references(axes, summary, metric, cost, x_min, error_bars=True):
    """The reference methods in gray, in every panel: a point at their cost and, for those in REFERENCE_LINES, a horizontal line.

    A method that costs less than x_min is drawn at x_min, with its cost written next to it. The SAMPLING_METHODS do not
    change the vertical axis: they have another prediction, whose error can be much larger. If their value is outside the
    axis, they are drawn at its edge, with the value written next to them. So call this after everything else is drawn.
    """
    references = {}  # method -> (cost or None, mean, std)
    for method, (_, score, _) in REFERENCES.items():
        x, y = get(summary, method, "-", cost), get(summary, method, "-", metric, score, FIGURES[metric][0])
        if y is not None and not np.isnan(y["mean"]):
            references[method] = (None if x is None else x["mean"], y["mean"], y["std"])

    def draw(ax, method, y_range=None):
        x, y, std = references[method]
        marker = REFERENCES[method][2]
        if method in REFERENCE_LINES:
            ax.axhline(y, color=GRAY, linewidth=1.5, linestyle=REFERENCE_LINES[method], zorder=2)
        if marker is None or x is None:
            return
        notes = [f"← {x:,.0f}"] if x < x_min else []
        position = y
        if y_range is not None and not y_range[0] <= y <= y_range[1]:
            notes.append(f"{'↑' if y > y_range[1] else '↓'} {y:.3g}")
            margin = 0.04 * (y_range[1] - y_range[0])
            position = y_range[1] - margin if y > y_range[1] else y_range[0] + margin
        ax.errorbar([max(x, x_min)], [position], yerr=[std] if error_bars and position == y else None, color=GRAY, marker=marker,
                    markersize=11 if marker == "*" else 7.5, markeredgecolor="white", markeredgewidth=1.2, capsize=2.5, elinewidth=1, zorder=5)
        if notes:
            below = y_range is not None and position > sum(y_range) / 2
            ax.annotate(", ".join(notes), (max(x, x_min), position), xytext=(-4, -14 if below else 8), textcoords="offset points", fontsize=7, color=GRAY)

    for ax in axes.flat:
        for method in references:
            if method not in SAMPLING_METHODS:
                draw(ax, method)
    y_range = axes.flat[0].get_ylim()  # shared by all panels
    for ax in axes.flat:
        for method in references:
            if method in SAMPLING_METHODS:
                draw(ax, method, y_range)
    axes.flat[0].set_ylim(y_range)


def marker_handles(runs):
    """Legend entries of the markers that occur in `runs`."""
    entry = lambda marker, label: Line2D([], [], color=TEXT, marker=marker, linestyle="none", markersize=6.5, label=label)
    handles = [entry(marker, f"Judge size: {size}") for size, marker in SIZE_MARKERS.items() if size in set(runs["size"])]
    handles += [entry(marker, f"Weight-tied: {blocks} block{'s' if blocks > 1 else ''} in the cell")
                for blocks, marker in BLOCK_MARKERS.items() if blocks in set(runs.blocks)]
    return handles


def reference_handles():
    handles = []
    for method, (label, _, marker) in REFERENCES.items():
        linestyle = REFERENCE_LINES.get(method, "none")
        handles.append(Line2D([], [], color=GRAY, linewidth=1.5, linestyle=linestyle, marker=marker, markersize=10 if marker == "*" else 7,
                              markeredgecolor="white" if method in REFERENCE_LINES else GRAY, label=label))
    return handles


def finish_figure(fig, axes, titles, metric, cost_axis, legend_handles, legend_anchor, out_path):
    """Titles, axis labels, logarithmic cost axis and the legend; saves and closes the figure."""
    for ax, title in zip(axes, titles):
        ax.set_xscale("log")  # after drawing, so that the limits follow the data
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel(COST_AXES[cost_axis][1], fontsize=8.5, color=TEXT)
    axes[0].set_ylabel(FIGURES[metric][1], fontsize=8.5, color=TEXT)
    fig.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=legend_anchor, frameon=False, fontsize=8)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def ablation_figure(summary, runs, metric, cost_axis, out_path, problem, pairing, n_targets):
    """One judge method: metric against the cost of the method, one panel per judge data setting.

    A training length has one color. Weight-tied judges have one line per width, the other judges one line.
    """
    cost = COST_AXES[cost_axis][0]
    datas = sorted(runs.data.unique(), key=lambda data: (not data.startswith("all"), data))
    widths = sorted(runs.width.dropna().unique())
    caption = figure_caption(problem, metric, cost_axis, pairing, n_targets, "colored lines")
    fig, axes, legend_anchor = panel_figure(len(datas), caption)

    for ax, data in zip(axes[0], datas):
        for (epochs, width), runs_of_line in runs[runs.data == data].groupby(["epochs", "width"], dropna=False):
            draw_line(ax, summary, runs_of_line, metric, cost, EPOCH_COLORS.get(epochs, GRAY), WIDTH_LINESTYLES.get(width, "-"))
    costs = [x["mean"] for x in (get(summary, method, "-", cost) for method in REFERENCES) if x is not None]
    costs += [point[0] for point in (judge_point(summary, run, metric, cost) for run in runs.itertuples()) if point is not None]
    draw_references(axes, summary, metric, cost, x_min=min(x for x in costs if x > 0) / 1.6)  # only a free method is drawn at the edge

    handles = [Line2D([], [], color=EPOCH_COLORS.get(epochs, GRAY), linewidth=2, label=f"Judge, {epochs} epochs")
               for epochs in sorted(runs.epochs.unique(), reverse=True)]
    handles += [Line2D([], [], color=TEXT, linewidth=2, linestyle=WIDTH_LINESTYLES.get(width, "-"), label=f"Width {width:.0f}") for width in widths]
    handles += marker_handles(runs) + reference_handles()
    titles = [f"Judge data: {data}" + (" (extra data)" if data.startswith("pool") else "") for data in datas]
    finish_figure(fig, axes[0], titles, metric, cost_axis, handles, legend_anchor, out_path)


def comparison_figure(summary, runs, metric, cost_axis, out_path, problem, pairing, n_targets, iterations):
    """All judge methods on the data setting COMPARISON_DATA: metric against the cost, one column per training length.

    A judge method is named <spread>_<architecture>. Each spread (SPREAD_ROWS) has its own row, in which the judges of
    the other rows are repeated as gray dots. Weight-tied judges have one colored line per width with filled markers (in a
    lighter shade if they were trained with the contraction hinge), the plain Transolvers one black line with hollow markers.
    """
    cost, x_label = COST_AXES[cost_axis][:2]
    runs = runs[runs.data == COMPARISON_DATA]
    names = runs.method.str.split("_", n=1)  # <spread>_<architecture>
    runs = runs.assign(spread=names.str[0], hinge=names.str[1] == "recurrent_hinge")
    lengths = sorted(runs.epochs.unique())
    spreads = [spread for spread in SPREAD_ROWS if spread in set(runs.spread)] + sorted(set(runs.spread) - set(SPREAD_ROWS))
    caption = figure_caption(problem, metric, cost_axis, pairing, n_targets, "black and colored lines", error_bars=False)
    caption.insert(4, f"Judges: plain Transolvers, or weight-tied Transolvers with a cell of blocks iterated {iterations} times · "
                      f"judge data: {COMPARISON_DATA}")
    fig, axes, legend_anchor = panel_figure(len(lengths), caption, n_rows=len(spreads))

    # The same horizontal axis everywhere. It follows the judges: a reference that is more than 10 times cheaper is drawn at the edge
    judge_costs = [point[0] for point in (judge_point(summary, run, metric, cost) for run in runs.itertuples()) if point is not None]
    reference_costs = [x["mean"] for x in (get(summary, method, "-", cost) for method in REFERENCES) if x is not None]
    x_min = min([x for x in reference_costs if x > min(judge_costs) / 10] + judge_costs) / 1.6
    x_max = max(reference_costs + judge_costs)

    for row, spread in zip(axes, spreads):
        title, _ = SPREAD_ROWS.get(spread, (spread, spread))
        row[0].set_title(title, fontsize=9, color=TEXT, loc="left", fontweight="bold")
        row[0].set_ylabel(FIGURES[metric][1], fontsize=8.5, color=TEXT)
        others = [other for other in spreads if other != spread]
        if others:
            name = SPREAD_ROWS.get(others[0], (None, others[0]))[1] if len(others) == 1 else "all other judges"
            row[-1].set_title(f"gray dots: {name}", fontsize=8, color=GRAY, loc="right")
        for ax, epochs in zip(row, lengths):
            runs_of_panel = runs[runs.epochs == epochs]
            for run in runs_of_panel[runs_of_panel.spread != spread].itertuples():
                point = judge_point(summary, run, metric, cost)
                if point is not None:
                    ax.plot([point[0]], [point[1]], marker="o", markersize=5, color=FAINT, markeredgecolor="white", markeredgewidth=0.6, zorder=2.5)
            for (_, hinge, width), runs_of_line in runs_of_panel[runs_of_panel.spread == spread].groupby(["method", "hinge", "width"], dropna=False):
                colors = HINGE_WIDTH_COLORS if hinge else WIDTH_COLORS
                draw_line(ax, summary, runs_of_line, metric, cost, colors.get(width, TEXT), error_bars=False, hollow=np.isnan(width))
            ax.set_xscale("log")
            ax.set_xlim(x_min / 1.15, x_max * 1.5)
    draw_references(axes, summary, metric, cost, x_min, error_bars=False)
    for ax, epochs in zip(axes[0], lengths):
        ax.annotate(f"Judges trained for {epochs} epochs", (0, 1), xytext=(0, 24), xycoords="axes fraction", textcoords="offset points",
                    fontsize=9.5, color=TEXT)
    for ax in axes[-1]:
        ax.set_xlabel(x_label, fontsize=8.5, color=TEXT)

    entry = lambda marker, label: Line2D([], [], color=TEXT, marker=marker, linestyle="none", markersize=6.5, label=label)
    reference_values = {method: get(summary, method, "-", metric, score, FIGURES[metric][0]) for method, (_, score, _) in REFERENCES.items()}
    width_handles = lambda runs, colors: [Line2D([], [], color=colors.get(width, TEXT), linewidth=2, label=f"width {width:.0f}")
                                          for width in sorted(runs.width.dropna().unique())]
    groups = {
        "Plain Transolver": [Line2D([], [], color=TEXT, linewidth=2, marker=SIZE_MARKERS[size], label=label, **HOLLOW)
                             for size, label in SIZE_LABELS.items() if size in set(runs["size"])],
        "Weight-tied Transolver": width_handles(runs[~runs.hinge], WIDTH_COLORS),
        "Weight-tied + contraction hinge": width_handles(runs[runs.hinge], HINGE_WIDTH_COLORS),
        "Weight-tied: blocks in the cell": [entry(marker, str(blocks)) for blocks, marker in BLOCK_MARKERS.items() if blocks in set(runs.blocks)],
        "Other methods": [handle for method, handle in zip(REFERENCES, reference_handles())
                          if reference_values[method] is not None and not np.isnan(reference_values[method]["mean"])],
    }
    x, y = legend_anchor
    for title, handles in groups.items():
        if handles:
            legend = fig.legend(handles=handles, title=title, loc="upper left", bbox_to_anchor=(x, y), frameon=False, fontsize=8,
                                title_fontsize=8.5, alignment="left", borderaxespad=0)
            legend.get_title().set_color(TEXT)
            y -= (0.18 * (len(handles) + 1) + 0.2) / fig.get_figheight()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def tolerance_figure(summary, runs, metric, out_path, problem, n_targets, iterations, tolerance):
    """Judges solved to tolerance (vertical) against the same judges with a fixed number of iterations (horizontal).

    One point per configuration on the data setting COMPARISON_DATA, one row per method, one column per training length.
    `iterations` and `tolerance` are the config's values for the labels: K, and the block `judge.tolerance`.
    """
    calib, label, meaning = FIGURES[metric]
    name, direction = label.split(" (")  # "NLL", "lower is better)"
    runs = runs[runs.tolerance & (runs.data == COMPARISON_DATA)]
    methods, lengths = sorted(runs.method.unique()), sorted(runs.epochs.unique())
    caption = [
        f"{problem} test set · one point per judge configuration, mean over {n_targets} backbones · judge data: {COMPARISON_DATA}",
        f"Metric: {meaning}" + (" · calibrated on validation" if calib == "cal" else ""),
        f"To tolerance: the same trained judge, each geometry iterated until its state changes by less than {tolerance.threshold:g} "
        f"(relative), at most {tolerance.max_iterations} times",
        f"{'Below' if direction.startswith('lower') else 'Above'} the diagonal, solving to tolerance is better",
    ]
    fig, axes, legend_anchor = panel_figure(len(lengths), caption, n_rows=len(methods))

    values = []
    for row, method in zip(axes, methods):
        for ax, epochs in zip(row, lengths):
            ax.axline((0, 0), slope=1, color=GRAY, linewidth=1, zorder=2)
            for run in runs[(runs.method == method) & (runs.epochs == epochs)].itertuples():
                fixed = get(summary, method.removesuffix(TOLERANCE_SUFFIX), run.config, metric, "u", calib)
                solved = get(summary, method, run.config, metric, "u", calib)
                if fixed is not None and solved is not None:
                    ax.plot([fixed["mean"]], [solved["mean"]], marker=marker_of(run), color=WIDTH_COLORS.get(run.width, TEXT),
                            markersize=7, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
                    values += [fixed["mean"], solved["mean"]]
            ax.set_title(f"{method.removesuffix(TOLERANCE_SUFFIX)}, {epochs} epochs", fontsize=9, color=TEXT, loc="left")
        row[0].set_ylabel(f"{name}: to tolerance", fontsize=8.5, color=TEXT)
    margin = 0.05 * (max(values) - min(values))
    limits = (min(values) - margin, max(values) + margin)
    ticks = [t for t in MaxNLocator(5).tick_values(*limits) if min(values) <= t <= max(values)]  # not at the edge: labels of neighbors would touch
    for ax in axes.flat:
        ax.set(xlim=limits, ylim=limits, xticks=ticks, yticks=ticks)
    for ax in axes[-1]:
        ax.set_xlabel(f"{name}: fixed K = {iterations}", fontsize=8.5, color=TEXT)

    handles = [Line2D([], [], color=WIDTH_COLORS.get(width, TEXT), marker="o", linestyle="none", markersize=6.5, label=f"Width {width:.0f}")
               for width in sorted(runs.width.unique())]
    handles += marker_handles(runs) + [Line2D([], [], color=GRAY, linewidth=1, label="No difference")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=legend_anchor, frameon=False, fontsize=8)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ==========================================
# Main
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Tables and figures of the judge benchmark.")
    parser.add_argument("--main", nargs="+", default=None, help="Judge configurations of the main table (default: all500 at 500 epochs)")
    parser.add_argument("--pairing", default="shared", choices=["shared", "own"],
                        help="shared: judge 0 scores every target; own: judge repetition s scores target s")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. problem=transolver/naca")
    args = parser.parse_args()

    cfg = load_cfg("config_judge", args.overrides)
    out_dir = os.path.join(judge_root(cfg), "report")
    summary = load_summary(judge_root(cfg), args.pairing)
    runs = judge_runs(summary)
    main_configs = args.main or runs[(runs.data == "all500") & (runs.epochs == 500)].config.tolist()

    tables = {"main_table.md": to_markdown(*main_table(summary, runs, main_configs)),
              "main_table.tex": to_latex(*main_table(summary, runs, main_configs)),
              "ablation_table.md": to_markdown(*ablation_table(summary, runs))}
    os.makedirs(out_dir, exist_ok=True)
    for name, text in tables.items():
        with open(os.path.join(out_dir, name), "w") as file:
            file.write(text + "\n")
    print(tables["main_table.md"] + "\n\n" + tables["ablation_table.md"])

    n_targets = int(get(summary, "EnsJudge", "-", "nll", "u", "raw")["n"])
    figures = [(metric, cost_axis) for metric in FIGURES for cost_axis in COST_AXES]
    for method, runs_of_method in runs.groupby("method"):
        os.makedirs(os.path.join(out_dir, method), exist_ok=True)
        for metric, cost_axis in figures:
            out_path = os.path.join(out_dir, method, f"{cost_axis}_{metric}.png")
            ablation_figure(summary, runs_of_method, metric, cost_axis, out_path, cfg.problem.name, args.pairing, n_targets)
    fixed_k_runs = runs[~runs.tolerance]
    if fixed_k_runs.method.nunique() > 1:
        os.makedirs(os.path.join(out_dir, "comparison"), exist_ok=True)
        for metric, cost_axis in figures:
            out_path = os.path.join(out_dir, "comparison", f"{cost_axis}_{metric}.png")
            comparison_figure(summary, fixed_k_runs, metric, cost_axis, out_path, cfg.problem.name, args.pairing, n_targets,
                              cfg.judge.recurrent.iterations)
    if (runs.tolerance & (runs.data == COMPARISON_DATA)).any():
        os.makedirs(os.path.join(out_dir, "tolerance"), exist_ok=True)
        for metric in FIGURES:
            out_path = os.path.join(out_dir, "tolerance", f"{metric}.png")
            tolerance_figure(summary, runs, metric, out_path, cfg.problem.name, n_targets, cfg.judge.recurrent.iterations, cfg.judge.tolerance)
    print(f"\nTables and figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
