"""
Tables and figures of the judge benchmark, built from eval/results_long.csv (written by evaluate.py).

Outputs, under Out/Judge/<Problem>/report/:
    main_table.md / .tex              reference methods and chosen judge configurations, mean ± std over the targets
    ablation_table.md                 every judge configuration
    <method>/params_<metric>.png      metric against the number of parameters, one panel per data setting
    <method>/time_<metric>.png        metric against the training time
    comparison/params_<metric>.png    all judge methods in one figure, one panel per training length (data all500)
    comparison/time_<metric>.png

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

from olgp.judge.common import judge_root, load_cfg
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
    "EnsJudge": ("Ensemble judge (4 backbones)", "u", "*"),
}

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
               "REEF-GP = trained networks (+ 5 × 5k stored points) · LUNO-LA = 129 last-layer weights, untrained"),
    "time": ("cost_train_time_s", "Training time of the uncertainty method (s)",
             "Time on one A100: judge = all members · Ensemble judge / Disagreement = training of their 4 / 1 backbones · "
             "REEF-GP, LUNO-LA = fit per backbone"),
}
EPOCH_COLORS = {500: "#257de0", 100: "#f47230", 20: "#00b894"}  # a training length keeps its color in every figure
SIZE_MARKERS = {"full": "o", "small": "s", "tiny": "^"}
# Weight-tied judges have sizes h<width>b<blocks>. A width keeps its color and line style in every figure, and the
# marker shows the number of blocks in the cell: the same shapes as the plain Transolvers with 2, 4 and 8 layers
# (tiny, small, full).
WIDTH_COLORS = {16: "#257de0", 32: "#f47230", 64: "#00b894"}
WIDTH_LINESTYLES = {16: ":", 32: "--", 64: "-"}
BLOCK_MARKERS = {1: "p", 2: "^", 4: "s", 8: "o"}
COMPARISON_DATA = "all500"  # judge data setting of the comparison figures
TEXT, GRAY, GRID = "#191919", "#666666", "#e6e6e6"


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
    """One row per evaluated judge configuration: method, config, size, data, epochs, and for the weight-tied sizes
    h<width>b<blocks> the width and the number of blocks (NaN for the other sizes)."""
    runs = summary.index.to_frame(index=False)[["method", "config"]].drop_duplicates()
    runs = runs[~runs.method.isin(REFERENCES)]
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
    """Every judge configuration: how good the judge itself is, then how well its scores work."""
    header = ["Method", "Size", "Data", "Epochs", "Parameters", "Member rL2 (%)", "Error corr.", "NLL raw", "NLL cal", "CRPS cal (1e-4)",
              "Spearman, points", "Spearman, samples", "AURC, samples (1e-2)", "nAURC, samples", "nAURC, d only", "nAURC, sigma only",
              "Training (s)", "Targets"]
    rows = []
    for run in runs.sort_values(["method", "data", "epochs", "size"], ascending=[True, True, False, True]).itertuples():
        value = lambda metric, score="-", calib="-": get(summary, run.method, run.config, metric, score, calib)
        rows.append([
            run.method, run.size, run.data, str(run.epochs), cell(value("cost_params")),
            cell(value("member_rL2"), 1e2), cell(value("error_corr")),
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
def figure_caption(problem, metric, cost_axis, pairing, n_targets, judge_lines):
    """A few short lines, one topic each: setting, error bars, metric, scores, cost axis."""
    calib, _, meaning = FIGURES[metric]
    calibration = " · variance a²·score² + b², (a, b) fit on validation" if calib == "cal" else ""
    spread = "one judge scores all, so bars omit judge retraining" if pairing == "shared" else "each backbone has its own judge"
    return [
        f"{problem} test set · every method scores the prediction of a pretrained Transolver backbone",
        f"Points: mean over {n_targets} backbones · bars: std ({spread})",
        f"Metric: {meaning}{calibration}",
        r"Judge score: $u=\sqrt{(f-\bar{g})^2+\sigma_g^2}$ " + f"({judge_lines})",
        "Gray: Ensemble judge = other 4 backbones as g · Disagreement = |f − f'| · REEF-GP, LUNO-LA: own std",
        COST_AXES[cost_axis][2],
    ]


def panel_figure(n_panels, caption_lines):
    """An empty figure: n_panels panels in a row, a margin for the legend on the right, the caption below.

    Returns the figure, its axes and the anchor of the legend (figure coordinates).
    """
    # Layout in inches: panels of fixed size
    panel_w, panel_h, gap, left, right, top = 3.1, 2.6, 0.15, 0.8, 2.7, 0.4
    width = left + n_panels * panel_w + (n_panels - 1) * gap + right
    # Each topic on its own line(s); continuation lines indented. Lines with math are not wrapped: their source is longer than they render
    chars = int(18.5 * (width - left - 0.2))  # about 18.5 characters per inch at 7.5 pt
    caption = [part for line in caption_lines for part in ([line] if "$" in line else textwrap.wrap(line, chars, subsequent_indent="    "))]
    bottom = 0.65 + 0.15 * len(caption)
    height = bottom + panel_h + top

    fig, axes = plt.subplots(1, n_panels, figsize=(width, height), sharey=True, squeeze=False, facecolor="white")
    fig.subplots_adjust(left=left / width, right=1 - right / width, top=1 - top / height, bottom=bottom / height, wspace=gap / panel_w)
    fig.text(left / width, 0.1 / height, "\n".join(caption), fontsize=7.5, color=GRAY, va="bottom", ha="left", linespacing=1.4)
    for ax in axes[0]:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=GRAY, labelsize=8)
    return fig, axes[0], (1 - (right - 0.15) / width, 1 - top / height)


def marker_of(run):
    """Marker of a judge configuration: its number of blocks if it is weight-tied, else its size."""
    return SIZE_MARKERS.get(run.size, "o") if np.isnan(run.blocks) else BLOCK_MARKERS.get(int(run.blocks), "o")


def draw_line(ax, summary, runs, metric, cost, color, linestyle="-"):
    """The judge configurations in `runs` as one line, ordered by their cost."""
    calib = FIGURES[metric][0]
    points = []  # (x, y, std of y, marker)
    for run in runs.itertuples():
        x, y = get(summary, run.method, run.config, cost), get(summary, run.method, run.config, metric, "u", calib)
        if x is not None and y is not None:
            points.append((x["mean"], y["mean"], y["std"], marker_of(run)))
    points.sort()
    ax.errorbar([p[0] for p in points], [p[1] for p in points], yerr=[p[2] for p in points], color=color, linestyle=linestyle,
                linewidth=2, capsize=2.5, elinewidth=1, zorder=3)
    for x, y, _, marker in points:
        ax.plot([x], [y], marker=marker, color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.5, zorder=4)


def draw_references(ax, summary, metric, cost):
    """The reference methods in gray: a point at their cost, or a horizontal line if they have none."""
    calib = FIGURES[metric][0]
    for method, (_, score, marker) in REFERENCES.items():
        x, y = get(summary, method, "-", cost), get(summary, method, "-", metric, score, calib)
        if y is None or np.isnan(y["mean"]):
            continue
        if marker is None or x is None:
            ax.axhline(y["mean"], color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
        else:
            ax.errorbar([x["mean"]], [y["mean"]], yerr=[y["std"]], color=GRAY, marker=marker, markersize=11 if marker == "*" else 7.5,
                        markeredgecolor="white", markeredgewidth=1.2, capsize=2.5, elinewidth=1, zorder=5)


def marker_handles(runs):
    """Legend entries of the markers that occur in `runs`."""
    entry = lambda marker, label: Line2D([], [], color=TEXT, marker=marker, linestyle="none", markersize=6.5, label=label)
    handles = [entry(marker, f"Judge size: {size}") for size, marker in SIZE_MARKERS.items() if size in set(runs["size"])]
    handles += [entry(marker, f"Weight-tied: {blocks} block{'s' if blocks > 1 else ''} in the cell")
                for blocks, marker in BLOCK_MARKERS.items() if blocks in set(runs.blocks)]
    return handles


def reference_handles():
    handles = []
    for label, _, marker in REFERENCES.values():
        if marker is None:
            handles.append(Line2D([], [], color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)), label=label))
        else:
            handles.append(Line2D([], [], color=GRAY, marker=marker, linestyle="none", markersize=10 if marker == "*" else 7, label=label))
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

    for ax, data in zip(axes, datas):
        for (epochs, width), runs_of_line in runs[runs.data == data].groupby(["epochs", "width"], dropna=False):
            draw_line(ax, summary, runs_of_line, metric, cost, EPOCH_COLORS.get(epochs, GRAY), WIDTH_LINESTYLES.get(width, "-"))
        draw_references(ax, summary, metric, cost)

    handles = [Line2D([], [], color=EPOCH_COLORS.get(epochs, GRAY), linewidth=2, label=f"Judge, {epochs} epochs")
               for epochs in sorted(runs.epochs.unique(), reverse=True)]
    handles += [Line2D([], [], color=TEXT, linewidth=2, linestyle=WIDTH_LINESTYLES.get(width, "-"), label=f"Width {width:.0f}") for width in widths]
    handles += marker_handles(runs) + reference_handles()
    titles = [f"Judge data: {data}" + (" (extra data)" if data.startswith("pool") else "") for data in datas]
    finish_figure(fig, axes, titles, metric, cost_axis, handles, legend_anchor, out_path)


def comparison_figure(summary, runs, metric, cost_axis, out_path, problem, pairing, n_targets, iterations):
    """All judge methods on the data setting COMPARISON_DATA: metric against the cost, one panel per training length.

    Weight-tied judges have one colored line per width, every other judge method one black line. Ensembles (ens_*)
    are drawn solid, single-network judges (olgp/judge/single.py) dashed.
    """
    cost = COST_AXES[cost_axis][0]
    runs = runs[runs.data == COMPARISON_DATA]
    lengths = sorted(runs.epochs.unique())
    lines = runs[["method", "width"]].drop_duplicates().sort_values(["method", "width"], na_position="first")
    color_of = lambda width: WIDTH_COLORS.get(width, TEXT)
    linestyle_of = lambda method: "-" if method.startswith("ens_") else "--"
    judge_lines = (f"black: plain Transolvers · colored: weight-tied Transolvers, a cell of blocks iterated {iterations} times, "
                   "one line per width; a marker is a number of distinct blocks (tiny has 2, small 4) · "
                   "solid: ensemble of 5 members · dashed: one member with an estimated spread")
    caption = figure_caption(problem, metric, cost_axis, pairing, n_targets, "black and colored lines")
    caption.insert(4, "Judges: " + judge_lines + f" · judge data: {COMPARISON_DATA}")
    fig, axes, legend_anchor = panel_figure(len(lengths), caption)

    for ax, epochs in zip(axes, lengths):
        for line in lines.itertuples():
            same_width = runs.width.isna() if np.isnan(line.width) else runs.width == line.width
            draw_line(ax, summary, runs[(runs.epochs == epochs) & (runs.method == line.method) & same_width], metric, cost, color_of(line.width),
                      linestyle_of(line.method))
        draw_references(ax, summary, metric, cost)

    handles = [Line2D([], [], color=color_of(line.width), linewidth=2, linestyle=linestyle_of(line.method),
                      label=line.method + ("" if np.isnan(line.width) else f", width {line.width:.0f}")) for line in lines.itertuples()]
    handles += marker_handles(runs) + reference_handles()
    finish_figure(fig, axes, [f"Judges trained for {epochs} epochs" for epochs in lengths], metric, cost_axis, handles, legend_anchor, out_path)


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
    if runs.method.nunique() > 1:
        os.makedirs(os.path.join(out_dir, "comparison"), exist_ok=True)
        for metric, cost_axis in figures:
            out_path = os.path.join(out_dir, "comparison", f"{cost_axis}_{metric}.png")
            comparison_figure(summary, runs, metric, cost_axis, out_path, cfg.problem.name, args.pairing, n_targets, cfg.judge.recurrent.iterations)
    print(f"\nTables and figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
