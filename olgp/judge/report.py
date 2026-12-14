"""
Tables and figures of the judge benchmark, built from eval/results_long.csv (written by evaluate.py).

Outputs, under Out/Judge/<Problem>/report/:
    main_table.md / .tex              reference methods and chosen judge configurations, mean ± std over the targets
    ablation_table.md                 every judge configuration
    <method>/params_<metric>.png      metric against the number of parameters, one panel per data setting
    <method>/time_<metric>.png        metric against the training time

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
    """One row per evaluated judge configuration: method, config, size, data, epochs."""
    runs = summary.index.to_frame(index=False)[["method", "config"]].drop_duplicates()
    runs = runs[~runs.method.isin(REFERENCES)]
    parts = runs.config.str.split("__", expand=True).reindex(columns=range(3))
    return runs.assign(size=parts[0], data=parts[1], epochs=pd.to_numeric(parts[2].str[2:]))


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
def figure_caption(problem, metric, cost_axis, pairing, n_targets):
    """A few short lines, one topic each: setting, error bars, metric, scores, cost axis."""
    calib, _, meaning = FIGURES[metric]
    calibration = " · variance a²·score² + b², (a, b) fit on validation" if calib == "cal" else ""
    spread = "one judge scores all, so bars omit judge retraining" if pairing == "shared" else "each backbone has its own judge"
    return [
        f"{problem} test set · every method scores the prediction of a pretrained Transolver backbone",
        f"Points: mean over {n_targets} backbones · bars: std ({spread})",
        f"Metric: {meaning}{calibration}",
        r"Judge score: $u=\sqrt{(f-\bar{g})^2+\sigma_g^2}$ (colored lines)",
        "Gray: Ensemble judge = other 4 backbones as g · Disagreement = |f − f'| · REEF-GP, LUNO-LA: own std",
        COST_AXES[cost_axis][2],
    ]


def draw_panel(ax, summary, runs, metric, cost):
    """One panel: the judge configurations in `runs` as one line per training length, and the reference methods in gray."""
    calib = FIGURES[metric][0]
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=GRAY, labelsize=8)

    for epochs, runs_of_length in runs.groupby("epochs"):
        color = EPOCH_COLORS.get(epochs, GRAY)
        points = []  # (x, y, std of y, size)
        for run in runs_of_length.itertuples():
            x, y = get(summary, run.method, run.config, cost), get(summary, run.method, run.config, metric, "u", calib)
            if x is not None and y is not None:
                points.append((x["mean"], y["mean"], y["std"], run.size))
        points.sort()
        ax.errorbar([p[0] for p in points], [p[1] for p in points], yerr=[p[2] for p in points], color=color, linewidth=2, capsize=2.5, elinewidth=1, zorder=3)
        for x, y, _, size in points:
            ax.plot([x], [y], marker=SIZE_MARKERS.get(size, "o"), color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.5, zorder=4)

    for method, (_, score, marker) in REFERENCES.items():
        x, y = get(summary, method, "-", cost), get(summary, method, "-", metric, score, calib)
        if y is None or np.isnan(y["mean"]):
            continue
        if marker is None or x is None:
            ax.axhline(y["mean"], color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=2)
        else:
            ax.errorbar([x["mean"]], [y["mean"]], yerr=[y["std"]], color=GRAY, marker=marker, markersize=11 if marker == "*" else 7.5,
                        markeredgecolor="white", markeredgewidth=1.2, capsize=2.5, elinewidth=1, zorder=5)
    ax.set_xscale("log")  # after drawing, so that the limits follow the data


def figure_legend(fig, runs, anchor):
    """Legend in the right margin: training lengths (color), judge sizes (marker shape) and reference methods (gray)."""
    handles = [Line2D([], [], color=EPOCH_COLORS.get(epochs, GRAY), linewidth=2, label=f"Judge, {epochs} epochs") for epochs in sorted(runs.epochs.unique(), reverse=True)]
    handles += [Line2D([], [], color=TEXT, marker=marker, linestyle="none", markersize=6.5, label=f"Judge size: {size}")
                for size, marker in SIZE_MARKERS.items() if size in set(runs["size"])]
    for label, _, marker in REFERENCES.values():
        if marker is None:
            handles.append(Line2D([], [], color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)), label=label))
        else:
            handles.append(Line2D([], [], color=GRAY, marker=marker, linestyle="none", markersize=10 if marker == "*" else 7, label=label))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=anchor, frameon=False, fontsize=8)


def ablation_figure(summary, runs, metric, cost_axis, out_path, problem, pairing):
    """Metric against the cost of the method, one panel per judge data setting."""
    cost, x_label, _ = COST_AXES[cost_axis]
    datas = sorted(runs.data.unique(), key=lambda data: (not data.startswith("all"), data))
    n_targets = int(get(summary, "EnsJudge", "-", "nll", "u", "raw")["n"])

    # Layout in inches: panels of fixed size, the legend in the right margin, the caption below
    panel_w, panel_h, gap, left, right, top = 3.1, 2.6, 0.15, 0.8, 2.7, 0.4
    width = left + len(datas) * panel_w + (len(datas) - 1) * gap + right
    # Each topic on its own line(s); continuation lines indented. Lines with math are not wrapped: their source is longer than they render
    chars = int(18.5 * (width - left - 0.2))  # about 18.5 characters per inch at 7.5 pt
    caption = [part for line in figure_caption(problem, metric, cost_axis, pairing, n_targets)
               for part in ([line] if "$" in line else textwrap.wrap(line, chars, subsequent_indent="    "))]
    bottom = 0.65 + 0.15 * len(caption)
    height = bottom + panel_h + top

    fig, axes = plt.subplots(1, len(datas), figsize=(width, height), sharey=True, squeeze=False, facecolor="white")
    fig.subplots_adjust(left=left / width, right=1 - right / width, top=1 - top / height, bottom=bottom / height, wspace=gap / panel_w)
    for ax, data in zip(axes[0], datas):
        draw_panel(ax, summary, runs[runs.data == data], metric, cost)
        ax.set_title(f"Judge data: {data}" + (" (extra data)" if data.startswith("pool") else ""), fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel(x_label, fontsize=8.5, color=TEXT)
    axes[0][0].set_ylabel(FIGURES[metric][1], fontsize=8.5, color=TEXT)
    figure_legend(fig, runs, anchor=(1 - (right - 0.15) / width, 1 - top / height))
    fig.text(left / width, 0.1 / height, "\n".join(caption), fontsize=7.5, color=GRAY, va="bottom", ha="left", linespacing=1.4)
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

    for method, runs_of_method in runs.groupby("method"):
        os.makedirs(os.path.join(out_dir, method), exist_ok=True)
        for metric in FIGURES:
            for cost_axis in COST_AXES:
                out_path = os.path.join(out_dir, method, f"{cost_axis}_{metric}.png")
                ablation_figure(summary, runs_of_method, metric, cost_axis, out_path, cfg.problem.name, args.pairing)
    print(f"\nTables and figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
