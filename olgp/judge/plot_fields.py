"""
Field figures of the judge benchmark, in the style of olgp/compare_results.py: for every judge configuration, the
fields on the mesh of three test samples (25th, 50th and 75th percentile of the error of backbone 0).

    Row 1, target:    truth y, prediction f of backbone 0, its error |f - y|
    Row 2, judge:     judge mean g, its own error |g - y|, d = |f - g|, sigma_g, judge std (calibrated)
    Row 3, baselines: calibrated std of the reference methods

Calibrated std = sqrt(a^2 score^2 + b^2), with (a, b) fitted on the validation set by evaluate.py.
Shared color scales: |f - y| and every calibrated std (they estimate the same error); |g - y|, d and sigma_g.

Outputs: Out/Judge/<Problem>/report/<method>/fields/<config>/sample_<25th|50th|75th>.png

Usage (after evaluate.py):
    python -m olgp.judge.plot_fields                                  # every evaluated configuration
    python -m olgp.judge.plot_fields --configs tiny__all500__ep500
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from olgp.compare_results import scatter_field
from olgp.judge.common import (SHARED_ENSEMBLE, TARGETS, judge_root, load_cfg, load_judge, load_targets, percentile_samples,
                               rel_l2_per_sample)
from olgp.judge.evaluate import load_results
from olgp.judge.metrics import calibrated_std, judge_scores
from olgp.judge.report import REFERENCES

TARGET = TARGETS[0]  # the backbone whose prediction is shown; judge 0 scores it
BASELINES = {"EnsJudge": "Ensemble judge", "Disagree2": "Disagreement", "REEFGP": "REEF-GP", "LA": "LUNO-LA"}  # short labels
N_COLS = 5


def calibration(results, method, config, score):
    """(a, b) that evaluate.py fitted for the target and this score, using all members of an ensemble."""
    rows = results[(results.method == method) & (results.config == config) & (results.target == TARGET)
                   & (results.score == score) & (results.calib == "cal")]
    members = pd.to_numeric(rows.members, errors="coerce").fillna(0)
    values = rows[members == members.max()].set_index("metric").value
    return values["cal_a"], values["cal_b"]


def baseline_scores(root, f_all):
    """Test-set score of each reference method for the target, computed as in evaluate.reference_rows."""
    f = f_all[TARGET]["test"]
    others = torch.stack([f_all[seed]["test"] for seed in TARGETS if seed != TARGET])
    neighbor = TARGETS[(TARGETS.index(TARGET) + 1) % len(TARGETS)]
    stored_std = lambda name: torch.load(os.path.join(root, "references", name, f"seed_{TARGET}.pt"), weights_only=True)["test"]["std"]
    return {
        "EnsJudge": judge_scores(f, others.mean(dim=0), others.std(dim=0))["u"],
        "Disagree2": (f - f_all[neighbor]["test"]).abs(),
        "REEFGP": stored_std("REEFGP"),
        "LA": stored_std("LA"),
    }


def plot_rows(rows, coords, title, path):
    """One figure, one row of panels (name, values, colormap, vmin, vmax) per entry of `rows`."""
    fig = plt.figure(figsize=(2.0 * N_COLS, 2.0 * len(rows)))
    for r, panels in enumerate(rows):
        for c, (name, values, cmap, vmin, vmax) in enumerate(panels):
            ax = fig.add_subplot(len(rows), N_COLS, r * N_COLS + c + 1)
            scatter_field(fig, ax, coords, values.numpy(), name, cmap, float(vmin), float(vmax))
    fig.suptitle(title, fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.05, top=0.9, wspace=0.15, hspace=0.35)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Field figures of the judge benchmark.")
    parser.add_argument("--method", default="ens_transolver")
    parser.add_argument("--configs", nargs="+", default=None, help="Judge configurations (default: every evaluated one)")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. problem=transolver/naca")
    args = parser.parse_args()

    cfg = load_cfg("config_judge", args.overrides)
    root = judge_root(cfg)
    results = load_results(root)
    f_all, y_all = load_targets(root)
    f, y = f_all[TARGET]["test"], y_all["test"]
    coords = torch.load(os.path.join(root, "targets", "data.pt"), weights_only=True)["coords_test"].numpy()
    samples = percentile_samples(f, y)
    sample_rl2 = rel_l2_per_sample(f, y)

    baselines = {name: calibrated_std(score, *calibration(results, name, "-", REFERENCES[name][1]))
                 for name, score in baseline_scores(root, f_all).items()}

    configs = args.configs or sorted(results[results.method == args.method].config.unique())
    for config in configs:
        g, sigma_g = load_judge(os.path.join(root, "runs", args.method, config, f"ensemble_{SHARED_ENSEMBLE}"))
        d = (f - g).abs()
        judge_std = calibrated_std(judge_scores(f, g, sigma_g)["u"], *calibration(results, args.method, config, "u"))
        out_dir = os.path.join(root, "report", args.method, "fields", config)
        os.makedirs(out_dir, exist_ok=True)

        for percentile, i in samples.items():
            error, judge_error = (f[i] - y[i]).abs(), (g[i] - y[i]).abs()
            field_range = (y[i].min(), y[i].max())
            error_range = (0, error.max())  # shared by the target's error and every calibrated std
            judge_range = (0, max(judge_error.max(), d[i].max()))
            rows = [
                [("Truth $y$", y[i], "viridis", *field_range),
                 (f"Prediction $f$ (backbone {TARGET})", f[i], "viridis", *field_range),
                 ("Target error $|f - y|$", error, "magma", *error_range)],
                [(r"Judge mean $\bar g$", g[i], "viridis", *field_range),
                 (r"Judge error $|\bar g - y|$", judge_error, "magma", *judge_range),
                 (r"$d = |f - \bar g|$", d[i], "magma", *judge_range),
                 (r"$\sigma_g$", sigma_g[i], "magma", *judge_range),
                 ("Judge std (cal.)", judge_std[i], "magma", *error_range)],
                [(f"{BASELINES[name]} std (cal.)", std[i], "magma", *error_range) for name, std in baselines.items()],
            ]
            title = (f"{cfg.problem.name}, test sample at the {percentile} percentile of the backbone's error "
                     f"(rL2 {100 * sample_rl2[i]:.2f} %) · judge {config}\n"
                     r"std (cal.) $=\sqrt{a^2 s^2 + b^2}$, $(a, b)$ fit on validation · same color scale: $|f - y|$ and every "
                     r"std (cal.); $|\bar g - y|$, $d$ and $\sigma_g$")
            plot_rows(rows, coords[i], title, os.path.join(out_dir, f"sample_{percentile}.png"))
        print(f"Saved figures: {out_dir}")


if __name__ == "__main__":
    main()
