"""
Field figures of the judge benchmark, in the style of olgp/compare_results.py: for every judge configuration, the
fields on the mesh of three test samples (25th, 50th and 75th percentile of the error of backbone 0).

    Row 1, target:    truth y, prediction f of backbone 0, its error |f - y|
    Row 2, judge:     judge mean g, its own error |g - y|, then the score step by step: d = |f - g|, sigma_g,
                      u = sqrt(d^2 + sigma_g^2) and the calibrated std sqrt(a^2 u^2 + b^2)
    Row 3, baselines: calibrated std sqrt(a^2 s^2 + b^2) of the reference methods, each with its own score s.
                      The 4 other backbones appear twice: with u, and with their spread sigma_g alone, which is the
                      uncertainty of a standard deep ensemble

(a, b) are fitted on the validation set by evaluate.py, separately for every method.
Shared color scales: |f - y| and every calibrated std (they estimate the same error); |g - y|, d, sigma_g and u.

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

TARGET = TARGETS[0]  # the backbone whose prediction is shown; judge 0 scores it
BASELINES = {  # (method, score in evaluate.py) -> heading: the method and its score s
    ("EnsJudge", "u"): "Judge = 4 other backbones\n" + r"$s = u = \sqrt{d^2 + \sigma_g^2}$",
    ("EnsJudge", "sigma"): "Spread of 4 other backbones\n" + r"$s = \sigma_g$",
    ("Disagree2", "d"): "Judge = 1 other backbone\n" + r"$s = d = |f - g|$",
    ("REEFGP", "std"): "REEF-GP\n" + r"$s$ = its predicted std",
    ("LA", "std"): "LUNO-LA\n" + r"$s$ = its predicted std",
}
N_COLS = 6


def calibration(results, method, config, score):
    """(a, b) that evaluate.py fitted for the target and this score, using all members of an ensemble."""
    rows = results[(results.method == method) & (results.config == config) & (results.target == TARGET)
                   & (results.score == score) & (results.calib == "cal")]
    members = pd.to_numeric(rows.members, errors="coerce").fillna(0)
    values = rows[members == members.max()].set_index("metric").value
    return values["cal_a"], values["cal_b"]


def baseline_scores(root, f_all):
    """Test-set scores of the reference methods (keys of BASELINES) for the target, computed as in evaluate.reference_rows."""
    f = f_all[TARGET]["test"]
    others = torch.stack([f_all[seed]["test"] for seed in TARGETS if seed != TARGET])
    neighbor = TARGETS[(TARGETS.index(TARGET) + 1) % len(TARGETS)]
    stored_std = lambda name: torch.load(os.path.join(root, "references", name, f"seed_{TARGET}.pt"), weights_only=True)["test"]["std"]
    ensemble = judge_scores(f, others.mean(dim=0), others.std(dim=0))
    return {
        ("EnsJudge", "u"): ensemble["u"],
        ("EnsJudge", "sigma"): ensemble["sigma"],
        ("Disagree2", "d"): (f - f_all[neighbor]["test"]).abs(),
        ("REEFGP", "std"): stored_std("REEFGP"),
        ("LA", "std"): stored_std("LA"),
    }


def plot_rows(rows, coords, title, path):
    """One figure, one row of panels (name, values, colormap, vmin, vmax) per entry of `rows`."""
    fig = plt.figure(figsize=(2.0 * N_COLS, 2.0 * len(rows)))
    for r, panels in enumerate(rows):
        for c, (name, values, cmap, vmin, vmax) in enumerate(panels):
            ax = fig.add_subplot(len(rows), N_COLS, r * N_COLS + c + 1)
            scatter_field(fig, ax, coords, values.numpy(), name, cmap, float(vmin), float(vmax))
    fig.suptitle(title, fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.05, top=0.86, wspace=0.15, hspace=0.5)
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

    baselines = {(method, score): calibrated_std(values, *calibration(results, method, "-", score))
                 for (method, score), values in baseline_scores(root, f_all).items()}

    configs = args.configs or sorted(results[results.method == args.method].config.unique())
    for config in configs:
        g, sigma_g = load_judge(os.path.join(root, "runs", args.method, config, f"ensemble_{SHARED_ENSEMBLE}"))
        d = (f - g).abs()
        u = judge_scores(f, g, sigma_g)["u"]
        a, b = calibration(results, args.method, config, "u")
        judge_std = calibrated_std(u, a, b)
        out_dir = os.path.join(root, "report", args.method, "fields", config)
        os.makedirs(out_dir, exist_ok=True)

        for percentile, i in samples.items():
            error, judge_error = (f[i] - y[i]).abs(), (g[i] - y[i]).abs()
            field_range = (y[i].min(), y[i].max())
            error_range = (0, error.max())  # shared by the target's error and every calibrated std
            judge_range = (0, max(judge_error.max(), u[i].max()))  # u >= d and u >= sigma_g
            rows = [
                [("Truth\n$y$", y[i], "viridis", *field_range),
                 (f"Prediction of backbone {TARGET}\n$f$", f[i], "viridis", *field_range),
                 ("Backbone error (the target)\n$|f - y|$", error, "magma", *error_range)],
                [("Judge mean\n" + r"$\bar g$", g[i], "viridis", *field_range),
                 ("Judge's own error\n" + r"$|\bar g - y|$", judge_error, "magma", *judge_range),
                 ("Disagreement\n" + r"$d = |f - \bar g|$", d[i], "magma", *judge_range),
                 ("Judge spread\n" + r"$\sigma_g$", sigma_g[i], "magma", *judge_range),
                 ("Raw score\n" + r"$u = \sqrt{d^2 + \sigma_g^2}$", u[i], "magma", *judge_range),
                 (f"Calibrated std, $a$ = {a:.2f}, $b$ = {b:.4f}\n" + r"$\sqrt{a^2 u^2 + b^2}$", judge_std[i], "magma", *error_range)],
                [(BASELINES[key], std[i], "magma", *error_range) for key, std in baselines.items()],
            ]
            title = (f"{cfg.problem.name}, test sample at the {percentile} percentile of the backbone's error "
                     f"(rL2 {100 * sample_rl2[i]:.2f} %) · judge {args.method} {config}\n"
                     r"Row 3: calibrated std $\sqrt{a^2 s^2 + b^2}$ of the reference methods · $(a, b)$ fitted on validation, per method"
                     "\n"
                     r"Same color scale: $|f - y|$ and every calibrated std; $|\bar g - y|$, $d$, $\sigma_g$ and $u$")
            plot_rows(rows, coords[i], title, os.path.join(out_dir, f"sample_{percentile}.png"))
        print(f"Saved figures: {out_dir}")


if __name__ == "__main__":
    main()
