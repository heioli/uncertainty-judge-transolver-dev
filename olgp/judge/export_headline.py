"""
Exports one judge configuration in the file format of the REEF-GP scripts, so that olgp/compare_results.py
lists it next to the other methods (row "Judge") and shows its predicted std in the sample figures.

    python olgp/judge/export_headline.py --config tiny__all500__ep500 [--calib cal] [--pairing shared]

Reads eval/results_long.csv (run evaluate.py first). Writes benchmarks_eval_UQ_Judge.yaml and
Judge_benchmark_data.pt to Out/Baselines/transolver/<Problem>/judge/Benchmarks/.
"""
import argparse
import os

import numpy as np
import torch
import yaml

from olgp.judge.common import N_MEMBERS, SHARED_ENSEMBLE, TARGETS, judge_root, load_cfg, load_targets, rel_l2_per_sample
from olgp.judge.evaluate import load_results
from olgp.judge.metrics import PROBABILISTIC, calibrated_std, ensemble_moments, judge_scores


def summarize(values):
    return {"values": [float(v) for v in values], "mean": float(np.mean(values)), "std": float(np.std(values))}


def main():
    parser = argparse.ArgumentParser(description="Export a judge configuration for olgp/compare_results.py.")
    parser.add_argument("--config", required=True, help="e.g. tiny__all500__ep500")
    parser.add_argument("--method", default="ens_transolver")
    parser.add_argument("--calib", default="cal", choices=["raw", "cal"])
    parser.add_argument("--pairing", default="shared", choices=["shared", "own"])
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. problem=transolver/naca")
    args = parser.parse_args()

    cfg = load_cfg("config_judge", args.overrides)
    root = judge_root(cfg)
    out_dir = os.path.join(cfg.workdir.base_path, "judge", "Benchmarks")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Metrics per target: the score u of the full ensemble
    df = load_results(root, args.pairing)
    df = df[(df.method == args.method) & (df.config == args.config) & (df.score == "u") & (df.calib == args.calib)]
    if df.empty:
        raise SystemExit(f"No evaluated rows for {args.method} {args.config}. Run olgp/judge/evaluate.py first.")
    n_members = df.members.map(lambda m: int(m) if m.isdigit() else 0)
    df = df[n_members == n_members.max()].sort_values("target")
    values = lambda metric, subset="all": df[(df.metric == metric) & (df.subset == subset)].value.to_numpy()
    metrics = {metric: summarize(values(metric)) for metric in PROBABILISTIC + ("energy",)}
    metrics["quantiles"] = {q: {metric: summarize(values(metric, q)) for metric in PROBABILISTIC}
                            for q in ("Q1", "Q2", "Q3", "Q4") if (df.subset == q).any()}
    with open(os.path.join(out_dir, "benchmarks_eval_UQ_Judge.yaml"), "w") as file:
        yaml.dump({"judge": vars(args), "metrics": metrics}, file)

    # 2. Fields of the first target for the sample figures: the test samples at the 25th, 50th and 75th
    #    percentile of the backbone's error, chosen as in olgp/uq/uq_evaluator.py
    target = TARGETS[0]
    ensemble = SHARED_ENSEMBLE if args.pairing == "shared" else target
    f_all, y = load_targets(root)
    f, y = f_all[target]["test"], y["test"]
    order = torch.argsort(rel_l2_per_sample(f, y))
    samples = [order[int(len(order) * q)].item() for q in (0.25, 0.50, 0.75)]

    run_dir = os.path.join(root, "runs", args.method, args.config, f"ensemble_{ensemble}")
    if os.path.exists(os.path.join(run_dir, "judge.pt")):
        judge = torch.load(os.path.join(run_dir, "judge.pt"), weights_only=True)["test"]
        judge_mean, judge_std = judge["mean"][samples], judge["std"][samples]
    else:
        members = [torch.load(os.path.join(run_dir, f"member_{k}", "predictions.pt"), weights_only=True)["test"][samples] for k in range(N_MEMBERS)]
        judge_mean, judge_std = ensemble_moments(torch.stack(members))
    std = judge_scores(f[samples], judge_mean, judge_std)["u"]
    if args.calib == "cal":
        a, b = (values(name)[0] for name in ("cal_a", "cal_b"))  # fitted by evaluate.py for this target
        std = calibrated_std(std, a, b)

    coords = torch.load(os.path.join(root, "targets", "data.pt"), weights_only=True)["coords_test"]
    torch.save({"global": {
        "indices": samples,
        "pts": coords[samples].unsqueeze(0).numpy(),
        "gt": y[samples].numpy().flatten(),
        "pred": f[samples].numpy().flatten(),
        "std": std.numpy().flatten(),
    }}, os.path.join(out_dir, "Judge_benchmark_data.pt"))
    print(f"Exported {args.method} {args.config} ({args.calib}, {len(values('nll'))} targets) to {out_dir}")


if __name__ == "__main__":
    main()
