"""
Offline evaluation of judges and reference methods on common targets: the pretrained backbones f_s, s = 0..4.

A judge gives a mean g and a standard deviation sigma_g at every mesh point. Its scores for the target f_s are
    d = |f_s - g|,    sigma = sigma_g,    u = sqrt(d^2 + sigma_g^2),
and the predictive distribution is N(f_s, score^2) ("raw") or N(f_s, a^2 score^2 + b^2) with a and b fitted on
the validation split ("cal"). The mean is always the backbone's prediction, except for the reference methods MC
Dropout, PNO and input perturbation: they predict the mean of their forward passes, and are scored on its error.

A judge is trained without any backbone, so by default one judge (index 0) scores all five targets: the spread
over targets then shows the variation between backbones, not that of retraining the judge. With --pairing own,
target s is scored by its own repetition of the judge (index s). For a single-network judge (olgp/judge/single.py),
repetition k is member k of ensemble 0 with its estimated spread.

Inputs, under Out/Judge/<Problem>/ (targets and references are written by prepare.py):
    targets/                               backbone predictions and the truth
    references/<Method>/seed_<s>.pt        predictions of REEF-GP, LUNO-LA and the methods of SAMPLING_METHODS
    runs/<method>/<config>/ensemble_<e>/   member_<k>/predictions.pt for an ensemble (combined here), or
                                           judge.pt = {"val": {"mean", "std"}, "test": {"mean", "std"}}
                                           (trained members, or those of tolerance.py: <method>_tol)
Outputs: eval/rows/ (one file per method, configuration, target and judge index; reused unless --force) and
eval/results_long.csv with the columns of COLUMNS.

Usage:
    python olgp/judge/evaluate.py --jobs 4
"""
import argparse
import functools
import glob
import multiprocessing
import os

import pandas as pd
import torch
import yaml

from olgp.judge.common import (N_MEMBERS, SAMPLING_METHODS, SHARED_ENSEMBLE, TARGETS, backbone_dir, judge_root, load_cfg, load_ood_scores,
                               load_targets, rel_l2_per_sample)
from olgp.judge.metrics import (calibrated_std, energy_score, ensemble_moments, fit_variance_calibration, judge_scores, ood_subsets,
                                probabilistic_metrics, ranking_metrics)

# One row is one number. `ensemble` is the index of the judge that scored the target, `members` the number of
# ensemble members used; both are "-" where they do not apply, as are `score` and `calib` for costs and diagnostics.
COLUMNS = ["method", "config", "target", "ensemble", "score", "members", "calib", "subset", "metric", "value"]
REFERENCES = ("EnsJudge", "Disagree2", "Const", "REEFGP", "LA", *SAMPLING_METHODS)
SMALLER_ENSEMBLES = (1, 2, 3)  # member counts evaluated next to the full ensemble (score u only)
SPLITS = ("val", "test")
THREADS_PER_JOB = 4  # CPU threads of each process with --jobs > 1; PyTorch's default makes the processes compete for the cores


def load_results(root, pairing="shared"):
    """eval/results_long.csv with one judge per target: index 0 for every target ("shared") or index = target ("own")."""
    df = pd.read_csv(os.path.join(root, "eval", "results_long.csv"), dtype={"members": str, "ensemble": str})
    judge_index = str(SHARED_ENSEMBLE) if pairing == "shared" else df.target.astype(str)
    return df[(df.ensemble == "-") | (df.ensemble == judge_index)]


# ==========================================
# Rows of one score
# ==========================================
def scalar_rows(values, members="-"):
    """Rows of numbers that belong to no score: costs and diagnostics."""
    return [dict(score="-", members=members, calib="-", subset="all", metric=metric, value=value) for metric, value in values.items()]


def score_rows(mu, score, y, subsets, device, score_name, members="-", calibs=("raw", "cal")):
    """Metric rows of one uncertainty score. mu, score, y: {"val": [N, P], "test": [N, P]}."""
    rows = []

    def add(calib, subset, metrics):
        rows.extend(dict(score=score_name, members=members, calib=calib, subset=subset, metric=m, value=v) for m, v in metrics.items())

    sigma = {}
    if "raw" in calibs:
        sigma["raw"] = score["test"]
        # A monotone recalibration keeps the order, so the ranking metrics are computed once, on the raw score
        for subset, idx in subsets.items():
            add("raw", subset, ranking_metrics(mu["test"][idx], score["test"][idx], y["test"][idx]))
    if "cal" in calibs:
        a, b = fit_variance_calibration(score["val"], y["val"] - mu["val"])
        sigma["cal"] = calibrated_std(score["test"], a, b)
        add("cal", "all", {"cal_a": a, "cal_b": b})

    for calib in sigma:
        for subset, idx in subsets.items():
            add(calib, subset, probabilistic_metrics(mu["test"][idx], sigma[calib][idx], y["test"][idx]))
        add(calib, "all", {"energy": energy_score(mu["test"], sigma[calib], y["test"], device)})
    return rows


# ==========================================
# Judges
# ==========================================
def judge_rows(f, y, moments, subsets, device, members="-", score_names=("u", "d", "sigma")):
    """Rows of a judge with moments = {"val": (mean, std), "test": (mean, std)} for the backbone prediction f."""
    scores = {split: judge_scores(f[split], *moments[split]) for split in SPLITS}
    rows = []
    for name in score_names:
        score = {split: scores[split][name] for split in SPLITS}
        rows += score_rows(f, score, y, subsets, device, name, members)
    return rows


def diagnostic_rows(f, y, judge_mean, members="-"):
    """How accurate the judge is on the test set, and how its errors correlate with the target's."""
    errors = torch.stack([(f["test"] - y["test"]).flatten(), (judge_mean - y["test"]).flatten()])
    return scalar_rows({"judge_rL2": rel_l2_per_sample(judge_mean, y["test"]).mean().item(),
                        "error_corr": torch.corrcoef(errors)[0, 1].item()}, members)


def ensemble_rows(f, y, members, subsets, device):
    """Rows of an ensemble judge, members = {"val": [M, N, P], "test": [M, N, P]}."""
    n = len(members["test"])
    moments = {m: {split: ensemble_moments(members[split][:m]) for split in SPLITS} for m in (n,) + SMALLER_ENSEMBLES if m <= n}

    rows = judge_rows(f, y, moments[n], subsets, device, members=n)
    for m in SMALLER_ENSEMBLES:
        if m < n:
            rows += judge_rows(f, y, moments[m], subsets, device, members=m, score_names=("u",))
    rows += diagnostic_rows(f, y, moments[n]["test"][0], members=n)
    member_rl2 = torch.stack([rel_l2_per_sample(g, y["test"]).mean() for g in members["test"]])
    rows += scalar_rows({"member_rL2": member_rl2.mean().item()}, members=n)
    return rows


def stored_judge_rows(run_dir, f, y, subsets, device):
    """Rows of the judge stored in run_dir (.../ensemble_<e>), or None if it is not finished."""
    judge_path = os.path.join(run_dir, "judge.pt")
    member_paths = [os.path.join(run_dir, f"member_{k}", "predictions.pt") for k in range(N_MEMBERS)]
    if os.path.exists(judge_path):  # any judge, given by its mean and std
        judge = torch.load(judge_path, weights_only=True)
        moments = {split: (judge[split]["mean"], judge[split]["std"]) for split in SPLITS}
        rows = judge_rows(f, y, moments, subsets, device) + diagnostic_rows(f, y, moments["test"][0])
        cost = judge.get("meta", {})
    elif all(os.path.exists(path) for path in member_paths):  # an ensemble, given by its members
        runs = [torch.load(path, weights_only=True) for path in member_paths]
        rows = ensemble_rows(f, y, {split: torch.stack([run[split] for run in runs]) for split in SPLITS}, subsets, device)
        cost = {key: sum(run["meta"][key] for run in runs) for key in ("params", "train_time_s", "eval_ms_per_sample")}
        if "iterations" in runs[0]["meta"]:  # members solved to tolerance (olgp/judge/tolerance.py): mean over the members
            rows += scalar_rows({key: sum(run["meta"][key] for run in runs) / len(runs) for key in ("iterations", "iterations_at_cap")}, len(runs))
    else:
        return None
    return rows + scalar_rows({f"cost_{key}": cost[key] for key in ("params", "train_time_s", "eval_ms_per_sample") if key in cost})


# ==========================================
# Reference methods
# ==========================================
def backbone_cost(seed, overrides):
    """Parameters, training time and latency of one pretrained backbone, from its benchmark files."""
    benchmarks = os.path.join(backbone_dir(seed, overrides), "Benchmarks")
    with open(os.path.join(benchmarks, "benchmarks_train.yaml")) as file:
        train = yaml.safe_load(file)["metrics"]
    with open(os.path.join(benchmarks, "benchmarks_eval.yaml")) as file:
        latency = yaml.safe_load(file)["metrics"]["inference_latency_ms"]
    return {"params": train["total_params"], "train_time_s": 60 * train["total_time_min"], "eval_ms_per_sample": latency}


def is_trained_parameter(key):
    """Whether an entry of REEF-GP's state dict is a trained parameter (not a buffer, a prior or a kernel alias)."""
    return key.endswith((".weight", ".weight_orig", ".bias")) or (key.startswith("covar_module.") and key.endswith(("lengthscale", "outputscale")))


def fitted_method_cost(name, seed, n_test, overrides):
    """Cost of the fitted REEF-GP or LUNO-LA: size from its saved state, times as recorded by its script.

    REEF-GP: the trained parameters of its kernel, warp and noise networks. LUNO-LA trains nothing; its size is
    the number of last-layer weights that its Laplace posterior covers.
    """
    state_file = f"{'gp' if name == 'REEFGP' else 'la'}_state_dict_seed_{seed}.pth"
    state = torch.load(os.path.join(backbone_dir(seed, overrides), "Models", state_file), map_location="cpu", weights_only=False)
    params = state["mean"].numel() if name == "LA" else sum(value.numel() for key, value in state.items() if is_trained_parameter(key))
    with open(os.path.join(backbone_dir(None, overrides), "Benchmarks", f"benchmarks_eval_UQ_{name}_train_cost.yaml")) as file:
        recorded = yaml.safe_load(file)
    return {"params": params, "train_time_s": recorded["fit_metrics"]["fit_time_avg_sec"],
            "eval_ms_per_sample": 1000 * recorded["eval_metrics"]["eval_time_avg_sec"] / n_test}


def sampling_method_cost(name, seed, n_test, overrides):
    """Cost of a method of SAMPLING_METHODS: its own backbone if it needs one (input perturbation trains nothing)."""
    own_backbone = SAMPLING_METHODS[name]
    method_overrides = [*overrides, *own_backbone]
    cost = {"params": 0, "train_time_s": 0.0}
    if own_backbone:
        with open(os.path.join(backbone_dir(seed, method_overrides), "Benchmarks", "benchmarks_train.yaml")) as file:
            train = yaml.safe_load(file)["metrics"]
        cost = {"params": train["total_params"], "train_time_s": 60 * train["total_time_min"]}
    with open(os.path.join(backbone_dir(None, method_overrides), "Benchmarks", f"benchmarks_eval_UQ_{name}.yaml")) as file:
        eval_time = yaml.safe_load(file)["eval_metrics"]["eval_time_avg_sec"]
    return {**cost, "eval_ms_per_sample": 1000 * eval_time / n_test}


def reference_rows(name, target, f_all, y, subsets, device, root, overrides):
    """Rows of a reference method for one target, or None if it has no stored predictions."""
    f = f_all[target]
    others = [seed for seed in TARGETS if seed != target]
    if name == "EnsJudge":  # the other backbones as an ensemble judge of this one
        rows = ensemble_rows(f, y, {split: torch.stack([f_all[seed][split] for seed in others]) for split in SPLITS}, subsets, device)
        costs = [backbone_cost(seed, overrides) for seed in others]
        cost = {key: sum(c[key] for c in costs) for key in costs[0]}
    elif name == "Disagree2":  # disagreement with one other backbone
        other = TARGETS[(TARGETS.index(target) + 1) % len(TARGETS)]
        disagreement = {split: (f[split] - f_all[other][split]).abs() for split in SPLITS}
        rows = score_rows(f, disagreement, y, subsets, device, "d", members=1)
        cost = backbone_cost(other, overrides)
    elif name == "Const":  # one standard deviation for all points, fitted on validation: what a score must beat
        zero = {split: torch.zeros_like(f[split]) for split in SPLITS}
        rows = score_rows(f, zero, y, subsets, device, "const", calibs=("cal",))
        cost = {}
    else:  # REEF-GP, LUNO-LA or a sampling method: their own mean and std
        path = os.path.join(root, "references", name, f"seed_{target}.pt")
        if not os.path.exists(path):
            return None
        stored = torch.load(path, weights_only=True)
        mean, std = ({split: stored[split][key] for split in SPLITS} for key in ("mean", "std"))
        rows = score_rows(mean, std, y, subsets, device, "std")
        method_cost = sampling_method_cost if name in SAMPLING_METHODS else fitted_method_cost
        cost = method_cost(name, target, len(y["test"]), overrides)
    return rows + scalar_rows({f"cost_{key}": value for key, value in cost.items()})


# ==========================================
# Driver
# ==========================================
def rows_path(root, method, config, target, ensemble):
    return os.path.join(root, "eval", "rows", method, config, f"target_{target}__ensemble_{ensemble}.csv")


def evaluate_task(task, overrides):
    """Evaluates one (method, config, target, ensemble) and writes its rows file. Returns a status line."""
    method, config, target, ensemble = task
    cfg = load_cfg("config_judge", overrides)
    root = judge_root(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f_all, y = load_targets(root)
    subsets = ood_subsets(load_ood_scores(cfg), len(y["test"]))

    if method in REFERENCES:
        rows = reference_rows(method, target, f_all, y, subsets, device, root, overrides)
    else:
        rows = stored_judge_rows(os.path.join(root, "runs", method, config, f"ensemble_{ensemble}"), f_all[target], y, subsets, device)
    if rows is None:
        return f"not available: {method} {config} (judge {ensemble})"

    path = rows_path(root, *task)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table = pd.DataFrame(rows).assign(method=method, config=config, target=target, ensemble=ensemble)
    table[COLUMNS].to_csv(path, index=False)
    return f"evaluated {method} {config} target {target} (judge {ensemble})"


def main():
    parser = argparse.ArgumentParser(description="Evaluate judges and reference methods on the common targets.")
    parser.add_argument("--pairing", default="shared", choices=["shared", "own"],
                        help="Which judge scores target s: index 0 for every target (shared) or index s (own)")
    parser.add_argument("--force", action="store_true", help="Recompute rows files that already exist")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel processes")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. problem=transolver/naca")
    args = parser.parse_args()
    root = judge_root(load_cfg("config_judge", args.overrides))

    tasks = [(name, "-", target, "-") for name in REFERENCES for target in TARGETS]
    for run_dir in sorted(glob.glob(os.path.join(root, "runs", "*", "*", ""))):
        method, config = run_dir.split(os.sep)[-3:-1]
        tasks += [(method, config, target, SHARED_ENSEMBLE if args.pairing == "shared" else target) for target in TARGETS]
    if not args.force:
        tasks = [task for task in tasks if not os.path.exists(rows_path(root, *task))]

    print(f"{len(tasks)} evaluations to run")
    evaluate = functools.partial(evaluate_task, overrides=args.overrides)
    if args.jobs > 1:
        with multiprocessing.get_context("spawn").Pool(args.jobs, initializer=torch.set_num_threads, initargs=(THREADS_PER_JOB,)) as pool:
            for status in pool.imap_unordered(evaluate, tasks):
                print(status, flush=True)
    else:
        for task in tasks:
            print(evaluate(task), flush=True)

    files = sorted(glob.glob(os.path.join(root, "eval", "rows", "*", "*", "*.csv")))
    if files:
        out_path = os.path.join(root, "eval", "results_long.csv")
        pd.concat([pd.read_csv(file, dtype={"members": str, "ensemble": str}) for file in files]).to_csv(out_path, index=False)
        print(f"Collected {len(files)} rows files into {out_path}")


if __name__ == "__main__":
    main()
