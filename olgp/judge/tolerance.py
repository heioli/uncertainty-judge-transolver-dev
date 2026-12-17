"""
Tolerance-solved judges: the trained members of a weight-tied method, evaluated again with a stopping rule instead of
a fixed number of iterations K. No member is retrained.

    fixed K (training and the default)   output = head(z_K)
    tolerance (this script)              a geometry stops at the first k with ||z_k - z_{k-1}|| / ||z_k|| <= threshold,
                                         and at k = max_iterations otherwise (`judge.tolerance` of the config)

The members of `runs/<method>/` are stored in the same layout and format under the method name with the suffix "_tol":

    runs/<method>_tol/<config>/ensemble_<e>/member_<k>/    predictions.pt and a copy of Models/best_model.pth

so single.py, evaluate.py, report.py and plot_fields.py read <method>_tol like any other method.

Usage (finished members are skipped):
    python -m olgp.judge.tolerance                                          # every trained member of ens_recurrent_hinge
    python -m olgp.judge.tolerance --configs h64b2__all500__ep500
    python -m olgp.judge.tolerance --force judge.tolerance.threshold=1e-2   # solve again, with another threshold
"""
import argparse
import glob
import os
import shutil

import torch

from olgp.judge.common import TOLERANCE_SUFFIX, judge_root, latency_ms, load_cfg, load_dataset, rel_l2_per_sample, split_indices
from olgp.judge.train_member import build_model
from olgp.normalize import StandardScaler
from olgp.utils import atomic_save


@torch.no_grad()
def solve_split(model, scaler_X, scaler_U, X, device, batch_size=10):
    """Predictions in physical units [N, P] and the number of iterations of each geometry [N], on the CPU."""
    outputs, iterations = [], []
    for x in X.split(batch_size):
        z, k = model.solve(scaler_X.transform(x.to(device)))
        outputs.append(scaler_U.inverse(model.head(z)).squeeze(-1).cpu())
        iterations.append(k.cpu())
    return torch.cat(outputs), torch.cat(iterations)


def main():
    parser = argparse.ArgumentParser(description="Solve trained weight-tied judge members to tolerance.")
    parser.add_argument("--method", default="ens_recurrent_hinge", help="Method of the trained members")
    parser.add_argument("--configs", nargs="+", default=None, help="Judge configurations (default: every trained one)")
    parser.add_argument("--force", action="store_true", help="Solve members that already exist again")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. judge.tolerance.threshold=1e-2")
    args = parser.parse_args()

    base_cfg = load_cfg("config_judge", args.overrides)
    runs = os.path.join(judge_root(base_cfg), "runs")
    device = torch.device(base_cfg.settings.device)
    X, U = load_dataset(base_cfg)
    split = split_indices(base_cfg, len(X))
    out_method = args.method + TOLERANCE_SUFFIX

    for config in args.configs or sorted(os.listdir(os.path.join(runs, args.method))):
        cfg = load_cfg("config_judge", [f"judge.method={out_method}", f"judge.size={config.split('__')[0]}"] + args.overrides)
        for stored_path in sorted(glob.glob(os.path.join(runs, args.method, config, "ensemble_*", "member_*", "predictions.pt"))):
            member_dir = os.path.dirname(stored_path)
            out_dir = os.path.join(runs, out_method, os.path.relpath(member_dir, os.path.join(runs, args.method)))
            out_path = os.path.join(out_dir, "predictions.pt")
            if os.path.exists(out_path) and not args.force:
                continue

            checkpoint_path = os.path.join(member_dir, "Models", "best_model.pth")
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            model = build_model(cfg).to(device).eval()
            model.load_state_dict(checkpoint["model_state_dict"])
            scaler_X = StandardScaler(checkpoint["X_mean"], checkpoint["X_std"])
            scaler_U = StandardScaler(checkpoint["U_mean"], checkpoint["U_std"])

            out, iterations = {}, {}
            for name in ("val", "test"):
                out[name], iterations[name] = solve_split(model, scaler_X, scaler_U, X[split[name]], device)
            rl2 = {name: rel_l2_per_sample(out[name], U[split[name]]).mean().item() for name in out}

            meta = torch.load(stored_path, weights_only=True)["meta"]
            del meta["rl2_test_per_iteration"]  # belongs to the fixed number of iterations
            out["meta"] = {
                **meta,
                "rl2_val": rl2["val"],
                "rl2_test": rl2["test"],
                "eval_ms_per_sample": latency_ms(model, scaler_X, X[split["test"]], device),
                "tolerance": model.tolerance,
                "max_iterations": model.max_iterations,
                "iterations": iterations["test"].float().mean().item(),  # per test geometry
                "iterations_at_cap": (iterations["test"] == model.max_iterations).float().mean().item(),  # fraction of the test geometries
            }
            os.makedirs(os.path.join(out_dir, "Models"), exist_ok=True)
            shutil.copy2(checkpoint_path, os.path.join(out_dir, "Models", "best_model.pth"))  # single.py rebuilds the member from it
            atomic_save(out, out_path)
            print(f"{out_method} {config} {os.path.basename(member_dir)}: rL2 test {100 * rl2['test']:.3f} % (fixed K: {100 * meta['rl2_test']:.3f} %), "
                  f"{out['meta']['iterations']:.1f} iterations, {100 * out['meta']['iterations_at_cap']:.0f} % at the cap", flush=True)


if __name__ == "__main__":
    main()
