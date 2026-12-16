"""
Single-network judges: one trained judge member gives the mean g, and an estimator of olgp/judge/spreads.py gives
its standard deviation sigma_g without any other member. No member is retrained.

The judge of member k of `runs/ens_<architecture>/<config>/ensemble_0/` is stored as

    runs/<spread>_<architecture>/<config>/ensemble_<k>/judge.pt

so repetition k of a single-network judge is member k. evaluate.py, report.py and plot_fields.py read this file like
any other judge: by default judge 0 scores every backbone, with --pairing own judge s scores backbone s.

Usage (finished judges are skipped):
    python -m olgp.judge.single                                                   # every trained member of every method
    python -m olgp.judge.single --method ens_recurrent --configs h64b2__all500__ep500
    python -m olgp.judge.single --spread head --force                             # fit again
"""
import argparse
import os
import time
from dataclasses import dataclass, field

import torch

from olgp.judge.common import N_MEMBERS, SHARED_ENSEMBLE, judge_root, judge_seed, load_cfg, load_dataset, split_indices
from olgp.judge.recurrent_transolver import RecurrentTransolver
from olgp.judge.spreads import SPREADS
from olgp.judge.train_member import build_model
from olgp.normalize import StandardScaler
from olgp.utils import atomic_save

SPLITS = ("train", "val", "test")  # "train" is the member's own training samples


@dataclass
class Member:
    """One trained judge member with its data: what a spread estimator can use. The dicts have one entry per split."""
    model: torch.nn.Module
    scaler_X: StandardScaler
    scaler_U: StandardScaler
    meta: dict                                  # the member's costs, from its predictions.pt
    X: dict = field(default_factory=dict)       # inputs [N, P, F], physical units, CPU
    y: dict = field(default_factory=dict)       # truth [N, P], physical units, CPU
    mean: dict = field(default_factory=dict)    # the member's prediction g [N, P], physical units, CPU
    states: dict = field(default_factory=dict)  # final hidden states [N, P, h], on the model's device


@torch.no_grad()
def final_states(model, x):
    """The hidden state [B, P, h] that the output layer of the model reads, and the model's output, for normalized inputs x."""
    output_norm = model.head[0] if isinstance(model, RecurrentTransolver) else model.blocks[-1].ln_3  # LayerNorm before the output layer
    captured = []
    hook = output_norm.register_forward_hook(lambda module, inputs, output: captured.append(inputs[0]))
    output = model(x, None)
    hook.remove()
    return captured[0], output


def load_member(cfg, member_dir, dataset, device, batch_size=10):
    """The trained member in member_dir with its predictions and hidden states. dataset = load_dataset(cfg)."""
    checkpoint = torch.load(os.path.join(member_dir, "Models", "best_model.pth"), map_location=device, weights_only=True)
    stored = torch.load(os.path.join(member_dir, "predictions.pt"), weights_only=True)
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    member = Member(model, StandardScaler(checkpoint["X_mean"], checkpoint["X_std"]),
                    StandardScaler(checkpoint["U_mean"], checkpoint["U_std"]), stored["meta"])

    X, U = dataset
    split = split_indices(cfg, len(X))
    indices = {"train": stored["meta"]["train_indices"], "val": split["val"], "test": split["test"]}
    for name in SPLITS:
        member.X[name], member.y[name] = X[indices[name]], U[indices[name]]
        batches = [final_states(model, member.scaler_X.transform(x.to(device))) for x in member.X[name].split(batch_size)]
        member.states[name] = torch.cat([states for states, _ in batches])
        member.mean[name] = torch.cat([member.scaler_U.inverse(output).squeeze(-1) for _, output in batches]).cpu()
    for name in ("val", "test"):  # the rebuilt member must be the one that was trained
        torch.testing.assert_close(member.mean[name], stored[name], rtol=1e-4, atol=1e-5)
    return member


def main():
    parser = argparse.ArgumentParser(description="Single-network judges: one trained member and an estimate of its spread.")
    parser.add_argument("--spread", default="head", choices=sorted(SPREADS), help="Estimator of sigma_g (olgp/judge/spreads.py)")
    parser.add_argument("--method", default=None, help="Method of the trained members (default: every ens_* method)")
    parser.add_argument("--configs", nargs="+", default=None, help="Judge configurations (default: every trained one)")
    parser.add_argument("--force", action="store_true", help="Fit judges that already exist again")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. problem=transolver/naca")
    args = parser.parse_args()

    base_cfg = load_cfg("config_judge", args.overrides)
    runs = os.path.join(judge_root(base_cfg), "runs")
    device = torch.device(base_cfg.settings.device)
    dataset = load_dataset(base_cfg)
    methods = [args.method] if args.method else sorted(name for name in os.listdir(runs) if name.startswith("ens_"))

    for method in methods:
        out_method = method.replace("ens_", f"{args.spread}_", 1)
        for config in args.configs or sorted(os.listdir(os.path.join(runs, method))):
            cfg = load_cfg("config_judge", [f"judge.method={method}", f"judge.size={config.split('__')[0]}"] + args.overrides)
            for k in range(N_MEMBERS):
                member_dir = os.path.join(runs, method, config, f"ensemble_{SHARED_ENSEMBLE}", f"member_{k}")
                out_path = os.path.join(runs, out_method, config, f"ensemble_{k}", "judge.pt")
                if not os.path.exists(os.path.join(member_dir, "predictions.pt")) or (os.path.exists(out_path) and not args.force):
                    continue
                torch.manual_seed(judge_seed(SHARED_ENSEMBLE, k))
                member = load_member(cfg, member_dir, dataset, device)
                start = time.time()
                sigma, n_parameters = SPREADS[args.spread](member, cfg.judge.spreads[args.spread])
                fit_time = time.time() - start

                judge = {name: {"mean": member.mean[name], "std": sigma[name]} for name in ("val", "test")}
                judge["meta"] = {"params": member.meta["params"] + n_parameters,
                                 "train_time_s": member.meta["train_time_s"] + fit_time,
                                 "eval_ms_per_sample": member.meta["eval_ms_per_sample"],  # the member's forward pass; the estimator is not timed
                                 "spread": args.spread, "member_dir": member_dir}
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                atomic_save(judge, out_path)
                print(f"{out_method} {config} judge {k}: fitted in {fit_time:.0f} s, {n_parameters:,} added parameters", flush=True)


if __name__ == "__main__":
    main()
