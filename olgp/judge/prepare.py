"""
Run once before training or evaluating judges. Stores, under Out/Judge/<Problem>/:

    targets/      predictions of the pretrained backbones (seeds 0-4) on validation and test, and the truth
    splits/       MMD between all training geometries, needed by the central125 data setting
    references/   mean and std of the fitted REEF-GP and LUNO-LA on validation and test, so that
                  evaluate.py can calibrate them on validation like the judges

Nothing is refitted and no result file of the original scripts is overwritten.

Usage (hydra.output_subdir=null keeps Hydra from rewriting the backbone's .hydra folder):
    python olgp/judge/prepare.py hydra.output_subdir=null [problem=transolver/naca]
"""
import copy
import os
import warnings

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from olgp.baselines.transolver.evaluator import TransolverEvaluator
from olgp.judge.common import TARGETS, judge_root, load_dataset, predict, rel_l2_per_sample, split_indices, train_mmd_path
from olgp.preprocessing.ood.mmd import MMDComputer
from olgp.uq.uq_la import UQLA
from olgp.uq.uq_ours import UQREEFGP

REFERENCE_METHODS = {"REEFGP": UQREEFGP, "LA": UQLA}


def save_targets(cfg, out_dir):
    X, U = load_dataset(cfg)
    split = split_indices(cfg, len(X))
    torch.save({
        "y_val": U[split["val"]],
        "y_test": U[split["test"]],
        "coords_test": X[split["test"]][..., :cfg.problem.model.d],
    }, os.path.join(out_dir, "data.pt"))

    for seed in TARGETS:
        # A backbone is loaded as in UQEvaluator._load_base_evaluator
        seed_cfg = copy.deepcopy(cfg)
        seed_cfg.settings.random_seed = seed
        backbone = TransolverEvaluator(seed_cfg)
        backbone.output_dir = backbone.output_dir.replace(f"seed_{cfg.settings.random_seed}", f"seed_{seed}")
        backbone.load_model()
        preds = {name: predict(backbone.model, backbone.scaler_X, backbone.scaler_U, X[split[name]], backbone.device) for name in ("val", "test")}
        torch.save(preds, os.path.join(out_dir, f"backbone_seed_{seed}.pt"))
        print(f"Backbone seed {seed}: test rL2 {rel_l2_per_sample(preds['test'], U[split['test']]).mean():.6f}")


def save_train_mmd(cfg, path):
    X, _ = load_dataset(cfg)
    geometries = X[split_indices(cfg, len(X))["train"]][..., :cfg.problem.model.d].to(cfg.settings.device)
    mmd = MMDComputer(geometries).compute_full_mmd_matrix(geometries, geometries, batch_size_x=5, batch_size_y=5).cpu()
    mmd = 0.5 * (mmd + mmd.T)
    mmd.fill_diagonal_(0.0)
    torch.save(mmd, path)


def save_references(cfg, out_dir):
    seed0_dir = os.path.join(cfg.workdir.base_path, cfg.ablation.subdir.replace(f"seed_{cfg.settings.random_seed}", f"seed_{TARGETS[0]}"))
    for name, method_class in REFERENCE_METHODS.items():
        stored_path = os.path.join(seed0_dir, "Benchmarks", f"{name}_benchmark_data.pt")
        if not os.path.exists(stored_path):
            print(f"{name}: not fitted, skipping")
            continue

        mean, std = {}, {}  # per split: [seeds, N, P]
        for split in ("val", "test"):
            split_cfg = copy.deepcopy(cfg)
            split_cfg.problem.inference.split = split
            split_cfg.problem.uq.fit = False  # load the stored fits
            method = method_class(split_cfg, pretrained_no_class=TransolverEvaluator, seeds=list(TARGETS))
            method._load_base_evaluator()
            method._fit()
            method._evaluate()
            mean[split], std[split] = method.pred_mean.cpu(), method.pred_std.cpu()

        # The test predictions must be the ones the original script stored
        stored = torch.load(stored_path, map_location="cpu", weights_only=False)["all"]
        print(f"{name}: largest difference to the stored test predictions: mean {np.abs(mean['test'].numpy() - stored['pred']).max():.2e}, "
              f"std {np.abs(std['test'].numpy() - stored['std']).max():.2e}")

        os.makedirs(os.path.join(out_dir, name), exist_ok=True)
        for i, seed in enumerate(TARGETS):
            torch.save({split: {"mean": mean[split][i], "std": std[split][i]} for split in ("val", "test")},
                       os.path.join(out_dir, name, f"seed_{seed}.pt"))


@hydra.main(version_base=None, config_path="../../configs", config_name="config_transolver")
def main(cfg: DictConfig):
    warnings.filterwarnings("ignore", category=UserWarning)
    root = judge_root(cfg)
    for folder in ("targets", "splits", "references"):
        os.makedirs(os.path.join(root, folder), exist_ok=True)
    save_targets(cfg, os.path.join(root, "targets"))
    save_train_mmd(cfg, train_mmd_path(cfg))
    save_references(cfg, os.path.join(root, "references"))
    print(f"Saved to {root}")


if __name__ == "__main__":
    main()
