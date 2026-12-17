"""
Run once before training or evaluating judges. Stores, under Out/Judge/<Problem>/:

    targets/      predictions of the pretrained backbones (seeds 0-4) on validation and test, and the truth
    splits/       MMD between all training geometries, needed by the central125 data setting
    references/   mean and std of REEF-GP, LUNO-LA, MC Dropout, PNO and input perturbation on validation and test, so
                  that evaluate.py can calibrate them on validation like the judges. A method that was not run is skipped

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
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from olgp.baselines.transolver.evaluator import TransolverEvaluator
from olgp.judge.common import (SAMPLING_METHODS, TARGETS, backbone_dir, judge_root, load_cfg, load_dataset, predict, rel_l2_per_sample,
                               split_indices, train_mmd_path)
from olgp.preprocessing.ood.mmd import MMDComputer
from olgp.uq.uq_la import UQLA
from olgp.uq.uq_mcdropout import UQMCDropout
from olgp.uq.uq_ours import UQREEFGP
from olgp.uq.uq_perturbation import UQPerturbation
from olgp.uq.uq_pno import UQPNO

REFERENCE_METHODS = {"REEFGP": UQREEFGP, "LA": UQLA, "MCDropout": UQMCDropout, "PNO": UQPNO, "Perturbation": UQPerturbation}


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


def save_references(overrides, out_dir, methods=tuple(REFERENCE_METHODS)):
    """Stores the predictions of the reference methods. overrides: Hydra overrides of the problem, as for backbone_dir."""
    for name in methods:
        method_overrides = [*overrides, *SAMPLING_METHODS.get(name, ())]
        stored_path = os.path.join(backbone_dir(TARGETS[0], method_overrides), "Benchmarks", f"{name}_benchmark_data.pt")
        if not os.path.exists(stored_path):
            print(f"{name}: not run, skipping")
            continue
        stored = torch.load(stored_path, map_location="cpu", weights_only=False)["all"]

        mean, std = {}, {}  # per split: [seeds, N, P]
        for split in ("val",) if name in SAMPLING_METHODS else ("val", "test"):
            split_cfg = load_cfg("config_transolver", method_overrides)
            split_cfg.problem.inference.split = split
            split_cfg.problem.uq.fit = False  # load the stored fits
            method = REFERENCE_METHODS[name](split_cfg, pretrained_no_class=TransolverEvaluator, seeds=list(TARGETS))
            method._load_base_evaluator()
            for seed, evaluator in zip(TARGETS, method.evaluators):
                evaluator.output_dir = backbone_dir(seed, method_overrides)  # the method's own backbone
            method._fit()
            torch.manual_seed(0)
            method._evaluate()
            mean[split], std[split] = method.pred_mean.cpu(), method.pred_std.cpu()

        if name in SAMPLING_METHODS:  # another run would draw other samples, so keep the test predictions of the original script
            mean["test"], std["test"] = torch.as_tensor(stored["pred"]), torch.as_tensor(stored["std"])
            print(f"{name}: validation predictions computed, test predictions taken from {stored_path}")
        else:  # the test predictions must be the ones the original script stored
            print(f"{name}: largest difference to the stored test predictions: mean {np.abs(mean['test'].numpy() - stored['pred']).max():.2e}, "
                  f"std {np.abs(std['test'].numpy() - stored['std']).max():.2e}")

        os.makedirs(os.path.join(out_dir, name), exist_ok=True)
        for i, seed in enumerate(TARGETS):
            torch.save({split: {"mean": mean[split][i].clone(), "std": std[split][i].clone()} for split in ("val", "test")},
                       os.path.join(out_dir, name, f"seed_{seed}.pt"))


@hydra.main(version_base=None, config_path="../../configs", config_name="config_transolver")
def main(cfg: DictConfig):
    warnings.filterwarnings("ignore", category=UserWarning)
    root = judge_root(cfg)
    for folder in ("targets", "splits", "references"):
        os.makedirs(os.path.join(root, folder), exist_ok=True)
    save_targets(cfg, os.path.join(root, "targets"))
    save_train_mmd(cfg, train_mmd_path(cfg))
    GlobalHydra.instance().clear()  # save_references composes the config of each method
    save_references(HydraConfig.get().overrides.task, os.path.join(root, "references"))
    print(f"Saved to {root}")


if __name__ == "__main__":
    main()
