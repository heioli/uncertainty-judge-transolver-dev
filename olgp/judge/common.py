"""Shared helpers of the judge benchmark: configs, folders, data splits and prediction."""
import os
import time

import torch
from hydra import compose, initialize_config_dir

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "configs")

TARGETS = (0, 1, 2, 3, 4)  # seeds of the pretrained backbones that are judged
N_MEMBERS = 5  # members of a judge ensemble
SHARED_ENSEMBLE = 0  # index of the judge ensemble that scores every backbone
TOLERANCE_SUFFIX = "_tol"  # <method>_tol: the trained members of a weight-tied method, solved to tolerance (olgp/judge/tolerance.py)

# Reference methods whose mean and std come from stochastic forward passes -> overrides that select their backbone.
# MC Dropout and PNO have their own backbones, trained with dropout; input perturbation uses the standard one.
SAMPLING_METHODS = {
    "MCDropout": ("ablation=dropout", "problem.model.dropout=0.1"),
    "PNO": ("ablation=pno", "problem.model.dropout=0.1"),
    "Perturbation": (),
}


def judge_seed(ensemble, member):
    """Training seed of a judge member; never a backbone seed."""
    return 1000 + N_MEMBERS * int(ensemble) + int(member)


# ==========================================
# Configs and folders
# ==========================================
def load_cfg(config_name="config_judge", overrides=()):
    """Composes a config without creating a Hydra run directory (for the offline scripts)."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name=config_name, overrides=list(overrides))


def judge_root(cfg):
    """Out/Judge/<Problem>: everything the judge benchmark writes."""
    return os.path.join(cfg.machine.base_path, "Out", "Judge", cfg.problem.name)


def backbone_dir(seed=None, overrides=()):
    """Output folder of a pretrained backbone. Without a seed: the default seed's folder, where the UQ scripts write their YAML."""
    cfg = load_cfg("config_transolver", list(overrides) + ([] if seed is None else [f"settings.random_seed={seed}"]))
    return os.path.join(cfg.workdir.base_path, cfg.ablation.subdir)


# ==========================================
# Data
# ==========================================
def load_dataset(cfg):
    """Preprocessed dataset on the CPU: inputs X [N, P, F] and outputs U [N, P]."""
    path = os.path.join(cfg.workdir.base_path, cfg.ablation.preprocess_subdir_train, f"{cfg.problem.name}_data.pt")
    data = torch.load(path, weights_only=True)
    X = data["pointcloud"]
    if data["local_features"] is not None:
        X = torch.cat([X, data["local_features"]], dim=-1)
    if data["global_features"] is not None:
        X = torch.cat([X, data["global_features"].unsqueeze(1).expand(-1, X.shape[1], -1)], dim=-1)
    dtype = getattr(torch, cfg.settings.dtype)
    return X.to(dtype), data["output_features"].to(dtype)


def split_indices(cfg, n_total):
    """Positional splits of the backbone: train first, validation and test last; `pool` is what no split uses."""
    d = cfg.problem.data
    return {
        "train": torch.arange(d.N_train),
        "pool": torch.arange(d.N_train, n_total - d.N_val - d.N_test),
        "val": torch.arange(n_total - d.N_val - d.N_test, n_total - d.N_test),
        "test": torch.arange(n_total - d.N_test, n_total),
    }


def train_mmd_path(cfg):
    """MMD between all training geometries, written by prepare.py."""
    return os.path.join(judge_root(cfg), "splits", "mmd_train_train.pt")


def train_indices(cfg, n_total):
    """Dataset indices of the judge's training samples (the `judge.datas` entry chosen by `judge.data`)."""
    data = cfg.judge.datas[cfg.judge.data]
    split = split_indices(cfg, n_total)
    if data.kind == "all":
        return split["train"]
    if data.kind == "central":
        mmd = torch.load(train_mmd_path(cfg), weights_only=True)
        mean_mmd_to_others = mmd.sum(dim=1) / (len(mmd) - 1)  # the diagonal is zero
        return split["train"][torch.argsort(mean_mmd_to_others)[:data.n]].sort().values
    # Random subset of the training samples ("random") or of the unused samples ("pool"), one draw per ensemble.
    # A smaller n gives a subset of a larger n.
    source = split["train"] if data.kind == "random" else split["pool"]
    generator = torch.Generator().manual_seed(2000 + int(cfg.judge.ensemble))
    return source[torch.randperm(len(source), generator=generator)[:data.n]].sort().values


def load_ood_scores(cfg):
    """Geometry-novelty score of each test sample (minimum MMD to the training set), or None if not computed."""
    path = os.path.join(cfg.workdir.base_path, cfg.ablation.preprocess_subdir_test, f"{cfg.problem.name}_data_mmd.pt")
    return torch.load(path, weights_only=True).get("ood_scores") if os.path.exists(path) else None


def load_targets(root):
    """Backbone predictions f[seed][split] and the truth y[split], split = "val" or "test" (written by prepare.py)."""
    data = torch.load(os.path.join(root, "targets", "data.pt"), weights_only=True)
    f = {seed: torch.load(os.path.join(root, "targets", f"backbone_seed_{seed}.pt"), weights_only=True) for seed in TARGETS}
    return f, {"val": data["y_val"], "test": data["y_test"]}


def load_judge(run_dir, split="test"):
    """Mean and std [N, P] of the judge in run_dir (.../ensemble_<e>): from judge.pt, or from the members' predictions."""
    judge_path = os.path.join(run_dir, "judge.pt")
    if os.path.exists(judge_path):
        judge = torch.load(judge_path, weights_only=True)[split]
        return judge["mean"], judge["std"]
    members = torch.stack([torch.load(os.path.join(run_dir, f"member_{k}", "predictions.pt"), weights_only=True)[split]
                           for k in range(N_MEMBERS)])
    return members.mean(dim=0), members.std(dim=0)


def percentile_samples(f, y):
    """Test samples at the 25th, 50th and 75th percentile of the error of the prediction f, as in olgp/uq/uq_evaluator.py."""
    order = torch.argsort(rel_l2_per_sample(f, y))
    return {name: order[int(len(order) * q)].item() for name, q in (("25th", 0.25), ("50th", 0.50), ("75th", 0.75))}


# ==========================================
# Prediction
# ==========================================
@torch.no_grad()
def predict(model, scaler_X, scaler_U, X, device, batch_size=10):
    """Predictions in physical units, [N, P], on the CPU."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        x = scaler_X.transform(X[i:i + batch_size].to(device))
        out.append(scaler_U.inverse(model(x, None)).squeeze(-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def latency_ms(model, scaler_X, X, device, n_samples=50):
    """Forward time per sample of X (batch size 1), after a warm-up."""
    X = scaler_X.transform(X[:n_samples].to(device))
    for x in X[:5]:
        model(x[None], None)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for x in X:
        model(x[None], None)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000 * (time.time() - start) / len(X)


def rel_l2_per_sample(pred, truth):
    return torch.linalg.norm(pred - truth, dim=1) / torch.linalg.norm(truth, dim=1).clamp(min=1e-6)
