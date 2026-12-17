"""
Trains one member of an ensemble judge. The judge method (`judge.method`) sets the architecture:

    ens_transolver        a Transolver of reduced size, data or training length
    ens_recurrent         a weight-tied Transolver: a cell of blocks that is iterated (olgp/judge/recurrent_transolver.py)
    ens_recurrent_hinge   the same weight-tied Transolver, trained with a contraction penalty (olgp/judge/contraction.py)

A method with the suffix "_tol" is not trained: olgp/judge/tolerance.py derives it from the trained members.

    python olgp/judge/train_member.py judge.size=tiny judge.data=all500 judge.epochs=500 judge.member=0
    python olgp/judge/train_member.py -m judge.size=tiny,small judge.epochs=500,100,20 judge.member=0,1,2,3,4
    python olgp/judge/train_member.py judge.method=ens_recurrent judge.size=h16b2 judge.epochs=20 judge.member=0

The second form (Hydra multirun) trains the runs one after the other. A command can be repeated after an
interruption: a finished run (one with a predictions.pt) is skipped, an unfinished one continues from its last
training state (Models/last.pth, see BaselineTrainer).

Output: Out/Judge/<Problem>/runs/<method>/<size>__<data>__ep<epochs>/ensemble_<e>/member_<k>/
"""
import os

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Sampler, TensorDataset

from olgp.baselines.transolver.src.model_dict import get_model
from olgp.baselines.transolver.src.testloss import RelativeLpLoss
from olgp.baselines.transolver.trainer import TransolverTrainer
from olgp.judge.common import TOLERANCE_SUFFIX, judge_seed, latency_ms, load_dataset, predict, rel_l2_per_sample, split_indices, train_indices
from olgp.judge.contraction import jacobian_norm
from olgp.judge.recurrent_transolver import RecurrentTransolver
from olgp.normalize import StandardScaler
from olgp.utils import atomic_save

RECURRENT_METHODS = ("ens_recurrent", "ens_recurrent_hinge")  # the methods whose model is the weight-tied Transolver


class CyclingSampler(Sampler):
    """Yields `per_epoch` indices of range(n) per epoch, taken from consecutive random permutations.

    An epoch then has the same number of steps for every size n of the judge's training set, and the
    permutations continue across epochs, so every sample is used equally often.
    """

    def __init__(self, n, per_epoch):
        self.n = n
        self.per_epoch = per_epoch
        self.queue = []

    def __iter__(self):
        while len(self.queue) < self.per_epoch:
            self.queue += torch.randperm(self.n).tolist()
        epoch, self.queue = self.queue[:self.per_epoch], self.queue[self.per_epoch:]
        return iter(epoch)

    def __len__(self):
        return self.per_epoch


def build_model(cfg):
    """The untrained network of a judge member, on the CPU: a weight-tied or a plain Transolver of size `cfg.problem.model`.

    For a method with TOLERANCE_SUFFIX, the weight-tied Transolver solves to `cfg.judge.tolerance` in its forward pass.
    """
    model = cfg.problem.model
    solves_to_tolerance = cfg.judge.method.endswith(TOLERANCE_SUFFIX)
    if cfg.judge.method.removesuffix(TOLERANCE_SUFFIX) in RECURRENT_METHODS:
        return RecurrentTransolver(
            in_dim=model.d + model.fun_dim,
            n_hidden=model.n_hidden,
            n_blocks=model.n_layers,  # for this method, the size's `n_layers` is the number of blocks in the cell
            n_head=model.n_heads,
            slice_num=model.slice_num,
            n_iterations=cfg.judge.recurrent.iterations,
            out_dim=model.out_dim,
            mlp_ratio=model.mlp_ratio,
            act=model.act,
            dropout=model.dropout,
            tolerance=cfg.judge.tolerance.threshold if solves_to_tolerance else None,
            max_iterations=cfg.judge.tolerance.max_iterations if solves_to_tolerance else None,
        )
    return get_model("Transolver_Irregular_Mesh")(  # as in TransolverTrainer
        space_dim=model.d,
        n_layers=model.n_layers,
        n_hidden=model.n_hidden,
        dropout=model.dropout,
        n_head=model.n_heads,
        Time_Input=False,
        mlp_ratio=model.mlp_ratio,
        fun_dim=model.fun_dim,
        out_dim=model.out_dim,
        slice_num=model.slice_num,
        ref=model.ref,
        unified_pos=model.unified_pos,
        act=model.act,
    )


class JudgeTrainer(TransolverTrainer):
    """The backbone's trainer with the judge's training samples. Size and length come from the config."""

    def _build_model_impl(self):
        self.model = build_model(self.cfg).to(**self.tkwargs)
        self.logger.info(f"Initialized judge model: {self.model}")

    def _load_data_impl(self):
        X, U = load_dataset(self.cfg)
        split = split_indices(self.cfg, len(X))
        self.train_indices = train_indices(self.cfg, len(X))
        self.eval_inputs = {name: X[split[name]] for name in ("val", "test")}
        self.eval_truth = {name: U[split[name]] for name in ("val", "test")}

        X_train = X[self.train_indices].to(**self.tkwargs)
        U_train = U[self.train_indices].unsqueeze(-1).to(**self.tkwargs)
        X_val = self.eval_inputs["val"].to(**self.tkwargs)
        U_val = self.eval_truth["val"].unsqueeze(-1).to(**self.tkwargs)
        self.logger.info(f"Judge training samples: {len(X_train)} ({self.cfg.judge.data}), validation: {len(X_val)}")

        # The judge is normalized with the statistics of its own training samples
        self.scaler_X, self.scaler_U = StandardScaler(), StandardScaler()
        X_train_norm, _, _ = self.scaler_X.fit_transform(X_train)
        U_train_norm, _, _ = self.scaler_U.fit_transform(U_train)
        X_val_norm, U_val_norm = self.scaler_X.transform(X_val), self.scaler_U.transform(U_val)

        batch_size = self.cfg.problem.training.batch_size
        self.train_loader = DataLoader(
            TensorDataset(X_train_norm, X_train_norm, U_train_norm),
            batch_size=batch_size,
            sampler=CyclingSampler(len(X_train), self.cfg.problem.data.N_train),  # one epoch = N_train samples
        )
        self.val_loader = DataLoader(TensorDataset(X_val_norm, X_val_norm, U_val_norm), batch_size=batch_size, shuffle=False)

    def run(self):
        if os.path.exists(self.predictions_path):
            self.logger.info(f"Already finished, skipping: {self.predictions_path}")
            return
        super().run()

    @property
    def predictions_path(self):
        return os.path.join(self.output_dir, "predictions.pt")

    def resume_key(self):
        judge = OmegaConf.to_container(self.cfg.judge, resolve=True)
        return {
            **super().resume_key(),
            "judge_data": judge["datas"][judge["data"]],
            **{name: judge[name] for name in ("method", "ensemble", "recurrent")},
        }

    def training_state(self):
        return {**super().training_state(), "sampler_queue": self.train_loader.sampler.queue}

    def load_training_state(self, state):
        super().load_training_state(state)
        self.train_loader.sampler.queue = state["sampler_queue"]

    def save_outputs(self):
        """Predictions of the best checkpoint on the validation and test splits, in physical units, and the costs."""
        checkpoint = torch.load(os.path.join(self.output_dir, "Models", "best_model.pth"), map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        out = {name: predict(self.model, self.scaler_X, self.scaler_U, self.eval_inputs[name], self.device) for name in ("val", "test")}
        rl2 = {name: rel_l2_per_sample(out[name], self.eval_truth[name]).mean().item() for name in out}
        val_curve = [epoch["val_rel_l2"] for epoch in self.history]
        out["meta"] = {
            "seed": int(self.cfg.settings.random_seed),
            "params": sum(p.numel() for p in self.model.parameters()),
            "train_time_s": sum(epoch["time_s"] for epoch in self.history),
            "eval_ms_per_sample": latency_ms(self.model, self.scaler_X, self.eval_inputs["test"], self.device),
            "epochs_run": len(self.history),
            "best_epoch": val_curve.index(min(val_curve)),
            "rl2_val": rl2["val"],
            "rl2_test": rl2["test"],
            "train_indices": self.train_indices,
            **self.extra_meta(),
        }
        atomic_save(out, self.predictions_path)  # the file appears only when the run is complete
        self.logger.info(f"Judge member saved: rL2 val {rl2['val']:.5f}, test {rl2['test']:.5f} | {self.predictions_path}")

    def extra_meta(self):
        """Further entries of the saved `meta`, for the trainers of other judge methods."""
        return {}


class RecurrentJudgeTrainer(JudgeTrainer):
    """Trains a weight-tied Transolver with a random number of iterations and deep supervision.

    Training step: K is drawn uniformly from `min_iterations`..`iterations` (both in `judge.recurrent`), and the
    loss is sum_k w_k L(output after iteration k) over k = 1..K, with w_k = k / (1 + ... + K). The start z_0 is
    zero, or Gaussian noise if `judge.recurrent.z0_std` > 0. Validation and the saved predictions use all
    `iterations` iterations from z_0 = 0. A subclass can add a term to the training loss with `penalty`.
    """

    def _build_model_impl(self):
        super()._build_model_impl()
        self.loss_fn = RelativeLpLoss(size_average=False)

    def compute_step(self, batch, is_train: bool):
        x, _, y = (tensor.to(self.device) for tensor in batch)
        if is_train:
            recurrent = self.cfg.judge.recurrent
            n_iterations = int(torch.randint(recurrent.min_iterations, recurrent.iterations + 1, ()))
            states = list(self.model.states(x, n_iterations, z0_std=recurrent.z0_std))
            outputs = [self.model.head(z) for z in states]
            weight_sum = n_iterations * (n_iterations + 1) / 2
            loss = sum(k / weight_sum * self.loss_fn(output, y) for k, output in enumerate(outputs, start=1))
            loss = loss + self.penalty(x, states[-1])
            loss.backward()
            if self.cfg.problem.training.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.problem.training.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()
            pred = outputs[-1]
        else:
            pred = self.model(x, None)
            loss = self.loss_fn(pred, y)
        return loss.item(), self.scaler_U.inverse(pred.cpu().detach()), self.scaler_U.inverse(y.cpu().detach())

    def penalty(self, x, final_state):
        """Added to the loss of a training step; `final_state` is the state after its last iteration. None here."""
        return 0.0

    @torch.no_grad()
    def extra_meta(self, batch_size=10):
        """Test rL2 after each iteration 1..K: shows whether the later iterations improve the prediction."""
        self.model.eval()
        X, truth = self.eval_inputs["test"], self.eval_truth["test"]
        batches = []  # per batch: the outputs of all iterations, [K, batch, P]
        for i in range(0, len(X), batch_size):
            x = self.scaler_X.transform(X[i:i + batch_size].to(self.device))
            batches.append(torch.stack([self.scaler_U.inverse(output).squeeze(-1).cpu() for output in self.model.forward_all(x)]))
        outputs = torch.cat(batches, dim=1)
        return {"rl2_test_per_iteration": [rel_l2_per_sample(output, truth).mean().item() for output in outputs]}


class HingeRecurrentJudgeTrainer(RecurrentJudgeTrainer):
    """RecurrentJudgeTrainer with a contraction penalty, so that the iteration converges when it is continued.

    Every training step adds  weight * sum over its geometries of relu(sigma_max - threshold)^2  to the loss, where
    sigma_max is the estimated largest singular value of the Jacobian of one iteration at the last iterate of the step
    (olgp/judge/contraction.py; the values are in `judge.hinge`). Everything else is the training of ens_recurrent.
    """

    def _build_model_impl(self):
        super()._build_model_impl()
        self.sigma_max = []  # the estimates of the current epoch, one tensor per training step

    def penalty(self, x, final_state):
        hinge = self.cfg.judge.hinge
        sigma_max = jacobian_norm(self.model, x, final_state, hinge.power_rounds, hinge.fd_step)
        self.sigma_max.append(sigma_max.detach())
        return hinge.weight * torch.relu(sigma_max - hinge.threshold).square().sum()

    def run_epoch(self, loader, is_train: bool):
        metrics = super().run_epoch(loader, is_train)
        if is_train:  # the mean estimate of the epoch goes to the log and, as `train_sigma_max`, to the training history
            metrics["sigma_max"] = torch.cat(self.sigma_max).mean().item()
            self.sigma_max = []
            self.logger.info(f"sigma_max of one iteration, mean over the training steps: {metrics['sigma_max']:.3f}")
        return metrics

    def resume_key(self):
        return {**super().resume_key(), "hinge": OmegaConf.to_container(self.cfg.judge.hinge, resolve=True)}


TRAINERS = {"ens_transolver": JudgeTrainer, "ens_recurrent": RecurrentJudgeTrainer, "ens_recurrent_hinge": HingeRecurrentJudgeTrainer}


@hydra.main(version_base=None, config_path="../../configs", config_name="config_judge")
def main(cfg: DictConfig):
    cfg.settings.random_seed = judge_seed(cfg.judge.ensemble, cfg.judge.member)
    TRAINERS[cfg.judge.method](cfg).run()


if __name__ == "__main__":
    main()
