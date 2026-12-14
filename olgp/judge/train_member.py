"""
Trains one member of an ensemble judge: a Transolver of reduced size, data or training length.

    python olgp/judge/train_member.py judge.size=tiny judge.data=all500 judge.epochs=500 judge.member=0
    python olgp/judge/train_member.py -m judge.size=tiny,small judge.epochs=500,100,20 judge.member=0,1,2,3,4

The second form (Hydra multirun) trains the runs one after the other. A finished run (one with a predictions.pt)
is skipped, so a command can be repeated after an interruption.

Output: Out/Judge/<Problem>/runs/ens_transolver/<size>__<data>__ep<epochs>/ensemble_<e>/member_<k>/
"""
import os
import time

import hydra
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Sampler, TensorDataset

from olgp.baselines.transolver.trainer import TransolverTrainer
from olgp.judge.common import judge_seed, load_dataset, predict, rel_l2_per_sample, split_indices, train_indices
from olgp.normalize import StandardScaler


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


class JudgeTrainer(TransolverTrainer):
    """The backbone's trainer with the judge's training samples. Size and length come from the config."""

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
        predictions_path = os.path.join(self.output_dir, "predictions.pt")
        if os.path.exists(predictions_path):
            self.logger.info(f"Already finished, skipping: {predictions_path}")
            return
        super().run()
        self.save_predictions(predictions_path)

    def save_predictions(self, path):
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
            "eval_ms_per_sample": self.latency_ms(),
            "epochs_run": len(self.history),
            "best_epoch": val_curve.index(min(val_curve)),
            "rl2_val": rl2["val"],
            "rl2_test": rl2["test"],
            "train_indices": self.train_indices,
        }
        torch.save(out, path + ".tmp")
        os.replace(path + ".tmp", path)  # the file appears only when the run is complete
        self.logger.info(f"Judge member saved: rL2 val {rl2['val']:.5f}, test {rl2['test']:.5f} | {path}")

    @torch.no_grad()
    def latency_ms(self, n_samples=50):
        """Forward time per test sample (batch size 1), after a warm-up."""
        X = self.scaler_X.transform(self.eval_inputs["test"][:n_samples].to(self.device))
        for x in X[:5]:
            self.model(x[None], None)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.time()
        for x in X:
            self.model(x[None], None)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return 1000 * (time.time() - start) / len(X)


@hydra.main(version_base=None, config_path="../../configs", config_name="config_judge")
def main(cfg: DictConfig):
    cfg.settings.random_seed = judge_seed(cfg.judge.ensemble, cfg.judge.member)
    JudgeTrainer(cfg).run()


if __name__ == "__main__":
    main()
