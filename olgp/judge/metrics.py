"""The mathematics of the judge benchmark: judge scores, calibration and metrics. No file access."""
import numpy as np
import torch
from scipy.stats import spearmanr

from olgp.judge.common import rel_l2_per_sample
from olgp.uq.uq_utils import compute_energy_score_torch, compute_probabilistic_metrics

PROBABILISTIC = ("rL2", "nll", "crps", "ace", "is")  # order returned by compute_probabilistic_metrics
RANKING = ("point_spearman", "point_spearman_within", "point_aurc", "point_naurc", "sample_spearman", "sample_aurc", "sample_naurc")
ENERGY_SAMPLES = 50  # Gaussian samples for the energy score, as for REEF-GP and LUNO-LA


# ==========================================
# Judge scores
# ==========================================
def ensemble_moments(members):
    """Mean and unbiased standard deviation over the members [M, N, P] (zero for a single member)."""
    std = members.std(dim=0) if len(members) > 1 else torch.zeros_like(members[0])
    return members.mean(dim=0), std


def judge_scores(f, judge_mean, judge_std):
    """Scores of a judge (mean g, std sigma_g) for a prediction f: d = |f - g|, sigma = sigma_g, u = sqrt(d^2 + sigma_g^2)."""
    d = (f - judge_mean).abs()
    return {"d": d, "sigma": judge_std, "u": torch.sqrt(d ** 2 + judge_std ** 2)}


# ==========================================
# Calibration
# ==========================================
def fit_variance_calibration(score, error):
    """Fits the predictive variance a^2 * score^2 + b^2 by Gaussian maximum likelihood; returns (a, b), both >= 0.

    score, error: tensors of the same shape (validation points); error = truth - prediction.
    A score that is zero everywhere gives a constant variance, b^2 = mean(error^2).
    """
    s2 = score.double().flatten() ** 2
    e2 = error.double().flatten() ** 2
    mean_e2 = e2.mean().clamp(min=1e-30)
    if s2.max() == 0:
        return 0.0, mean_e2.sqrt().item()

    # Start with half of the error variance explained by each term
    log_a2 = torch.log(0.5 * mean_e2 / s2.mean()).requires_grad_(True)
    log_b2 = torch.log(0.5 * mean_e2).clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([log_a2, log_b2], lr=1.0, max_iter=500, tolerance_grad=1e-12,
                                  tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def nll():
        optimizer.zero_grad()
        variance = torch.exp(log_a2) * s2 + torch.exp(log_b2)
        loss = (torch.log(variance) + e2 / variance).mean()
        loss.backward()
        return loss

    optimizer.step(nll)
    return torch.exp(0.5 * log_a2).item(), torch.exp(0.5 * log_b2).item()


def calibrated_std(score, a, b):
    return torch.sqrt(a ** 2 * score ** 2 + b ** 2)


# ==========================================
# Metrics of a Gaussian prediction N(mu, sigma^2)
# ==========================================
def probabilistic_metrics(mu, sigma, y):
    """REEF-GP's pointwise metrics, computed by its own function."""
    return dict(zip(PROBABILISTIC, compute_probabilistic_metrics(mu, sigma, y)))


def energy_score(mu, sigma, y, device):
    generator = torch.Generator(device=device).manual_seed(0)
    mu, sigma = mu.to(device), sigma.to(device)
    noise = torch.randn(ENERGY_SAMPLES, *mu.shape, generator=generator, device=device)
    return compute_energy_score_torch(mu.unsqueeze(0) + sigma.unsqueeze(0) * noise, y.to(device))


# ==========================================
# Ranking metrics: how well a score orders the errors of a fixed prediction
# ==========================================
def aurc(score, risk):
    """Area under the risk-coverage curve.

    Items are accepted in order of increasing score; the mean risk of the accepted items is averaged over
    all coverages 1/n, 2/n, ..., 1.
    """
    order = np.argsort(score, kind="stable")
    return (np.cumsum(risk[order]) / np.arange(1, len(risk) + 1)).mean()


def aurc_and_normalized(score, risk):
    """AURC and its normalized form: 0 for the oracle order (by the risk itself), 1 for a random order."""
    score, risk = np.asarray(score, dtype=np.float64), np.asarray(risk, dtype=np.float64)
    value, oracle, random = aurc(score, risk), aurc(risk, risk), risk.mean()
    return value, (value - oracle) / (random - oracle)


def ranking_metrics(mu, score, y):
    """Ranking metrics of `score` [N, P] against the errors of `mu` [N, P] with truth `y` [N, P].

    Per mesh point: risk = squared error (Spearman pooled over all points, and averaged over the per-sample
    values). Per test sample: risk = relative L2 error, score = root mean square of the score over the mesh.
    A constant score has no order, so every metric is NaN.
    """
    mu, score, y = mu.double(), score.double(), y.double()
    if score.max() == score.min():
        return dict.fromkeys(RANKING, float("nan"))
    abs_err = (y - mu).abs()
    within = [spearmanr(s.numpy(), e.numpy()).statistic for s, e in zip(score, abs_err) if s.max() > s.min()]
    sample_risk = rel_l2_per_sample(mu, y).numpy()
    sample_score = torch.sqrt((score ** 2).mean(dim=1)).numpy()

    out = {"point_spearman": spearmanr(score.flatten().numpy(), abs_err.flatten().numpy()).statistic,
           "point_spearman_within": np.mean(within) if within else float("nan"),
           "sample_spearman": spearmanr(sample_score, sample_risk).statistic}
    out["point_aurc"], out["point_naurc"] = aurc_and_normalized(score.flatten().numpy(), (abs_err ** 2).flatten().numpy())
    out["sample_aurc"], out["sample_naurc"] = aurc_and_normalized(sample_score, sample_risk)
    return {name: float(value) for name, value in out.items()}


def ood_subsets(ood_scores, n_test):
    """Test-sample indices of "all" and of the geometry-novelty quartiles Q1-Q4, defined as in olgp/uq/uq_evaluator.py."""
    subsets = {"all": torch.arange(n_test)}
    if ood_scores is not None:
        order = torch.sort(ood_scores, descending=True)[1]
        q = n_test // 4
        subsets.update({"Q4": order[:q], "Q3": order[q:2 * q], "Q2": order[2 * q:3 * q], "Q1": order[3 * q:]})
    return subsets
