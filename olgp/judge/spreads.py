"""
Spread estimators of a single-network judge: the standard deviation sigma_g of one trained judge member,
estimated without any other member. No file access; olgp/judge/single.py loads the member and stores the judge.

Every estimator has the signature

    estimator(member, settings) -> ({"val": sigma_g [N, P], "test": sigma_g [N, P]}, number of added parameters)

where `member` is a `Member` of olgp/judge/single.py and `settings` the estimator's block in `judge.spreads` of
configs/config_judge.yaml. A new estimator is one function here, one entry in SPREADS and one block in the config.
"""
import copy
import math

import torch
import torch.nn as nn


def gaussian_nll(log_sigma, error):
    """Negative log-likelihood of N(0, sigma^2) for the errors, without its constant."""
    return (log_sigma + 0.5 * error ** 2 * torch.exp(-2 * log_sigma)).mean()


def variance_head(member, settings):
    """sigma_g from a small MLP on the member's final hidden state, trained on the member's own training errors.

    The head sees the state of one mesh point (standardized with the training statistics) and returns log sigma_g
    in units of the member's rms training error. Its loss is the Gaussian NLL of the errors g - y on the member's
    training samples. The epoch with the lowest validation NLL is kept, as for the member's own checkpoint.
    """
    device = member.states["train"].device
    error = {split: (member.mean[split] - member.y[split]).to(device) for split in ("train", "val")}
    scale = error["train"].pow(2).mean().sqrt()
    mean, std = member.states["train"].mean(dim=(0, 1)), member.states["train"].std(dim=(0, 1)).clamp(min=1e-6)
    inputs = {split: (states - mean) / std for split, states in member.states.items()}

    width = settings.width
    head = nn.Sequential(nn.Linear(len(mean), width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)).to(device)
    log_sigma = lambda states: head(states).squeeze(-1).clamp(-10, 10)

    n_train = len(inputs["train"])
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=settings.lr,
                                                    total_steps=settings.epochs * math.ceil(n_train / settings.batch_size))
    best_nll, best_weights = float("inf"), None
    for _ in range(settings.epochs):
        for batch in torch.randperm(n_train, device=device).split(settings.batch_size):
            loss = gaussian_nll(log_sigma(inputs["train"][batch]), error["train"][batch] / scale)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
        with torch.no_grad():
            val_nll = gaussian_nll(log_sigma(inputs["val"]), error["val"] / scale).item()
        if val_nll < best_nll:
            best_nll, best_weights = val_nll, copy.deepcopy(head.state_dict())

    head.load_state_dict(best_weights)
    with torch.no_grad():
        sigma = {split: (scale * torch.exp(log_sigma(inputs[split]))).cpu() for split in ("val", "test")}
    return sigma, sum(p.numel() for p in head.parameters())


SPREADS = {"head": variance_head}
