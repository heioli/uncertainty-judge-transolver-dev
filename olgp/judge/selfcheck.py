"""
Checks of the judge benchmark's evaluation code. Run after prepare.py:

    python -m olgp.judge.selfcheck

1. Synthetic checks of the ranking metrics, the calibration and the training sampler.
2. Checks of the weight-tied Transolver (the model of the ens_recurrent judges), with a fixed number of iterations
   and solved to tolerance.
3. Checks of the contraction penalty of the ens_recurrent_hinge judges: its value and its gradient.
4. Checks of the single-network judges: the final hidden states and the variance head.
5. Reproduction checks: the offline metric path must return the numbers that the REEF-GP scripts stored for
   the Deep Ensemble and for REEF-GP (skipped if those results do not exist).
"""
import copy
import os
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from olgp.judge.common import TARGETS, backbone_dir, judge_root, load_cfg, load_targets
from olgp.judge.contraction import jacobian_norm
from olgp.judge.metrics import PROBABILISTIC, aurc_and_normalized, energy_score, ensemble_moments, fit_variance_calibration, probabilistic_metrics, ranking_metrics
from olgp.judge.recurrent_transolver import RecurrentTransolver
from olgp.judge.single import final_states
from olgp.judge.spreads import variance_head
from olgp.judge.train_member import CyclingSampler, build_model


def check(name, condition, detail=""):
    print(f"[{'ok' if condition else 'FAIL'}] {name} {detail}")
    assert condition, name


def synthetic_checks():
    rng = np.random.default_rng(0)
    risk = rng.exponential(size=20000)
    check("oracle order has nAURC 0", abs(aurc_and_normalized(risk, risk)[1]) < 1e-12)
    random_naurc = aurc_and_normalized(rng.normal(size=risk.size), risk)[1]
    check("random order has nAURC near 1", abs(random_naurc - 1) < 0.05, f"({random_naurc:.3f})")
    reversed_naurc = aurc_and_normalized(-risk, risk)[1]
    check("reversed order has nAURC above 1", reversed_naurc > 1.5, f"({reversed_naurc:.3f})")

    torch.manual_seed(0)
    score = torch.rand(200, 500) + 0.1
    y = torch.zeros(200, 500)
    mu = torch.sqrt(0.5 ** 2 * score ** 2 + 0.2 ** 2) * torch.randn(200, 500)  # error variance 0.25 s^2 + 0.04
    a, b = fit_variance_calibration(score, y - mu)
    check("calibration recovers a = 0.5, b = 0.2", abs(a - 0.5) < 0.02 and abs(b - 0.2) < 0.01, f"(a={a:.3f}, b={b:.3f})")
    a, b = fit_variance_calibration(torch.zeros_like(score), y - mu)
    check("zero score gives the constant-variance fit", a == 0 and abs(b - (mu.double() ** 2).mean().sqrt().item()) < 1e-12)
    metrics = ranking_metrics(mu, score, y)
    check("an informative score ranks better than random", metrics["point_naurc"] < 0.95 and metrics["point_spearman"] > 0.1,
          f"(nAURC {metrics['point_naurc']:.3f}, Spearman {metrics['point_spearman']:.3f})")
    check("a constant score has no ranking", np.isnan(ranking_metrics(mu, torch.ones_like(score), y)["sample_naurc"]))

    for n in (125, 500, 1500):
        sampler = CyclingSampler(n, per_epoch=500)
        epochs = [list(sampler) for _ in range(6)]
        counts = np.bincount(np.concatenate(epochs), minlength=n)
        check(f"sampler, {n} samples: 500 draws per epoch, every sample used equally often",
              all(len(epoch) == 500 for epoch in epochs) and counts.max() == counts.min(), f"({counts.min()} times each)")


def recurrent_checks():
    cfg = load_cfg()
    sizes, iterations = cfg.judge.sizes, cfg.judge.recurrent.iterations

    def build(size):
        return RecurrentTransolver(in_dim=2, n_hidden=sizes[size].n_hidden, n_blocks=sizes[size].n_layers, n_head=sizes[size].n_heads,
                                   slice_num=sizes[size].slice_num, n_iterations=iterations)

    for size, expected in (("h16b2", 4329), ("h32b4", 28049)):
        params = sum(p.numel() for p in build(size).parameters())
        check(f"recurrent {size} has {expected:,} parameters", params == expected, f"({params:,})")

    torch.manual_seed(0)
    model, x = build("h16b2").eval(), torch.randn(2, 50, 2)
    with torch.no_grad():
        outputs = model.forward_all(x)
        check(f"recurrent forward is the output of iteration {iterations}", len(outputs) == iterations and torch.equal(model(x, None), outputs[-1]))
        check("recurrent forward is deterministic from z_0 = 0", torch.equal(model(x, None), model(x, None)))
        check("a random start changes the output", not torch.equal(model.forward_all(x, z0_std=0.1)[-1], outputs[-1]))

        # Solving to tolerance (the methods with the suffix "_tol"), with the same weights
        solver = copy.deepcopy(model)
        solver.tolerance, solver.max_iterations = 0.0, iterations
        check(f"tolerance 0 with at most {iterations} iterations is the forward pass with {iterations} iterations", torch.equal(solver(x, None), outputs[-1]))
        solver.tolerance, solver.max_iterations = 1e-3, 20
        states, counts = solver.solve(x)
        alone = [solver.solve(x[i:i + 1]) for i in range(len(x))]
        check("solving to tolerance: a batch gives the state and the iterations of each geometry alone",
              all(torch.allclose(states[i], state[0], atol=1e-6) and counts[i] == count[0] for i, (state, count) in enumerate(alone)),
              f"(iterations {counts.tolist()})")
        check("solving to tolerance: between 2 and max_iterations iterations", 2 <= counts.min() and counts.max() <= 20)

    sum(output.square().mean() for output in model.train().forward_all(x, n_iterations=3, z0_std=0.1)).backward()
    check("a deep-supervised training step gives a finite gradient for every parameter",
          all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))


def contraction_checks():
    """In double precision, on a small weight-tied Transolver with 2 geometries of 6 mesh points."""
    torch.manual_seed(0)
    model = build_model(load_cfg(overrides=["judge.method=ens_recurrent_hinge", "judge.size=h16b2"])).double()
    x = torch.randn(2, 6, 2, dtype=torch.double)
    with torch.no_grad():
        features = model.encode(x)
        *_, z = model.states(x, n_iterations=3)

    # Value: with many rounds of power iteration, the estimate is the largest singular value of the dense Jacobian
    estimate = jacobian_norm(model, x, z, power_rounds=200, fd_step=1e-6)
    jacobian = torch.autograd.functional.jacobian(lambda state: model.step(state, features), z)  # [2, 6, h, 2, 6, h]
    exact = torch.stack([torch.linalg.matrix_norm(jacobian[b, :, :, b].reshape(z[b].numel(), -1), ord=2) for b in range(2)])
    error = ((estimate - exact).abs() / exact).max().item()
    check("contraction: the estimate is sigma_max of the Jacobian of one iteration", error < 1e-2, f"(largest relative difference {error:.1e})")

    # Gradient in the parameters, against central differences along a random direction. Without power iteration the
    # direction v is the random start, so the same seed gives the same v for every parameter value.
    def total(model):
        torch.manual_seed(1)
        return jacobian_norm(model, x, z, power_rounds=0, fd_step=1e-3).sum()

    gradients = torch.autograd.grad(total(model), list(model.parameters()), allow_unused=True)
    torch.manual_seed(2)
    direction = [torch.randn_like(p) for p in model.parameters()]
    analytic = sum((g * d).sum().item() for g, d in zip(gradients, direction) if g is not None)

    def shifted(step):
        moved = copy.deepcopy(model)
        with torch.no_grad():
            for p, d in zip(moved.parameters(), direction):
                p.add_(step * d)
        return total(moved).item()

    numeric = (shifted(1e-6) - shifted(-1e-6)) / 2e-6
    error = abs(analytic - numeric) / abs(numeric)
    check("contraction: the parameter gradient of the estimate matches finite differences", error < 1e-5, f"(relative difference {error:.1e})")


def single_checks():
    torch.manual_seed(0)
    x = torch.randn(2, 50, 2)
    for method, size in (("ens_recurrent", "h16b2"), ("ens_recurrent_hinge", "h16b2"), ("ens_transolver", "tiny")):
        model = build_model(load_cfg(overrides=[f"judge.method={method}", f"judge.size={size}"])).eval()
        states, output = final_states(model, x)
        output_layer = model.head if isinstance(model, RecurrentTransolver) else lambda z: model.blocks[-1].mlp2(model.blocks[-1].ln_3(z))
        with torch.no_grad():
            check(f"{method}: the output layer applied to the final states gives the model output", torch.allclose(output_layer(states), output, atol=1e-6))

    # A member whose error std depends on its hidden state: sigma = exp(z_0 / 2)
    states = {split: torch.randn(n, 100, 8) for split, n in (("train", 200), ("val", 50), ("test", 50))}
    true_sigma = {split: torch.exp(0.5 * z[..., 0]) for split, z in states.items()}
    member = SimpleNamespace(states=states, y={split: torch.zeros_like(sigma) for split, sigma in true_sigma.items()},
                             mean={split: sigma * torch.randn_like(sigma) for split, sigma in true_sigma.items()})
    sigma, _ = variance_head(member, load_cfg().judge.spreads.head)
    log_ratio = (sigma["test"] / true_sigma["test"]).log().abs().mean().item()
    check("variance head recovers a state-dependent error std", log_ratio < 0.1, f"(mean |log ratio| {log_ratio:.3f})")


def reproduction_checks():
    f_all, y = load_targets(judge_root(load_cfg()))
    y = y["test"]
    # The UQ scripts write their YAML to the folder of the default seed and their predictions to that of the first seed
    yaml_dir = os.path.join(backbone_dir(), "Benchmarks")
    data_path = os.path.join(backbone_dir(TARGETS[0]), "Benchmarks", "REEFGP_benchmark_data.pt")

    path = os.path.join(yaml_dir, "benchmarks_eval_UQ_Ensemble.yaml")
    if os.path.exists(path):
        with open(path) as file:
            stored = yaml.safe_load(file)["metrics"]
        ours = probabilistic_metrics(*ensemble_moments(torch.stack([f_all[seed]["test"] for seed in TARGETS])), y)
        for name in PROBABILISTIC:
            check(f"Deep Ensemble {name}", abs(ours[name] - stored[name]["mean"]) <= 1e-4 * abs(stored[name]["mean"]),
                  f"(offline {ours[name]:.6f}, stored {stored[name]['mean']:.6f})")
    else:
        print(f"[skip] no Deep Ensemble result at {path}")

    path = os.path.join(yaml_dir, "benchmarks_eval_UQ_REEFGP.yaml")
    if os.path.exists(path) and os.path.exists(data_path):
        with open(path) as file:
            stored = yaml.safe_load(file)["metrics"]
        data = torch.load(data_path, map_location="cpu", weights_only=False)["all"]
        check("REEF-GP was evaluated on the same test targets", np.allclose(data["gt"][0], y.numpy()))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for i, seed in enumerate(TARGETS):
            mu, sigma = torch.as_tensor(data["pred"][i]), torch.as_tensor(data["std"][i])
            ours = probabilistic_metrics(mu, sigma, y)
            worst = max(abs(ours[name] - stored[name]["values"][i]) / abs(stored[name]["values"][i]) for name in PROBABILISTIC)
            check(f"REEF-GP seed {seed}: rL2, NLL, CRPS, ACE, NIS", worst <= 1e-4, f"(largest relative difference {worst:.1e})")
            es = energy_score(mu, sigma, y, device)  # other random samples than the stored value, so only close
            check(f"REEF-GP seed {seed}: energy score", abs(es - stored["energy"]["values"][i]) <= 0.01 * stored["energy"]["values"][i],
                  f"(offline {es:.4f}, stored {stored['energy']['values'][i]:.4f})")
    else:
        print(f"[skip] no REEF-GP result at {path}")


if __name__ == "__main__":
    synthetic_checks()
    recurrent_checks()
    contraction_checks()
    single_checks()
    reproduction_checks()
    print("All checks passed.")
