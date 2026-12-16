"""Contraction penalty of the weight-tied Transolver: the largest singular value of the Jacobian of one iteration.

    J = d step(z, c) / d z,        sigma_max(J) >= ||J v||  for every unit vector v

If sigma_max(J) < 1 around the iterates, the iteration z_{k+1} = step(z_k, c) is a contraction: it converges to the
same fixed point from every start. `jacobian_norm` estimates sigma_max(J) as ||J v||, with the direction v from a few
rounds of power iteration (v <- J^T J v).

The products J v are finite differences of the step, on purpose. PyTorch (2.5.1) treats the mean and the standard
deviation inside nn.LayerNorm as constants when a Jacobian product is differentiated again, so the parameter gradient
of an autograd J v (torch.func.jvp, or a double backward pass) through the Transolver blocks is wrong. A finite
difference only needs ordinary backward passes. selfcheck.py checks the gradient and the value.
"""
import torch


def norm_per_geometry(tensor):
    """Euclidean norm over the mesh points and channels of each geometry: [B, N, h] -> [B, 1, 1]."""
    return tensor.flatten(1).norm(dim=1)[:, None, None]


@torch.no_grad()
def largest_direction(model, features, z, eps, rounds):
    """Unit vector v [B, N, h] after `rounds` rounds of v <- J^T J v from a random start. Nothing here has a gradient.

    J v is the one-sided difference (step(z + eps v) - step(z)) / eps, and J^T u a backward pass through step(z).
    """
    with torch.enable_grad():
        z_in = z.clone().requires_grad_(True)
        z_out = model.step(z_in, features)
    v = torch.randn_like(z)
    v = v / norm_per_geometry(v)
    for _ in range(rounds):
        Jv = (model.step(z + eps * v, features) - z_out) / eps
        v = torch.autograd.grad(z_out, z_in, Jv, retain_graph=True)[0]
        v = v / norm_per_geometry(v)
    return v


def jacobian_norm(model, x, z, power_rounds, fd_step):
    """Estimate of sigma_max(J) at the state z [B, N, h] of the normalized inputs x: one value per geometry, [B].

    Differentiable in the parameters of the model; the state z and the direction v are constants. The step of the
    finite differences is `fd_step` times the norm of z.
    """
    z = z.detach()
    features = model.encode(x)
    eps = fd_step * norm_per_geometry(z)
    v = largest_direction(model, features.detach(), z, eps, power_rounds)
    Jv = (model.step(z + eps * v, features) - model.step(z - eps * v, features)) / (2 * eps)
    return norm_per_geometry(Jv).flatten()
