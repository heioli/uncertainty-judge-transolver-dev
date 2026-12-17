"""Weight-tied (recurrent) Transolver: one cell of Transolver blocks, applied repeatedly to a hidden state."""
import torch
import torch.nn as nn
from timm.layers import trunc_normal_

from olgp.baselines.transolver.src.Transolver_Irregular_Mesh import MLP, Transolver_block
from olgp.judge.contraction import norm_per_geometry


class RecurrentTransolver(nn.Module):
    """
    c       = encoder(x)                 features of the mesh points, [B, N, n_hidden]
    z_{k+1} = cell(merge([z_k, c]))      k = 0, ..., K - 1, with the same weights in every iteration
    output  = head(z_K)                  [B, N, out_dim]

    The encoder, the blocks of the cell and the head are those of the Transolver. `merge` is the only new layer:
    it maps the concatenation of the state and the features back to the width of the blocks.

    K is `n_iterations`. If a `tolerance` is given, the forward pass instead iterates each geometry until its state
    changes by less than the tolerance, for at most `max_iterations` iterations (see `solve`).
    """

    def __init__(self, in_dim, n_hidden, n_blocks, n_head, slice_num, n_iterations, out_dim=1, mlp_ratio=1, act="gelu", dropout=0.0,
                 tolerance=None, max_iterations=None):
        super().__init__()
        self.n_iterations = n_iterations  # K of validation and deployment
        self.tolerance = tolerance  # None: always K iterations
        self.max_iterations = max_iterations
        self.encoder = MLP(in_dim, 2 * n_hidden, n_hidden, n_layers=0, res=False, act=act)
        self.merge = nn.Linear(2 * n_hidden, n_hidden)
        self.cell = nn.ModuleList([
            Transolver_block(num_heads=n_head, hidden_dim=n_hidden, dropout=dropout, act=act, mlp_ratio=mlp_ratio, slice_num=slice_num)
            for _ in range(n_blocks)
        ])
        self.head = nn.Sequential(nn.LayerNorm(n_hidden), nn.Linear(n_hidden, out_dim))
        self.apply(init_linear)
        self.placeholder = nn.Parameter(torch.rand(n_hidden) / n_hidden)  # learned offset of the features, as in the Transolver

    def encode(self, x):
        return self.encoder(x) + self.placeholder

    def step(self, z, c):
        """One iteration: the state z and the features c go through the cell."""
        z = self.merge(torch.cat([z, c], dim=-1))
        for block in self.cell:
            z = block(z)
        return z

    def states(self, x, n_iterations=None, z0_std=0.0):
        """Yields the states z_1, ..., z_K. The start z_0 is zero, or Gaussian noise of standard deviation z0_std."""
        c = self.encode(x)
        z = z0_std * torch.randn_like(c)
        for _ in range(n_iterations or self.n_iterations):
            z = self.step(z, c)
            yield z

    def forward_all(self, x, n_iterations=None, z0_std=0.0):
        """Outputs after every iteration: a list of K tensors [B, N, out_dim]."""
        return [self.head(z) for z in self.states(x, n_iterations, z0_std)]

    @torch.no_grad()
    def solve(self, x):
        """Evaluation only: the state at which each geometry stops [B, N, h], and its number of iterations [B].

        From z_0 = 0, a geometry stops at the first k with ||z_k - z_{k-1}|| / ||z_k|| <= tolerance, and at
        k = max_iterations otherwise.
        """
        c = self.encode(x)
        z = torch.zeros_like(c)
        stopped_state = torch.zeros_like(c)
        iterations = torch.zeros(len(x), dtype=torch.long, device=x.device)  # 0: not stopped yet
        for k in range(1, self.max_iterations + 1):
            z_next = self.step(z, c)
            change = (norm_per_geometry(z_next - z) / norm_per_geometry(z_next)).flatten()
            stops = (iterations == 0) & ((change <= self.tolerance) | (k == self.max_iterations))
            stopped_state = torch.where(stops[:, None, None], z_next, stopped_state)
            iterations = torch.where(stops, k, iterations)
            z = z_next
            if (iterations > 0).all():
                break
        return stopped_state, iterations

    def forward(self, x, fx=None):
        """Output from z_0 = 0: after `n_iterations` iterations, or where `solve` stops if a tolerance is set.

        `fx` is unused: it keeps the Transolver's call model(x, None).
        """
        if self.tolerance is None:
            *_, z = self.states(x)
        else:
            z, _ = self.solve(x)
        return self.head(z)


def init_linear(module):
    """The Transolver's initialization of linear layers (its LayerNorms keep PyTorch's default: weight 1, bias 0)."""
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
