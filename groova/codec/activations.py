# Implementation adapted from https://github.com/EdwardDixon/snake under the MIT license.

import torch
from torch import nn


@torch.jit.script
def snakebeta(x, alpha, beta, alpha_logscale):
    alpha = alpha.unsqueeze(0).unsqueeze(-1)  # Line up with x to [B, C, T]
    beta = beta.unsqueeze(0).unsqueeze(-1)
    if alpha_logscale:
        alpha = torch.exp(alpha)
        beta = torch.exp(beta)
    x = x + (beta + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    return x


class SnakeBeta(nn.Module):
    """Periodic activation with independent frequency and magnitude."""

    def __init__(self, in_features, alpha_logscale=False):
        super().__init__()
        self.alpha_logscale = torch.BoolTensor([alpha_logscale])
        init = torch.zeros if alpha_logscale else torch.ones
        self.alpha = nn.Parameter(init(in_features))
        self.beta = nn.Parameter(init(in_features))

    def forward(self, x):
        return snakebeta(x, alpha=self.alpha, beta=self.beta, alpha_logscale=self.alpha_logscale[0])
