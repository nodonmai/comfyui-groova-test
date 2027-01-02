# SPDX-License-Identifier: GPL-3.0-only
# Adapted from NidAll/ComfyUI-GroovaMusic-INT8 (GPL-3.0); changes were made.
# See LICENSE and NOTICE.

"""Producer networks for unified GroovaMusic checkpoints.

Layout highlights:
- every transformer block uses merged QKV and gate/up projections and packed
  projections built on ComfyUI quantized ops;
- norm/SwiGLU/residual fusion is delegated to ``comfy.ops.linear_input_act`` so
  INT8 ConvRot kernels can consume projections without materialising norm or
  activation tensors in HBM;
- all per-frame operations are written for capture inside one CUDA graph.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _comfy_ops():
    import comfy.ops as comfy_ops
    return comfy_ops


def _kitchen():
    import comfy_kitchen as ck
    return ck


def rope_rotations(positions: torch.Tensor, head_dim: int, theta: float) -> torch.Tensor:
    """Build rotation matrices in the layout used by ``comfy_kitchen`` split-half RoPE.

    Returns [1, S, 1, head_dim/2, 2, 2] in float32.
    """
    inv_freq = 1.0 / (
        float(theta)
        ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    )
    angles = positions.to(torch.float32)[:, None] * inv_freq[None, :]
    cos = angles.cos()
    sin = angles.sin()
    # Each 2x2 block is [[cos, -sin], [sin, cos]].
    block = torch.stack(
        (torch.stack((cos, -sin), dim=-1), torch.stack((sin, cos), dim=-1)), dim=-2
    )
    return block[None, :, None]


class TransformerBlock(nn.Module):
    """Pre-norm attention block with packed QKV and gate/up projections."""

    def __init__(self, dim, ffn, heads, kv_heads, bias, eps, ops, factory):
        super().__init__()
        self.heads = int(heads)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(dim) // int(heads)
        self.norm1 = ops.RMSNorm(dim, eps=eps, **factory)
        self.qkv = ops.Linear(dim, (heads + 2 * kv_heads) * self.head_dim, bias=bias, **factory)
        self.out = ops.Linear(dim, dim, bias=False, **factory)
        self.norm2 = ops.RMSNorm(dim, eps=eps, **factory)
        self.gate_up = ops.Linear(dim, 2 * ffn, bias=False, **factory)
        self.down = ops.Linear(ffn, dim, bias=False, **factory)

    def project(self, x, rope):
        ck = _kitchen()
        comfy_ops = _comfy_ops()
        b, s, _ = x.shape
        qkv = comfy_ops.linear_input_act(self.qkv, x, "rms_norm", self.norm1)
        qkv = qkv.view(b, s, self.heads + 2 * self.kv_heads, self.head_dim)
        qk, v = qkv.split([self.heads + self.kv_heads, self.kv_heads], dim=2)
        if rope is not None:
            qk = ck.apply_rope_split_half1(qk, rope)
        q, k = qk.transpose(1, 2).split([self.heads, self.kv_heads], dim=1)
        return q, k, v.transpose(1, 2)

    def finish(self, x, attention, ones):
        comfy_ops = _comfy_ops()
        out = comfy_ops.linear_input_act(self.out, attention, None, residual=x, residual_scale=ones)
        gated = comfy_ops.linear_input_act(self.gate_up, out, "rms_norm", self.norm2)
        return comfy_ops.linear_input_act(self.down, gated, "swiglu", residual=out, residual_scale=ones)

    def forward(self, x, rope, ones, attn_mask=None, rows=None):
        q, k, v = self.project(x, rope)
        if rows is not None:
            x = x[:, rows]
            q = q[:, :, rows]
            if attn_mask is not None:
                attn_mask = attn_mask[rows]
        kwargs = {"attn_mask": attn_mask}
        if self.heads != self.kv_heads:
            kwargs["enable_gqa"] = True
        attention = F.scaled_dot_product_attention(q, k, v, **kwargs)
        return self.finish(x, attention.transpose(1, 2).flatten(2), ones)


class LanguageModel(nn.Module):
    """Qwen2-style causal decoder with fixed-size KV caches."""

    def __init__(self, dim, ffn, heads, kv_heads, layers, theta, eps, ops, factory):
        super().__init__()
        self.kv_heads = int(kv_heads)
        self.head_dim = int(dim) // int(heads)
        self.theta = theta
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, ffn, heads, kv_heads, True, eps, ops, factory)
            for _ in range(int(layers))
        )
        self.norm = ops.RMSNorm(dim, eps=eps, **factory)

    def new_cache(self, batch, capacity, device, dtype):
        return [
            torch.zeros(
                (2, batch, self.kv_heads, capacity, self.head_dim),
                device=device,
                dtype=dtype,
            )
            for _ in self.blocks
        ]

    def prefill(self, x, cache, rope, ones):
        length = x.shape[1]
        for block, kv in zip(self.blocks, cache):
            q, k, v = block.project(x, None if rope is None else rope[:, :length])
            kv[0, :, :, :length] = k
            kv[1, :, :, :length] = v
            attention = F.scaled_dot_product_attention(
                q, k, v, is_causal=length > 1, enable_gqa=True
            )
            x = block.finish(x, attention.transpose(1, 2).flatten(2), ones)
        return self.norm(x)

    def step(self, x, cache, rope, ones, position, lengths):
        ck = _kitchen()
        x = x[:, None]
        for block, kv in zip(self.blocks, cache):
            q, k, v = block.project(x, rope)
            kv[0].index_copy_(2, position, k)
            kv[1].index_copy_(2, position, v)
            attention = ck.flash_attention_decode_gqa(q.contiguous(), kv[0], kv[1], lengths)
            x = block.finish(x, attention, ones)
        return self.norm(x)[:, 0]


class PatchEncoder(nn.Module):
    """Bidirectional encoder turning one latent patch into a language-model token."""

    def __init__(self, latent, dim, ffn, heads, layers, eps, ops, factory):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, dim, **factory))
        self.proj_in = ops.Linear(latent, dim, **factory)
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, ffn, heads, heads, True, eps, ops, factory)
            for _ in range(int(layers))
        )
        self.norm = ops.RMSNorm(dim, eps=eps, **factory)

    def forward(self, x, rope, ones):
        query = self.query.to(dtype=x.dtype).expand(x.shape[0], -1, -1)
        x = torch.cat((query, self.proj_in(x)), dim=1)
        last = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            x = block(x, rope, ones, rows=slice(0, 1) if i == last else None)
        return self.norm(x[:, 0])


class FlowHead(nn.Module):
    """Velocity network for the next latent patch.

    Token order: two conditioning tokens, one time token, history frames, then the
    noisy patch frames.  The final block only evaluates the patch rows.
    """

    def __init__(self, latent, dim, ffn, heads, layers, history_free_layers, eps, ops, factory):
        super().__init__()
        self.dim = int(dim)
        self.history_free_layers = int(history_free_layers)
        self.proj_in = ops.Linear(latent, dim, **factory)
        self.history_in = ops.Linear(latent, dim, **factory)
        self.time1 = ops.Linear(dim, dim, **factory)
        self.time2 = ops.Linear(dim, dim, **factory)
        self.time_shift = nn.Parameter(torch.empty(dim, **factory))
        self.history_mean = nn.Parameter(
            torch.empty(latent, device=factory.get("device"), dtype=torch.float32)
        )
        self.history_std = nn.Parameter(
            torch.empty(latent, device=factory.get("device"), dtype=torch.float32)
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, ffn, heads, heads, False, eps, ops, factory)
            for _ in range(int(layers))
        )
        self.norm = ops.RMSNorm(dim, eps=eps, **factory)
        self.proj_out = ops.Linear(dim, latent, **factory)

    def time_tokens(self, t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32)
            * (-math.log(10000.0) / (half - 1))
        )
        angles = 1000.0 * t.float()[:, None] * freqs[None, :]
        x = torch.cat((angles.sin(), angles.cos()), dim=-1).to(dtype)
        x = self.time2(F.silu(self.time1(x)))
        return x + self.time_shift.to(dtype=x.dtype)

    def history_tokens(self, history, valid, noise, amount, dtype):
        mean = self.history_mean
        std = self.history_std
        keep = (1.0 - amount.square()).sqrt()
        noisy = history * keep + mean * (1.0 - keep) + noise * std * amount
        return self.history_in((noisy * valid).to(dtype))

    def forward(self, x, condition, time, history, rope, mask, ones):
        b, p, _ = x.shape
        dtype = condition.dtype
        patch = self.proj_in(x.to(dtype))
        rest = torch.cat((time.expand(b, 1, -1), history, patch), dim=1)
        if len(condition) == b:
            tokens = torch.cat((condition, rest), dim=1)
        else:
            tokens = torch.cat((condition, rest.repeat(2, 1, 1)), dim=1)
        last = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            block_mask = mask if i < self.history_free_layers else None
            block_rows = slice(-p, None) if i == last else None
            tokens = block(tokens, rope, ones, attn_mask=block_mask, rows=block_rows)
        return self.proj_out(self.norm(tokens)).float()


class GroovaProducer(nn.Module):
    """Full producer network for a unified checkpoint."""

    def __init__(self, config, device=None, dtype=None, operations=None):
        super().__init__()
        if operations is None:
            operations = _comfy_ops().manual_cast
        ops = operations
        factory = {"device": device, "dtype": dtype}
        lm, enc, flow = config["lm"], config["encoder"], config["flow"]
        eps = float(config["eps"])
        dim = int(lm["dim"])
        self.config = config
        self.dtype = dtype
        self.base = LanguageModel(
            dim, lm["ffn"], lm["heads"], lm["kv_heads"], lm["layers"],
            float(lm["theta"]), eps, ops, factory,
        )
        self.residual = LanguageModel(
            dim, lm["ffn"], lm["heads"], lm["kv_heads"], lm["residual_layers"],
            None, eps, ops, factory,
        )
        self.encoder = PatchEncoder(
            config["latent"], enc["dim"], enc["ffn"], enc["heads"], enc["layers"],
            eps, ops, factory,
        )
        self.flow = FlowHead(
            config["latent"], flow["dim"], flow["ffn"], flow["heads"], flow["layers"],
            flow["history_free_layers"], eps, ops, factory,
        )
        self.encoder_to_lm = ops.Linear(enc["dim"], dim, **factory)
        self.fusion = ops.Linear(2 * dim, dim, **factory)
        self.base_to_flow = ops.Linear(dim, flow["dim"], **factory)
        self.residual_to_flow = ops.Linear(dim, flow["dim"], **factory)
        self.fsq_in = ops.Linear(dim, config["fsq_dim"], **factory)
        self.fsq_out = ops.Linear(config["fsq_dim"], dim, **factory)
        self.stop1 = ops.Linear(dim, dim, **factory)
        self.stop2 = ops.Linear(dim, 2, bias=False, **factory)

    def quantize(self, x):
        scale = float(self.config["fsq_scale"])
        return self.fsq_out(torch.round(torch.tanh(self.fsq_in(x)) * scale) / scale)

    def stop(self, hidden):
        return self.stop2(F.silu(self.stop1(hidden))).float().argmax(-1)


class TextHead(nn.Module):
    """Vocabulary projection used while writing an ABC score."""

    def __init__(self, dim, vocab, device=None, dtype=None, operations=None):
        super().__init__()
        if operations is None:
            operations = _comfy_ops().manual_cast
        self.proj = operations.Linear(dim, vocab, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.proj(x)
