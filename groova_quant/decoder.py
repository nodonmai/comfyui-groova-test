# SPDX-License-Identifier: GPL-3.0-only
# Adapted from NidAll/ComfyUI-GroovaMusic-INT8 (GPL-3.0); changes were made.
# See LICENSE and NOTICE.

"""Folded MSVAE waveform decoder for unified GroovaMusic checkpoints.

The unified checkpoint stores the decoder with weight normalisation folded into
plain convolution weights, SnakeBeta parameters pre-exponentiated into
``alpha``/``gain`` and a single half-band filter shared by every anti-aliased
activation.  Activations are evaluated in polyphase form: a pair of consecutive
samples is represented as two channels, so the 12-tap upsample/downsample filters
become 7-tap convolutions at the original sample rate.
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch import nn


@contextlib.contextmanager
def _exact_fp32_convolutions():
    """Disable cuDNN TF32 for decoder convolutions.

    With TF32 enabled, cuDNN picks different reduced-precision algorithms for
    different input window lengths; through 127 anti-aliased activations those
    tiny per-operation differences amplify (measured up to ~0.15 absolute) and
    make windowed decoding differ from a full-song pass. Disabling TF32 for the
    decode call makes windowed and full decoding numerically identical.
    """
    previous = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = previous


def _polyphase_kernels(filter12: torch.Tensor):
    """Split a 12-tap half-band filter into up/down polyphase kernels.

    2x upsample + SnakeBeta + 2x downsample is algebraically identical to:
      - pad the signal by 3 samples (replicate), conv1d from 1 to 2 channels (7 taps)
      - apply SnakeBeta to the two phase channels
      - replicate-pad the phase edges and conv1d from 2 to 1 channel (7 taps)
    """
    f = filter12.flatten()
    zero = f.new_zeros(1)
    up = torch.stack(
        (
            torch.cat((2.0 * f[1::2].flip(0), zero)),
            torch.cat((zero, 2.0 * f[0::2].flip(0))),
        )
    )
    down = torch.stack(
        (
            torch.cat((zero, f[1::2])),
            torch.cat((f[0::2], zero)),
        )
    )
    return up[:, None], down[None]


class _SnakeActivation(nn.Module):
    """Anti-aliased SnakeBeta with folded parameters."""

    def __init__(self, channels, device=None, dtype=None):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(channels, 1, 1, device=device, dtype=dtype))
        self.gain = nn.Parameter(torch.empty(channels, 1, 1, device=device, dtype=dtype))

    def forward(self, x, up_w, down_w):
        b, c, t = x.shape
        if b != 1:
            # The decoder is always called on one window; support larger batches
            # by applying the same operation window by window.
            return torch.cat([self.forward(x[i:i + 1], up_w, down_w) for i in range(b)], dim=0)
        y = F.conv1d(F.pad(x.view(c, 1, t), (3, 3), mode="replicate"), up_w)
        y = torch.addcmul(y, self.gain, torch.sin(self.alpha * y).square_())
        # Replicate padding at the original rate repeats the first (respectively
        # last) sample into both phase channels.
        left = y[:, :1, :1].expand(-1, 2, 3)
        right = y[:, 1:, -1:].expand(-1, 2, 3)
        y = torch.cat((left, y, right), dim=-1)
        return F.conv1d(y, down_w).view(1, c, t)


class _ResidualBlock(nn.Module):
    def __init__(self, channels, kernel, dilations, device=None, dtype=None):
        super().__init__()
        self.convs1 = nn.ModuleList(
            nn.Conv1d(
                channels, channels, kernel, dilation=d,
                padding=(kernel - 1) * d // 2, device=device, dtype=dtype,
            )
            for d in dilations
        )
        self.convs2 = nn.ModuleList(
            nn.Conv1d(
                channels, channels, kernel, dilation=1,
                padding=kernel // 2, device=device, dtype=dtype,
            )
            for _ in dilations
        )
        self.acts = nn.ModuleList(
            _SnakeActivation(channels, device=device, dtype=dtype)
            for _ in range(2 * len(dilations))
        )

    def forward(self, x, up_w, down_w):
        for i, (conv1, conv2) in enumerate(zip(self.convs1, self.convs2)):
            h = conv1(self.acts[2 * i](x, up_w, down_w))
            x = conv2(self.acts[2 * i + 1](h, up_w, down_w)).add_(x)
        return x


def _context_frames(config) -> int:
    """Latent frames on each side needed for a window to match full-song decode."""
    activation = 6  # up/down filter support
    frames = 3 + activation  # output projection + final activation
    max_res_kernel = max(config["res_kernels"])
    for rate, kernel in zip(reversed(config["rates"]), reversed(config["kernels"])):
        frames += sum(
            2 * activation + max_res_kernel // 2 * (dilation + 1)
            for dilation in config["dilations"]
        )
        frames = math.ceil((frames + kernel - 1 - (kernel - rate) // 2) / rate)
    return frames + 3


class GroovaDecoder(nn.Module):
    """MSVAE decoder: [T, 64] latents at 25 Hz -> stereo 48 kHz waveform."""

    def __init__(self, config, device=None, dtype=torch.float32):
        super().__init__()
        c = config
        self.latent = int(c["latent"])
        channels = int(c["channels"])
        self.rates = list(c["rates"])
        self.kernels = list(c["kernels"])
        self.res_kernels = list(c["res_kernels"])
        self.dilations = list(c["dilations"])
        self.hop = math.prod(self.rates)
        self.context = _context_frames(c)

        self.conv_in = nn.Conv1d(self.latent, channels, 7, padding=3, device=device, dtype=dtype)
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for i, (rate, kernel) in enumerate(zip(self.rates, self.kernels)):
            ch_in = channels >> i
            ch_out = channels >> (i + 1)
            self.ups.append(
                nn.ConvTranspose1d(
                    ch_in, ch_out, kernel, stride=rate,
                    padding=(kernel - rate) // 2, device=device, dtype=dtype,
                )
            )
            self.blocks.append(
                nn.ModuleList(
                    _ResidualBlock(ch_out, k, self.dilations, device=device, dtype=dtype)
                    for k in self.res_kernels
                )
            )
        last = channels >> len(self.rates)
        self.act_out = _SnakeActivation(last, device=device, dtype=dtype)
        self.conv_out = nn.Conv1d(last, 2, 7, padding=3, bias=False, device=device, dtype=dtype)
        self.filter = nn.Parameter(torch.empty(12, device=device, dtype=torch.float32))

    def forward(self, z):
        up_w, down_w = _polyphase_kernels(self.filter)
        x = self.conv_in(z)
        for upsample, blocks in zip(self.ups, self.blocks):
            x = upsample(x)
            total = blocks[0](x, up_w, down_w)
            for block in blocks[1:]:
                total = total.add_(block(x, up_w, down_w))
            x = total.div_(len(blocks))
        x = self.act_out(x, up_w, down_w)
        x = self.conv_out(x)
        return x.clamp_(-1.0, 1.0)

    def decode(self, latent, core=650, progress=None):
        """Decode [T, 64] latents to float32 stereo [2, samples] on CPU in windows.

        Windows overlap by the decoder's exact receptive context, so decoding a long
        song in small pieces is numerically equivalent to one full pass.
        """
        params = next(self.parameters())
        device = params.device
        z_full = latent.detach().to(device=device, dtype=torch.float32).T[None]
        frames = z_full.shape[-1]
        out = torch.empty(2, frames * self.hop, dtype=torch.float32)
        core = max(1, int(core))
        context = int(self.context)
        with _exact_fp32_convolutions():
            for start in range(0, frames, core):
                stop = min(start + core, frames)
                left = max(0, start - context)
                right = min(frames, stop + context)
                audio = self(z_full[..., left:right])[0]
                sample_start = (start - left) * self.hop
                sample_stop = (stop - left) * self.hop
                out[:, start * self.hop:stop * self.hop] = audio[:, sample_start:sample_stop].float().cpu()
                if progress is not None:
                    progress(stop - start)
        return out
