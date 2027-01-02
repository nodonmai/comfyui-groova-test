"""MSVAE synthesis with bounded overlap and no acoustic encoder."""

import contextlib
import json
import math

import torch
from safetensors import safe_open
from torch import nn

from .bigvgan import AttrDict, BigVGAN

STRIP_CKPT_PREFIXES = (
    "module.",
    "model.",
    "generator.",
    "ema_generator.",
    "ema_model.",
    "online_model.",
)


def strip_ckpt_prefixes(key):
    changed = True
    while changed:
        changed = False
        for prefix in STRIP_CKPT_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


@contextlib.contextmanager
def _exact_fp32_convolutions():
    """Disable cuDNN TF32 while synthesising audio so overlapping decode tiles
    use the same FP32 convolution precision as a single full-song pass."""
    previous = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = previous


class MsvaeDecoder(nn.Module):
    sample_rate = 48000
    frame_rate = 25
    decode_chunk_size = sample_rate // frame_rate
    latent_dim = 64

    def __init__(self, path, device):
        super().__init__()
        self.device = device
        self.msvae_dtype = torch.float32
        h = AttrDict(
            json.loads((path / "bigvgan_v2_48khz_25hz_base_vae64.json").read_text(encoding="utf-8"))
        )
        if h.num_mels != self.latent_dim or math.prod(h.upsample_rates) != self.decode_chunk_size:
            raise ValueError("Expected 64 latents at 25 Hz for the 48 kHz decoder")
        h.out_channels = 2
        self.decoder = BigVGAN(h)
        # Read only waveform decoder tensors from the checkpoint.
        with safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
            state = {}
            for key in weights.keys():
                name = strip_ckpt_prefixes(key)
                if name.startswith("decoder."):
                    if name in state:
                        raise ValueError(f"Duplicate decoder weight {name}")
                    state[name] = weights.get_tensor(key)
            self.load_state_dict(state, strict=True)
        self.to(device=device, dtype=self.msvae_dtype).eval()

    def _synthesize(self, z):
        return self.decoder(z.transpose(1, 2))

    def decode(
        self,
        latents: torch.Tensor,
    ) -> torch.Tensor:
        if latents.dim() == 2:
            latents = latents.unsqueeze(0)

        B, D, T = latents.shape

        chunk_size = 750  # ~30s @ 25Hz
        overlap = 50  # ~2s @ 25Hz

        if T <= chunk_size:
            # msvae.decode expects [B, T, D]
            z_input = latents.transpose(1, 2).to(self.device).to(self.msvae_dtype)
            with torch.no_grad(), _exact_fp32_convolutions():
                audio = self._synthesize(z_input)
            return audio

        stride = chunk_size - 2 * overlap
        if stride <= 0:
            raise ValueError(f"chunk_size {chunk_size} must be > 2 * overlap {overlap}")
        num_steps = math.ceil(T / stride)

        with _exact_fp32_convolutions():
            return self._tiled_decode_gpu(latents, B, T, stride, overlap, num_steps)

    @torch.inference_mode()
    def decode_stream(self, latent_chunks, chunk_seconds=30.0, overlap_frames=50):
        """Yield (audio, is_final) using bounded latent context and right lookahead.

        Emit chunk_seconds of new audio per full chunk (30 s by default),
        rounded to 25 Hz latent frames, with up to 50 frames of
        context on either side. Context audio is cropped, never emitted twice.
        """
        core_frames = int(round(chunk_seconds * self.frame_rate))
        if core_frames < 1 or overlap_frames < 0:
            raise ValueError("Invalid streaming chunk size or overlap")
        buffer = None
        buffer_start = total_frames = core_start = 0

        def decode_core(core_end):
            win_start = max(0, core_start - overlap_frames)
            win_end = min(total_frames, core_end + overlap_frames)
            window = buffer[..., win_start - buffer_start : win_end - buffer_start]
            with _exact_fp32_convolutions():
                audio = self._synthesize(window.transpose(1, 2).to(self.device, self.msvae_dtype))
            samples_per_frame = self.decode_chunk_size
            if audio.shape[-1] != window.shape[-1] * samples_per_frame:
                raise ValueError("Unexpected VAE output length for streaming window")
            start = (core_start - win_start) * samples_per_frame
            stop = (core_end - win_start) * samples_per_frame
            return audio[..., start:stop].contiguous().cpu()

        try:
            for latent in latent_chunks:
                if latent.ndim != 3 or latent.shape[-1] == 0:
                    raise ValueError("Expected nonempty streaming latent [B, D, T]")
                buffer = latent if buffer is None else torch.cat((buffer, latent), dim=-1)
                total_frames += latent.shape[-1]
                while total_frames >= core_start + core_frames + overlap_frames:
                    core_end = core_start + core_frames
                    audio = decode_core(core_end)
                    core_start = core_end
                    keep_start = max(0, core_start - overlap_frames)
                    buffer = buffer[..., keep_start - buffer_start :].contiguous()
                    buffer_start = keep_start
                    yield audio, False
            while core_start < total_frames:
                core_end = min(core_start + core_frames, total_frames)
                audio = decode_core(core_end)
                core_start = core_end
                yield audio, core_start == total_frames
        finally:
            close = getattr(latent_chunks, "close", None)
            if close is not None:
                close()

    def _tiled_decode_gpu(self, latents, B, T, stride, overlap, num_steps):
        decoded_audio_list = []
        upsample_factor = None

        for i in range(num_steps):
            core_start = i * stride
            core_end = min(core_start + stride, T)
            win_start = max(0, core_start - overlap)
            win_end = min(T, core_end + overlap)

            latent_chunk = latents[:, :, win_start:win_end]
            # msvae.decode expects [B, T, D]
            z_input = latent_chunk.transpose(1, 2).to(self.device).to(self.msvae_dtype)
            with torch.no_grad():
                audio_chunk = self._synthesize(z_input)

            if upsample_factor is None:
                upsample_factor = audio_chunk.shape[-1] / latent_chunk.shape[-1]

            added_start = core_start - win_start
            trim_start = int(round(added_start * upsample_factor))
            added_end = win_end - core_end
            trim_end = int(round(added_end * upsample_factor))

            audio_len = audio_chunk.shape[-1]
            end_idx = audio_len - trim_end if trim_end > 0 else audio_len
            audio_core = audio_chunk[:, :, trim_start:end_idx]
            decoded_audio_list.append(audio_core)

        final_audio = torch.cat(decoded_audio_list, dim=-1)
        return final_audio
