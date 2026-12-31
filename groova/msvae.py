"""Stereo PCM output shared by streaming and whole-song generation."""

import io
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Msvae:
    """One song or chunk. PCM is interleaved signed little-endian 16-bit stereo."""

    pcm: bytes
    index: int = 0
    is_final: bool = True
    sample_rate = 48000
    channels = 2

    @property
    def duration(self):
        return len(self.pcm) / (2 * self.channels * self.sample_rate)

    @staticmethod
    def encode(tensor, *, normalize):
        if tensor.ndim == 3 and tensor.size(0) == 1:
            tensor = tensor[0]
        if tensor.ndim != 2 or tensor.size(0) != 2:
            raise ValueError(f"Expected [2, samples], received {tensor.shape}")
        samples = tensor.detach().float().cpu().numpy().T
        if not samples.size or not np.isfinite(samples).all():
            raise ValueError("Empty or non-finite waveform")
        if normalize:
            peak = np.max(np.abs(samples))
            samples = samples / peak if peak > 1e-8 else np.zeros_like(samples)
        return (samples * 32767).clip(-32768, 32767).astype("<i2").tobytes()

    def _write(self, target):
        with wave.open(target, "wb") as wav:
            wav.setparams((self.channels, 2, self.sample_rate, 0, "NONE", "not compressed"))
            wav.writeframes(self.pcm)

    def to_wav_bytes(self):
        buf = io.BytesIO()
        self._write(buf)
        return buf.getvalue()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write(str(path))
