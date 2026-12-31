import os
from collections.abc import Generator
from pathlib import Path

import torch

from .model.groova import GroovaModel


class GroovaMusic:
    """Generate 48 kHz stereo music."""

    def __init__(self, model_dir, *, device="cuda", backend=None):
        root = Path(model_dir).expanduser().resolve()
        backend = backend or os.environ.get("MUSIC_BACKEND", "native")
        if backend not in {"native", "sglang"}:
            raise ValueError("Choose native or sglang")
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Groova Music requires a CUDA GPU")
        if backend == "sglang":
            from .runtime import sglang

            sglang.check_environment()
        model = GroovaModel.from_pretrained(root, device)
        if backend == "sglang":
            sglang.install(model)
        self.model = model

    @property
    def last_abc_tokens(self):
        return list(self.model.last_abc_tokens)

    def generate(self, style_prompt: str, lyrics: str, *, cot: bool = False) -> torch.Tensor:
        return self.model.generate(
            target_lyrics=lyrics, natural_prompt=style_prompt, cot=cot
        )

    def generate_stream(
        self, style_prompt: str, lyrics: str, *, cot: bool = False
    ) -> Generator[tuple[torch.Tensor, bool], None, None]:
        return self.model.generate_streaming(
            target_lyrics=lyrics, natural_prompt=style_prompt, cot=cot
        )
