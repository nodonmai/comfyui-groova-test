import torch
import torch.nn as nn
from einops import rearrange


class AudioFeatureEncoder(nn.Module):
    def __init__(self, config, input_dim: int = 64, causal: bool = False):
        super().__init__()
        self.config = config
        self.causal = causal

        self.special_token = nn.Parameter(torch.randn(1, 1, 1, config.hidden_size))

        self.in_proj = nn.Linear(input_dim, config.hidden_size, bias=True)

        assert config.vocab_size >= 1, "vocab_size must be >= 1 for encoder"

        assert (
            getattr(config, "model_type", None) == "qwen2"
        ), "AudioFeatureEncoder requires Qwen2.5"

        try:
            from transformers.models.qwen2.modeling_qwen2 import Qwen2Model
        except ImportError:
            raise ImportError("transformers is required for Qwen2 support.")

        text_config = config.to_transformers_config()
        self.encoder = Qwen2Model(text_config)

        if hasattr(self.encoder, "embed_tokens"):
            delattr(self.encoder, "embed_tokens")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, P, D = x.shape

        x = x.to(self.in_proj.weight.dtype)

        x = self.in_proj(x)  # [B, T, P, hidden_size]

        special_tokens = self.special_token.expand(B, T, 1, -1)  # [B, T, 1, hidden_size]
        x = torch.cat([special_tokens, x], dim=2)  # [B, T, P+1, hidden_size]

        x = rearrange(x, "b t p c -> (b t) p c")  # [B*T, P+1, hidden_size]

        seq_len = x.size(1)  # P+1
        if self.causal:
            attention_mask = None
        else:
            attention_mask = torch.zeros(
                x.size(0),
                1,
                seq_len,
                seq_len,
                dtype=x.dtype,
                device=x.device,
            )

        outputs = self.encoder(
            inputs_embeds=x,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        )

        cls_output = outputs.last_hidden_state[:, 0, :]  # [B*T, hidden_size]

        return rearrange(cls_output, "(b t) c -> b t c", b=B)  # [B, T, hidden_size]
