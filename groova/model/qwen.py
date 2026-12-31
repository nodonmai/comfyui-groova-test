import torch
import torch.nn as nn
from transformers.cache_utils import DynamicCache
from transformers.utils import is_flash_attn_2_available

try:
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Model
except ImportError:
    raise ImportError(
        "transformers is required for Qwen2 support. " "Please install: pip install transformers"
    )


def _has_flash_attn_2():
    if not is_flash_attn_2_available():
        return False
    # FA4 also installs a flash_attn namespace, which Transformers 5.3 can mistake for FA2.
    try:
        from flash_attn import flash_attn_func, flash_attn_varlen_func
    except (ImportError, OSError):
        return False
    return callable(flash_attn_func) and callable(flash_attn_varlen_func)


class _IdentityRotary(nn.Module):
    def __init__(self, head_dim: int):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor):
        bsz, seq_len = position_ids.shape
        cos = torch.ones(
            bsz, seq_len, self.head_dim, device=hidden_states.device, dtype=hidden_states.dtype
        )
        sin = torch.zeros_like(cos)
        return cos, sin


class Qwen25Adapter(nn.Module):
    def __init__(self, config, is_residual: bool = False):
        super().__init__()
        self.config = config

        text_config = config.to_transformers_config()
        text_config._attn_implementation = "flash_attention_2" if _has_flash_attn_2() else "sdpa"

        if is_residual:
            text_config.vocab_size = 1
            text_config.pad_token_id = None

        self._model = Qwen2Model(text_config)
        if is_residual:
            self._model.embed_tokens = nn.Identity()

        if getattr(config, "no_rope", False):
            head_dim = getattr(text_config, "head_dim", None) or (
                text_config.hidden_size // text_config.num_attention_heads
            )
            self._model.rotary_emb = _IdentityRotary(head_dim)

        self._cache: DynamicCache | None = None
        self._batch_size: int | None = None

    @property
    def embed_tokens(self):
        return self._model.embed_tokens

    @property
    def device(self):
        return next(self._model.parameters()).device

    def setup_cache(self, batch_size: int, max_length: int, device, dtype: torch.dtype):
        self._cache = DynamicCache()
        self._batch_size = batch_size

    def clear_cache(self):
        self._cache = None
        self._batch_size = None

    def generate_step(self, input_embed: torch.Tensor) -> torch.Tensor:
        if self._cache is None:
            raise RuntimeError("Cache not initialized. Call setup_cache() first.")

        input_embed = input_embed.unsqueeze(1)

        outputs = self._model(
            inputs_embeds=input_embed,
            attention_mask=None,
            past_key_values=self._cache,
            use_cache=True,
            return_dict=True,
        )

        self._cache = outputs.past_key_values

        return outputs.last_hidden_state[:, -1, :]

    def forward_with_cache(
        self, inputs_embeds: torch.Tensor, is_causal: bool = True
    ) -> tuple[torch.Tensor, DynamicCache]:
        if not is_causal:
            raise ValueError("Qwen25Adapter only supports causal attention")

        outputs = self._model(
            inputs_embeds=inputs_embeds,
            attention_mask=None,
            use_cache=True,
            output_hidden_states=False,
            return_dict=True,
        )

        return outputs.last_hidden_state, outputs.past_key_values
