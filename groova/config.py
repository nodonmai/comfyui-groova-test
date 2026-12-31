"""Configuration for the Qwen2.5 music checkpoint."""

from pydantic import BaseModel, Field


class Qwen25Config(BaseModel):
    model_type: str = "qwen2"

    vocab_size: int = 151936
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    head_dim: int | None = None

    max_position_embeddings: int = 131072
    rope_theta: float = 1000000.0

    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    attention_bias: bool = True
    attention_dropout: float = 0.0

    bos_token_id: int | None = None
    eos_token_id: int = 151643
    pad_token_id: int | None = 151643

    tie_word_embeddings: bool = True

    no_rope: bool = False

    def model_post_init(self, __context):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    def to_transformers_config(self):
        try:
            from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
        except ImportError:
            raise ImportError(
                "transformers is required for Qwen2 support. "
                "Please install: pip install transformers"
            )

        bos_token_id = self.bos_token_id
        eos_token_id = self.eos_token_id
        pad_token_id = self.pad_token_id
        if self.vocab_size <= 1:
            # Tiny-vocabulary sub-models (the residual acoustic LM has vocab_size=0
            # and replaces embed_tokens with Identity; the feature encoder uses
            # vocab_size=1) never look up text token ids, so inherit no tokenizer ids
            # from the base LM. Transformers warns when bos/eos/pad exceed the vocab.
            bos_token_id = None
            eos_token_id = None
            pad_token_id = None

        return Qwen2Config(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            max_position_embeddings=self.max_position_embeddings,
            rope_theta=self.rope_theta,
            rms_norm_eps=self.rms_norm_eps,
            hidden_act=self.hidden_act,
            attention_bias=self.attention_bias,
            attention_dropout=self.attention_dropout,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=self.tie_word_embeddings,
            use_cache=True,
        )


class CfmConfig(BaseModel):
    # Add time-dependent noise to valid frames from previous audio patches.
    # The checkpoint stores a scalar or one value per latent channel.
    history_noise_enabled: bool = False
    history_noise_amax: float = Field(default=0.3, ge=0.0, lt=1.0)
    history_noise_mean: tuple[float, ...] = (0.0,)
    history_noise_std: tuple[float, ...] = (1.0,)


class AudioEncoderConfig(BaseModel):
    hidden_dim: int = 1024
    ffn_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 4
    kv_channels: int | None = None


class DiTConfig(BaseModel):
    hidden_dim: int = 1024
    ffn_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 4
    kv_channels: int | None = None
    dit_mean_mode: bool = False
    cond_history_patches: int = 4
    # Number of initial layers where target tokens cannot attend to history.
    cond_free_layers: int = 0
    cfm_config: CfmConfig


class GroovaConfig(BaseModel):
    model_type: str = "qwen2"
    lm_config: Qwen25Config
    patch_size: int = 4
    feat_dim: int = 64
    residual_lm_num_layers: int = 8
    residual_lm_no_rope: bool = False
    scalar_quantization_latent_dim: int = 512
    scalar_quantization_scale: int = 9

    encoder_config: AudioEncoderConfig
    dit_config: DiTConfig

    abc_enabled: bool = False
    abc_max_tokens: int = Field(default=8192, gt=0)
    max_length: int = Field(default=8192, gt=0)

    dtype: str = "bfloat16"
