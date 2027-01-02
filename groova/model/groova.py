"""Music generation from style, lyrics and an optional ABC score."""

import json
import logging
import math
import warnings
from collections.abc import Generator

import torch
from einops import rearrange
from safetensors.torch import load_file
from torch import nn
from tokenizers import Tokenizer

from ..codec.decoder import MsvaeDecoder
from ..config import GroovaConfig, Qwen25Config
from .encoder import AudioFeatureEncoder
from .flow_head import FlowHead
from .flow_matching import ConditionalFlowMatching
from .quantizer import ScalarQuantizationLayer
from .qwen import Qwen25Adapter
from .transformer import MiniCPM4Config

logger = logging.getLogger("GroovaMusic")


def next_and_close(gen):
    try:
        return next(gen)
    finally:
        gen.close()


class GroovaModel(nn.Module):
    DEFAULT_SEED = 42
    DEFAULT_MAX_LEN = 2500
    DEFAULT_CHUNK_SECONDS = 10.0

    def __init__(self, config, tokenizer, msvae, special_token_ids, device):
        super().__init__()
        self.device = device
        self.config = config
        self.feat_dim = config.feat_dim
        self.patch_size = config.patch_size
        self.cond_history_patches = config.dit_config.cond_history_patches
        self.base_lm = Qwen25Adapter(config.lm_config, is_residual=False)
        self.abc_head = nn.Linear(
            config.lm_config.hidden_size, config.lm_config.vocab_size, bias=False
        )

        self.text_tokenizer = tokenizer
        sp = special_token_ids
        self.lyrics_start_token = sp["lyrics_start_token"]
        self.lyrics_end_token = sp["lyrics_end_token"]
        self.audio_start_token = sp["audio_start_token"]

        self.style_start_token = sp["style_start_token"]
        self.style_end_token = sp["style_end_token"]
        self.abc_start_token = sp.get("abc_start_token")
        self.abc_end_token = sp.get("abc_end_token")
        self.last_abc_tokens = []
        self.last_abc_truncated = False
        if config.abc_enabled and (self.abc_start_token is None or self.abc_end_token is None):
            raise ValueError("ABC boundary tokens are required")

        # Residual Acoustic LM
        residual_lm_config = config.lm_config.model_copy(deep=True)
        residual_lm_config.num_hidden_layers = config.residual_lm_num_layers
        residual_lm_config.vocab_size = 0
        residual_lm_config.no_rope = config.residual_lm_no_rope
        self.residual_lm = Qwen25Adapter(residual_lm_config, is_residual=True)

        encoder_config = self._create_encoder_config(config)
        self.feat_encoder = AudioFeatureEncoder(
            encoder_config, input_dim=config.feat_dim, causal=False
        )

        # Flow head for the next acoustic patch
        decoder_config = self._create_decoder_config(config)
        self.feat_decoder = ConditionalFlowMatching(
            in_channels=config.feat_dim,
            cfm_params=config.dit_config.cfm_config,
            estimator=FlowHead(decoder_config, in_channels=config.feat_dim),
            mean_mode=config.dit_config.dit_mean_mode,
        )

        # Projection layers
        self.fsq_layer = ScalarQuantizationLayer(
            config.lm_config.hidden_size,
            config.lm_config.hidden_size,
            config.scalar_quantization_latent_dim,
            config.scalar_quantization_scale,
        )
        self.enc_to_lm_proj = nn.Linear(
            config.encoder_config.hidden_dim, config.lm_config.hidden_size
        )
        self.lm_to_dit_proj = nn.Linear(config.lm_config.hidden_size, config.dit_config.hidden_dim)
        self.res_to_dit_proj = nn.Linear(config.lm_config.hidden_size, config.dit_config.hidden_dim)
        self.fusion_concat_proj = nn.Linear(
            config.lm_config.hidden_size * 2, config.lm_config.hidden_size
        )

        # Stop Predictor
        self.stop_proj = nn.Linear(config.lm_config.hidden_size, config.lm_config.hidden_size)
        self.stop_actn = nn.SiLU()
        self.stop_head = nn.Linear(config.lm_config.hidden_size, 2, bias=False)

        self.msvae = msvae

    @classmethod
    def from_pretrained(cls, root, device):
        path = root / "groova"
        config = GroovaConfig.model_validate_json(
            (path / "config.json").read_text(encoding="utf-8")
        )
        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        tokenizer_config = json.loads(
            (path / "tokenizer_config.json").read_text(encoding="utf-8")
        )
        ids = tokenizer_config["groova_special_tokens"]

        msvae = MsvaeDecoder(root / "msvae", device)
        # Load the two checkpoints independently so every model key is checked.
        model = cls(config, tokenizer, msvae=None, special_token_ids=ids, device=device)
        dtype = getattr(torch, config.dtype)
        model.to(dtype)
        # Preserve the decoder's original rounding before float32 synthesis.
        msvae.to(dtype).to(torch.float32)

        state = load_file(path / "model.safetensors")
        model.load_state_dict(state, strict=True)
        del state
        model.msvae = msvae
        model.to(device).eval()
        model.feat_decoder.estimator = torch.compile(
            model.feat_decoder.estimator, mode="reduce-overhead"
        )
        return model

    def _dtype(self):
        return next(self.parameters()).dtype

    def _create_encoder_config(self, config: GroovaConfig):
        return Qwen25Config(
            model_type="qwen2",
            vocab_size=1,
            hidden_size=config.encoder_config.hidden_dim,
            intermediate_size=config.encoder_config.ffn_dim,
            num_hidden_layers=config.encoder_config.num_layers,
            num_attention_heads=config.encoder_config.num_heads,
            num_key_value_heads=config.encoder_config.num_heads,
            max_position_embeddings=config.max_length,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=False,
            eos_token_id=0,
            pad_token_id=None,
        )

    def _create_decoder_config(self, config: GroovaConfig):
        if not 0 <= config.dit_config.cond_free_layers <= config.dit_config.num_layers:
            raise ValueError("cond_free_layers must be between 0 and the number of DiT layers")
        return MiniCPM4Config(
            cond_free_layers=config.dit_config.cond_free_layers,
            hidden_size=config.dit_config.hidden_dim,
            intermediate_size=config.dit_config.ffn_dim,
            num_attention_heads=config.dit_config.num_heads,
            num_hidden_layers=config.dit_config.num_layers,
            kv_channels=config.dit_config.kv_channels,
            max_position_embeddings=config.max_length,
            num_key_value_heads=config.dit_config.num_heads,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
        )

    def _tokenize_style_prompt(self, natural_prompt: str) -> list[int]:
        text = natural_prompt or ""
        ids = self.text_tokenizer.encode(text).ids if text else []
        return [self.style_start_token] + ids + [self.style_end_token]

    def setup_inference_cache(self, batch_size: int = 1):
        lm_dtype = self._dtype()

        # base_lm
        if self.base_lm._cache is None or self.base_lm._batch_size != batch_size:
            self.base_lm.setup_cache(batch_size, self.config.max_length, self.device, lm_dtype)

        # residual_lm
        if self.residual_lm._cache is None or self.residual_lm._batch_size != batch_size:
            self.residual_lm.setup_cache(batch_size, self.config.max_length, self.device, lm_dtype)

    def generate(self, *args, **kwargs) -> torch.Tensor:
        return next_and_close(
            self._generate(*args, streaming=False, streaming_chunk_seconds=None, **kwargs)
        )

    def generate_streaming(
        self, *args, **kwargs
    ) -> Generator[tuple[torch.Tensor, bool], None, None]:
        return self._generate(*args, streaming=True, **kwargs)

    @torch.inference_mode()
    def generate_abc(
        self,
        lyrics_ids,
        natural_prompt,
        *,
        max_tokens,
        temperature,
        top_p,
        audio_budget,
        progress_callback=None,
        cancel_check=None,
    ):
        """Generate score tokens with the base language model, excluding boundary markers.

        Both LM caches are cleared afterward. Audio generation then prefills the
        returned score with an end marker once in both LMs. Scores reaching the
        content-token limit are truncated so audio generation can continue.
        """
        self.last_abc_truncated = False
        if not self.config.abc_enabled:
            raise ValueError("This checkpoint was not trained with ABC")
        limit = self.config.abc_max_tokens if max_tokens is None else int(max_tokens)
        if (
            not 1 <= limit <= self.config.abc_max_tokens
            or not math.isfinite(temperature)
            or temperature < 0
            or not math.isfinite(top_p)
            or not 0 < top_p <= 1
        ):
            raise ValueError("Invalid ABC generation limit/temperature/top_p")
        ids = (
            self._tokenize_style_prompt(natural_prompt) + list(lyrics_ids) + [self.abc_start_token]
        )
        if len(ids) + limit + 2 + audio_budget > self.config.max_length:
            raise ValueError("ABC + prompt + requested audio budget exceeds combined max_length")
        self.base_lm.clear_cache()
        self.residual_lm.clear_cache()
        tokens = []
        try:
            embeds = self.base_lm.embed_tokens(torch.tensor([ids], device=self.device))

            states, cache = self.base_lm.forward_with_cache(embeds, is_causal=True)
            self.base_lm._cache = cache
            hidden = states[:, -1]
            for abc_step in range(limit):
                if cancel_check is not None:
                    cancel_check()
                if progress_callback is not None:
                    progress_callback(abc_step, limit)
                logits = self.abc_head(hidden).float()
                # ABC uses ordinary Qwen BPE IDs, plus our end marker.
                allowed = torch.arange(logits.size(-1), device=logits.device) < 151643
                allowed[self.abc_end_token] = True
                if not tokens:
                    allowed[self.abc_end_token] = False
                logits = logits.masked_fill(~allowed, -torch.inf)
                if temperature == 0:
                    token = logits.argmax(dim=-1)
                else:
                    logits = logits / temperature
                    sorted_logits, sorted_ids = logits.sort(dim=-1, descending=True)
                    remove = sorted_logits.softmax(-1).cumsum(-1) > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
                    sampled = torch.multinomial(sorted_logits.softmax(-1), 1)
                    token = sorted_ids.gather(-1, sampled).squeeze(-1)
                value = int(token.item())
                if value == self.abc_end_token:
                    return tokens
                tokens.append(value)
                if len(tokens) < limit:
                    hidden = self.base_lm.generate_step(self.base_lm.embed_tokens(token))
            self.last_abc_truncated = True
            warnings.warn(
                f"ABC reached {limit} content tokens; forcing abc_end and continuing audio generation",
                RuntimeWarning,
                stacklevel=2,
            )
            return tokens
        finally:
            self.base_lm.clear_cache()
            self.residual_lm.clear_cache()

    @torch.inference_mode()
    def _generate(self, *args, **kwargs):
        """Isolate cache state for successful, failed, and closed generations."""
        self.last_abc_tokens = []
        self.last_abc_truncated = False
        self.base_lm.clear_cache()
        self.residual_lm.clear_cache()
        try:
            yield from self._generate_core(*args, **kwargs)
        finally:
            self.base_lm.clear_cache()
            self.residual_lm.clear_cache()

    def _validate_audio_budget(self, text_length, natural_prompt, max_len):
        prefix_length = len(self._tokenize_style_prompt(natural_prompt))
        total = prefix_length + text_length + max_len
        if total > self.config.max_length:
            raise ValueError(
                f"Prompt + score + audio generation ({total}) exceeds combined "
                f"max_length ({self.config.max_length})"
            )

    @torch.inference_mode()
    def _generate_core(
        self,
        target_lyrics: str,
        natural_prompt: str,
        *,
        streaming: bool,
        streaming_chunk_seconds: float | None = DEFAULT_CHUNK_SECONDS,
        seed: int = DEFAULT_SEED,
        min_len: int = 10,
        max_len: int = DEFAULT_MAX_LEN,
        inference_timesteps: int = 40,
        cfg_value: float = 1.5,
        sampler: str = "euler",
        cot: bool = False,
        abc_max_tokens: int | None = 3000,
        abc_temperature: float = 0.8,
        abc_top_p: float = 0.95,
        use_cfg_zero_star: bool = True,
        apg_switch_ratio: float = 0.5,
        apg_eta: float = 0.0,
        apg_momentum: float = -0.5,
        apg_norm_threshold: float = 0.0,
        abc_text: str | None = None,
        progress_callback=None,
        abc_progress_callback=None,
        stage_callback=None,
        cancel_check=None,
    ):
        if max_len < 1 or min_len < 0 or min_len >= max_len:
            raise ValueError("Require 0 <= min_len < max_len")
        if inference_timesteps < 1:
            raise ValueError("Inference steps must be positive")
        if sampler not in ("euler", "multistep"):
            raise ValueError("sampler must be 'euler' or 'multistep'")
        if not isinstance(target_lyrics, str) or not isinstance(natural_prompt, str):
            raise TypeError("lyrics and style_prompt must be strings")
        if not isinstance(cot, bool):
            raise TypeError("cot must be a boolean")

        torch.manual_seed(seed)
        lyrics_ids = self.text_tokenizer.encode(target_lyrics).ids
        if len(lyrics_ids) == 0 or lyrics_ids[0] != self.lyrics_start_token:
            lyrics_ids = [self.lyrics_start_token] + list(lyrics_ids)
        if lyrics_ids[-1] != self.lyrics_end_token:
            lyrics_ids = list(lyrics_ids) + [self.lyrics_end_token]

        # A user supplied ABC score takes precedence over internal CoT generation.
        # It is tokenized and inserted exactly like a score produced by generate_abc.
        supplied_abc = abc_text.strip() if isinstance(abc_text, str) else ""
        use_abc = False
        abc_ids: list[int] = []
        if supplied_abc:
            if not self.config.abc_enabled or self.abc_start_token is None or self.abc_end_token is None:
                raise ValueError("This checkpoint was not trained with ABC")
            abc_ids = list(self.text_tokenizer.encode(supplied_abc).ids)
            if not abc_ids:
                raise ValueError("ABC input produced no tokens")
            special = [i for i in abc_ids if i >= 151643]
            if special:
                raise ValueError(
                    "ABC input contains special token ids (for example chat template tokens); "
                    "pass plain ABC notation without special tokens"
                )
            if len(abc_ids) > self.config.abc_max_tokens:
                raise ValueError(
                    f"ABC input is {len(abc_ids)} tokens, exceeding abc_max_tokens={self.config.abc_max_tokens}"
                )
            self.last_abc_tokens = list(abc_ids)
            self.last_abc_truncated = False
            use_abc = True
        elif cot:
            abc_ids = list(
                self.generate_abc(
                    lyrics_ids,
                    natural_prompt,
                    max_tokens=abc_max_tokens,
                    temperature=abc_temperature,
                    top_p=abc_top_p,
                    audio_budget=max_len,
                    progress_callback=abc_progress_callback if abc_progress_callback is not None else progress_callback,
                    cancel_check=cancel_check,
                )
            )
            if abc_progress_callback is not None:
                abc_progress_callback(len(abc_ids), int(abc_max_tokens or self.config.abc_max_tokens))
            self.last_abc_tokens = list(abc_ids)
            self.last_abc_truncated = bool(getattr(self, "last_abc_truncated", False))
            use_abc = True

        if use_abc:
            lyrics_ids.append(self.abc_start_token)
            lyrics_ids.extend(abc_ids)
            lyrics_ids.append(self.abc_end_token)

        lyrics_ids.append(self.audio_start_token)

        # Fit the requested audio budget into the checkpoint's combined max_length.
        prefix_length = len(self._tokenize_style_prompt(natural_prompt))
        available = self.config.max_length - prefix_length - len(lyrics_ids)
        if available < 1:
            raise ValueError(
                f"Prompt + score + audio budget exceeds combined max_length "
                f"({self.config.max_length}): style/lyrics/ABC use "
                f"{prefix_length + len(lyrics_ids)} tokens. Shorten the prompt, lyrics or ABC input."
            )
        if max_len > available:
            warnings.warn(
                f"max_len={max_len} exceeds the combined max_length budget; reducing max_len to {available}",
                RuntimeWarning,
                stacklevel=2,
            )
            max_len = available
            if min_len >= max_len:
                min_len = max(0, max_len - 1)

        text_token = torch.tensor([lyrics_ids], device=self.device)
        inference_result = self._inference(
            text_token,
            natural_prompt,
            min_len=min_len,
            max_len=max_len,
            inference_timesteps=inference_timesteps,
            cfg_value=cfg_value,
            sampler=sampler,
            streaming=streaming,
            use_cfg_zero_star=use_cfg_zero_star,
            apg_switch_ratio=apg_switch_ratio,
            apg_eta=apg_eta,
            apg_momentum=apg_momentum,
            apg_norm_threshold=apg_norm_threshold,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        if streaming:

            def latent_chunks():
                try:
                    for latent_pred in inference_result:
                        yield latent_pred.to(torch.float32)
                finally:
                    inference_result.close()

            decoded = self.msvae.decode_stream(
                latent_chunks(), chunk_seconds=streaming_chunk_seconds
            )
            try:
                yield from decoded
            finally:
                decoded.close()
        else:
            latent_pred = next_and_close(inference_result)
            if stage_callback is not None:
                stage_callback("decode", latent_pred)
            yield self.msvae.decode(latent_pred.to(torch.float32)).cpu()

    @torch.inference_mode()
    def _inference(
        self,
        text: torch.Tensor,
        natural_prompt: str,
        *,
        min_len: int,
        max_len: int,
        inference_timesteps: int,
        cfg_value: float,
        sampler: str,
        streaming: bool,
        use_cfg_zero_star: bool,
        apg_switch_ratio: float,
        apg_eta: float,
        apg_momentum: float,
        apg_norm_threshold: float,
        progress_callback=None,
        cancel_check=None,
    ):
        B = text.size(0)
        self.setup_inference_cache(B)
        N, P, D = self.cond_history_patches, self.patch_size, self.feat_dim
        style_ids = self._tokenize_style_prompt(natural_prompt)
        style_embed = (
            self.base_lm.embed_tokens(torch.tensor(style_ids, dtype=torch.long, device=self.device))
            .unsqueeze(0)
            .to(self._dtype())
        )
        combined_embed_p = torch.cat([style_embed, self.base_lm.embed_tokens(text)], dim=1)
        cond_history = combined_embed_p.new_zeros((B, N, P, D))
        history_valid = torch.zeros(B, N, device=self.device, dtype=torch.bool)
        pred_feat_seq = []

        # The entire prefix consists of text and score tokens. There is no reference audio.
        enc_outputs_full, kv_cache_tuple = self.base_lm.forward_with_cache(
            combined_embed_p, is_causal=True
        )
        self.base_lm._cache = kv_cache_tuple

        lm_hidden = enc_outputs_full[:, -1, :]
        residual_enc_inputs = self.fusion_concat_proj(
            torch.cat((enc_outputs_full, torch.zeros_like(enc_outputs_full)), dim=-1)
        )
        residual_enc_outputs, residual_kv_cache_tuple = self.residual_lm.forward_with_cache(
            residual_enc_inputs, is_causal=True
        )
        self.residual_lm._cache = residual_kv_cache_tuple
        residual_hidden = residual_enc_outputs[:, -1, :]
        stop_announced = False
        self.last_stopped_naturally = False

        for i in range(max_len):
            if cancel_check is not None:
                cancel_check()
            if progress_callback is not None:
                progress_callback(i, max_len)
            dit_hidden_1 = self.lm_to_dit_proj(lm_hidden)
            dit_hidden_2 = self.res_to_dit_proj(residual_hidden)
            dit_hidden = torch.cat((dit_hidden_1, dit_hidden_2), dim=-1)

            pred_feat = self.feat_decoder(
                mu=dit_hidden,
                patch_size=self.patch_size,
                cond=cond_history.reshape(B, N * P, D).transpose(1, 2).contiguous(),
                cond_mask=history_valid.repeat_interleave(P, dim=1).unsqueeze(1),
                n_timesteps=inference_timesteps,
                cfg_value=cfg_value,
                sampler=sampler,
                use_cfg_zero_star=use_cfg_zero_star,
                apg_switch_ratio=apg_switch_ratio,
                apg_eta=apg_eta,
                apg_momentum=apg_momentum,
                apg_norm_threshold=apg_norm_threshold,
            ).transpose(1, 2)

            curr_embed = self.feat_encoder(pred_feat.unsqueeze(1))
            curr_embed = self.enc_to_lm_proj(curr_embed)

            cond_history = torch.cat((cond_history[:, 1:], pred_feat.unsqueeze(1)), dim=1)
            history_valid = torch.cat((history_valid[:, 1:], history_valid.new_ones(B, 1)), dim=1)

            if streaming:
                feat_pred = rearrange(
                    pred_feat.unsqueeze(1), "b t p d -> b d (t p)", b=B, p=self.patch_size
                )
                yield feat_pred

            else:
                pred_feat_seq.append(pred_feat.unsqueeze(1))
            # The stop predictor is ignored until i > min_len, so skip its GPU sync
            # entirely before then. This does not change the sample in any way.
            if i > min_len:
                stop_flag = (
                    self.stop_head(self.stop_actn(self.stop_proj(lm_hidden)))
                    .argmax(dim=-1)[0]
                    .cpu()
                    .item()
                )
                if stop_flag == 1:
                    self.last_stopped_naturally = True
                    if not stop_announced:
                        stop_announced = True
                        logger.info(
                            "GroovaMusic: stop predictor ended the song at %.2f s (patch %d)",
                            (i + 1) * 0.16, i + 1,
                        )
                    break
            if i >= max_len - 1:
                # No need to advance the LM / residual LM after the final patch.
                break

            lm_hidden = self.base_lm.generate_step(curr_embed[:, 0, :])
            lm_hidden = self.fsq_layer(lm_hidden)

            curr_residual_input = self.fusion_concat_proj(
                torch.cat((lm_hidden, curr_embed[:, 0, :]), dim=-1)
            )
            residual_hidden = self.residual_lm.generate_step(curr_residual_input)

        if not streaming:
            pred_feat_seq = torch.cat(pred_feat_seq, dim=1)
            feat_pred = rearrange(pred_feat_seq, "b t p d -> b d (t p)", b=B, p=self.patch_size)

            yield feat_pred
