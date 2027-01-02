# SPDX-License-Identifier: GPL-3.0-only
# Adapted from NidAll/ComfyUI-GroovaMusic-INT8 (GPL-3.0); changes were made.
# See LICENSE and NOTICE.

"""Runtime and engine for unified GroovaMusic checkpoints (INT8 ConvRot / BF16 / FP32).

The engine loads a single safetensors checkpoint containing configuration,
tokenizer, producer networks, text head and MSVAE decoder.  Quantized layers are
created by ComfyUI's mixed-precision ops and managed by native ModelPatchers, so
ComfyUI's memory manager can offload/reload them alongside other models.

Per-patch generation is executed as a whole frame (flow solver + patch encoder +
both language-model decode steps) in one CUDA graph when the model is fully
resident.  Stop flags are pipelined one frame behind with pinned host memory so
the GPU queue stays busy.
"""

from __future__ import annotations

from collections import deque
import contextlib
import json
import logging
import math
import os
import threading
import time
import types
import warnings
from pathlib import Path

import torch

from groova_engine import (
    _GenerationProgress,
    _file_signature,
    _states_lock,
    extend_abc_to_duration,
    execute_generate_audio,
)

from .decoder import GroovaDecoder
from .model import GroovaProducer, TextHead, rope_rotations
from .sampler import build_plan, solve

logger = logging.getLogger("GroovaMusic")

_FRAMES_PER_PATCH = 4
_WARMUP_FRAMES = 2
_MIN_FREE_VRAM_FOR_LARGE_DECODE_WINDOW = 1200 << 20


class _GraphCaptureError(RuntimeError):
    pass


def read_unified_header(path: str):
    """Read and validate the metadata of a unified GroovaMusic checkpoint."""
    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
    except Exception as exc:
        raise ValueError(
            f"{os.path.basename(str(path))!r} could not be opened as a GroovaMusic unified checkpoint "
            "(expected a .safetensors file with groova_config metadata). Use GroovaMusic Test Model Loader "
            "for upstream split 'groova' + 'msvae' folders. "
            f"Underlying error: {exc}"
        ) from exc
    raw = metadata.get("groova_config")
    if not raw:
        raise ValueError(
            f"{os.path.basename(path)!r} is not a converted GroovaMusic unified checkpoint "
            "(missing groova_config metadata). Use the upstream 'groova' + 'msvae' files with "
            "the GroovaMusic Test Model Loader, or select a single-file unified checkpoint with "
            "the GroovaMusic Test INT8 Loader."
        )
    try:
        config = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"{os.path.basename(path)!r} has invalid groova_config metadata: {exc}") from exc
    if config.get("version") != 1:
        raise ValueError(
            f"{os.path.basename(path)!r} uses unsupported GroovaMusic checkpoint version "
            f"{config.get('version')!r}; only version 1 is supported."
        )
    for key in ("lm", "encoder", "flow", "decoder", "tokens"):
        if key not in config:
            raise ValueError(f"{os.path.basename(path)!r} groova_config is missing section {key!r}")
    return config, metadata


def is_unified_groova_checkpoint(path: str) -> bool:
    try:
        read_unified_header(path)
        return True
    except Exception:
        return False


def resolve_unified_model_path(model_name: str) -> str:
    """Resolve a file name listed by the native-style ComfyUI model folders."""
    import folder_paths
    from groova_engine import MODEL_FOLDERS

    raw = str(model_name)
    explicit = None
    for folder in MODEL_FOLDERS:
        suffix = f" [{folder}]"
        if raw.endswith(suffix):
            explicit = folder
            raw = raw[: -len(suffix)]
            break
    folders = (explicit,) if explicit else MODEL_FOLDERS
    for folder in folders:
        try:
            path = folder_paths.get_full_path(folder, raw)
        except Exception:
            path = None
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(
        f"GroovaMusic checkpoint not found: {model_name!r}. Place the single-file unified "
        "checkpoint under ComfyUI/models/checkpoints/ or ComfyUI/models/diffusion_models/."
    )


def is_unified_groova_option(name: str) -> bool:
    try:
        return is_unified_groova_checkpoint(resolve_unified_model_path(name))
    except Exception:
        return False


def fingerprint_unified_selection(model_name: str):
    try:
        return _file_signature(resolve_unified_model_path(model_name))
    except Exception:
        return (0, 0)


class _GraphRunner:
    def __init__(self, device):
        self.device = device
        self.graph = torch.cuda.CUDAGraph()
        self.warm_stream = torch.cuda.Stream(device=device)

    def warm(self, fn):
        current = torch.cuda.current_stream(self.device)
        self.warm_stream.wait_stream(current)
        with torch.cuda.stream(self.warm_stream):
            fn()
        current.wait_stream(self.warm_stream)

    def record(self, fn):
        torch.cuda.synchronize(self.device)
        with torch.cuda.graph(self.graph):
            fn()

    def replay(self):
        self.graph.replay()

    def close(self):
        try:
            torch.cuda.synchronize(self.device)
        except Exception:
            pass
        # Graph temps are not retained after the run; resetting the graph pool can
        # emit a harmless "uncaptured free of a captured allocation" warning on the
        # cudaMallocAsync allocator. Keep the console clean.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.graph.reset()


@contextlib.contextmanager
def _replay_frames(step_fn, device, enabled):
    """Yield run(); run eagerly first, then warm and capture into one graph."""
    graph = _GraphRunner(device) if enabled else None
    calls = 0

    def run():
        nonlocal calls
        calls += 1
        if graph is None:
            return step_fn()
        if calls <= _WARMUP_FRAMES:
            try:
                return graph.warm(step_fn)
            except Exception as exc:
                raise _GraphCaptureError(f"CUDA graph warmup failed: {exc}") from exc
        if calls == _WARMUP_FRAMES + 1:
            try:
                graph.record(step_fn)
            except Exception as exc:
                raise _GraphCaptureError(f"CUDA graph capture failed: {exc}") from exc
        graph.replay()

    try:
        yield run
    finally:
        if graph is not None:
            try:
                graph.close()
            except Exception:
                pass


class _FrameState:
    """Device-resident state for one song; step() advances the song by one patch."""

    def __init__(self, net, prompt_emb, noise, plan, cfg, sampler, use_cfg_zero_star, device, dtype):
        self.net = net
        self.noise = noise
        self.plan = list(plan)
        self.cfg = float(cfg)
        self.sampler = sampler
        self.use_cfg_zero_star = bool(use_cfg_zero_star)
        self.dtype = dtype
        c = net.config
        batch, limit, rows, latent = noise.shape
        self.batch = int(batch)
        self.limit = int(limit)
        self.patch = int(c["patch"])
        self.history_rows = int(rows) - self.patch
        lm, enc, flow = c["lm"], c["encoder"], c["flow"]
        self.ones = {
            "lm": torch.ones(lm["dim"], device=device, dtype=dtype),
            "enc": torch.ones(enc["dim"], device=device, dtype=dtype),
            "flow": torch.ones(flow["dim"], device=device, dtype=dtype),
        }
        times = torch.tensor(
            [p[0] for p in self.plan], device=device, dtype=torch.float32
        )
        self.time = net.flow.time_tokens(times, dtype)[:, None, None]
        history_noise = float(c.get("history_noise", 0.0))
        amount = times * history_noise if history_noise > 0.0 else torch.zeros_like(times)
        self.amount = amount.view(-1, 1, 1, 1)

        tokens = 3 + int(rows)
        self.flow_rope = rope_rotations(
            torch.arange(tokens, device=device),
            int(flow["dim"]) // int(flow["heads"]),
            float(flow["theta"]),
        )
        self.enc_rope = rope_rotations(
            torch.arange(1 + self.patch, device=device),
            int(enc["dim"]) // int(enc["heads"]),
            float(enc["theta"]),
        )
        history_mask = (
            (torch.arange(tokens, device=device) >= 3)
            & (torch.arange(tokens, device=device) < 3 + self.history_rows)
        )
        mask = torch.zeros(tokens, tokens, device=device, dtype=dtype)
        mask.masked_fill_(
            history_mask[None, :] & ~history_mask[:, None], torch.finfo(dtype).min
        )
        self.mask = mask

        length = int(prompt_emb.shape[1])
        capacity = math.ceil((length + self.limit) / 128) * 128
        self.rope_table = rope_rotations(
            torch.arange(capacity, device=device),
            int(lm["dim"]) // int(lm["heads"]),
            float(lm["theta"]),
        )
        self.base_cache = net.base.new_cache(batch, capacity, device, dtype)
        self.residual_cache = net.residual.new_cache(batch, capacity, device, dtype)
        ones_lm = self.ones["lm"]
        hidden = net.base.prefill(prompt_emb, self.base_cache, self.rope_table, ones_lm)
        fusion_input = net.fusion(
            torch.cat((hidden, torch.zeros_like(hidden)), dim=-1)
        )
        residual = net.residual.prefill(
            fusion_input, self.residual_cache, None, ones_lm
        )
        self.hidden = hidden[:, -1].repeat(batch, 1).contiguous()
        self.residual = residual[:, -1].repeat(batch, 1).contiguous()

        self.history = torch.zeros(
            batch, self.history_rows, latent, device=device, dtype=torch.float32
        )
        self.valid = torch.zeros(self.history_rows, 1, device=device, dtype=torch.float32)
        self.latents = torch.zeros(
            batch, self.limit, self.patch, latent, device=device, dtype=torch.float32
        )
        self.stops = torch.zeros(batch, self.limit, device=device, dtype=torch.int64)
        self.frame = torch.zeros(1, device=device, dtype=torch.int64)
        self.position = torch.full((1,), length, device=device, dtype=torch.int64)
        self.lengths = torch.full((batch,), length + 1, device=device, dtype=torch.int32)

    def _velocity_inputs(self):
        net = self.net
        noise = self.noise.index_select(1, self.frame)[:, 0]
        condition = torch.stack(
            (net.base_to_flow(self.hidden), net.residual_to_flow(self.residual)), dim=1
        )
        if self.cfg != 1.0:
            condition = torch.cat((condition, torch.zeros_like(condition)), dim=0)
        history = net.flow.history_tokens(
            self.history, self.valid, noise[:, self.patch:], self.amount, self.dtype
        )
        return noise[:, :self.patch], condition, history

    def _generate_patch(self):
        net = self.net
        noise, condition, history = self._velocity_inputs()
        ones = self.ones["flow"]
        time_tokens = self.time
        flow_rope = self.flow_rope
        mask = self.mask

        def velocity(i, x):
            return net.flow(x, condition, time_tokens[i], history[i], flow_rope, mask, ones)

        return solve(
            velocity, noise, self.plan, self.cfg, self.sampler, self.use_cfg_zero_star
        )

    def step(self):
        net = self.net
        dtype = self.dtype
        patch = self._generate_patch()
        self.latents.index_copy_(1, self.frame, patch[:, None])
        self.stops.index_copy_(1, self.frame, net.stop(self.hidden)[:, None])
        self.history.copy_(torch.cat((self.history[:, self.patch:], patch), dim=1))
        self.valid.copy_(
            torch.cat(
                (self.valid[self.patch:], torch.ones_like(self.valid[:self.patch])), dim=0
            )
        )
        patch_bf = patch.to(dtype)
        feedback = net.encoder_to_lm(
            net.encoder(patch_bf, self.enc_rope, self.ones["enc"])
        )
        hidden = net.quantize(
            net.base.step(
                feedback,
                self.base_cache,
                self.rope_table.index_select(1, self.position),
                self.ones["lm"],
                self.position,
                self.lengths,
            )
        )
        fused = net.fusion(torch.cat((hidden, feedback), dim=-1))
        self.hidden.copy_(hidden)
        self.residual.copy_(
            net.residual.step(
                fused,
                self.residual_cache,
                None,
                self.ones["lm"],
                self.position,
                self.lengths,
            )
        )
        self.frame.add_(1)
        self.position.add_(1)
        self.lengths.add_(1)


class UnifiedGroovaEngine:
    """Loaded unified GroovaMusic checkpoint with node-facing generation methods."""

    _is_unified_groova_engine = True

    def __init__(self, path: str, config: dict, metadata: dict, use_cuda_graphs: bool = True):
        import comfy.model_management as mm
        import comfy.ops as comfy_ops
        import comfy.utils as comfy_utils
        from safetensors import safe_open
        from tokenizers import Tokenizer

        self.path = str(path)
        self.raw_config = config
        self.metadata = metadata
        self.device = torch.device(mm.get_torch_device())
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("GroovaMusic requires a CUDA GPU (the model is not supported on CPU).")
        self.dtype = torch.bfloat16 if mm.should_use_bf16(self.device) else torch.float32
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.run_lock = threading.RLock()
        self.model_name: str | None = None
        self.model = None  # resolved net after loading
        self._closed = False

        tokens = config["tokens"]
        self.abc_enabled = "abc_start" in tokens and "abc_end" in tokens
        self.abc_max_tokens = int(config.get("abc_max_tokens", 8192))
        self.config = types.SimpleNamespace(
            max_length=int(config["max_length"]),
            abc_enabled=self.abc_enabled,
            abc_max_tokens=self.abc_max_tokens,
            feat_dim=int(config["latent"]),
            patch_size=int(config["patch"]),
            raw_config=config,
        )
        self._special = tokens

        started = time.perf_counter()
        with safe_open(self.path, framework="pt", device="cpu") as handle:
            state = {k: handle.get_tensor(k) for k in handle.keys()}
        tokenizer_tensor = state.pop("tokenizer")
        self.tokenizer = Tokenizer.from_str(bytes(tokenizer_tensor.numpy().tobytes()).decode("utf-8"))
        self.embedding = state.pop("embed.weight")  # kept on CPU; only looked-up rows transfer
        state, _ = comfy_utils.convert_old_quants(state, "", metadata)
        operations = comfy_ops.manual_cast
        if any(k.endswith(".comfy_quant") for k in state):
            disabled = comfy_ops.get_disabled_quant_formats(self.device)
            operations = comfy_ops.mixed_precision_ops(
                {"mixed_ops": True}, self.dtype, disabled=disabled
            )
        self.operations = operations

        parts = {"head.": {}, "decoder.": {}, "": {}}
        for key, value in state.items():
            for prefix in ("head.", "decoder."):
                if key.startswith(prefix):
                    parts[prefix][key[len(prefix):]] = value
                    break
            else:
                parts[""][key] = value
        del state

        # Construct modules under the meta device context WITHOUT passing an explicit
        # device argument: ComfyUI's quantized Linear loader uses
        # factory_kwargs["device"] when assigning weights, and must see None so the
        # real checkpoint tensors stay on CPU for ModelPatcher to move to the GPU.
        # Passing device=meta here silently turns every linear weight into a meta/zero
        # tensor (the model then produces noise).
        with torch.no_grad(), torch.device("meta"):
            net = GroovaProducer(
                config, dtype=self.dtype, operations=operations
            )
            head = TextHead(
                int(config["lm"]["dim"]),
                int(config["lm"]["vocab"]),
                dtype=self.dtype,
                operations=operations,
            )
            decoder = GroovaDecoder(config["decoder"], dtype=torch.float32)

        with torch.no_grad():
            net.load_state_dict(parts[""], strict=True, assign=True)
            head.load_state_dict(parts["head."], strict=True, assign=True)
            decoder_state = {k: v.float() for k, v in parts["decoder."].items()}
            decoder.load_state_dict(decoder_state, strict=True, assign=True)
        net.eval().requires_grad_(False)
        head.eval().requires_grad_(False)
        decoder.eval().requires_grad_(False)

        import comfy.model_patcher as mp
        self.patcher = mp.ModelPatcher(
            net, load_device=self.device, offload_device=mm.unet_offload_device()
        )
        self.head_patcher = mp.ModelPatcher(
            head, load_device=self.device, offload_device=mm.unet_offload_device()
        )
        self.decoder_patcher = mp.ModelPatcher(
            decoder, load_device=self.device, offload_device=mm.unet_offload_device()
        )
        self.model = net
        self._graphs_ok = None
        self._working_bytes = 0
        logger.info(
            "GroovaMusic: loaded unified checkpoint %s (dtype=%s, ops=%s) in %.1fs",
            os.path.basename(self.path), self.dtype, "quantized" if operations is not comfy_ops.manual_cast else "plain",
            time.perf_counter() - started,
        )

    # -- memory / loading ------------------------------------------------
    def _load_patchers(self, patchers, working_memory: int) -> bool:
        import comfy.model_management as mm

        total = sum(p.model_size() for p in patchers)
        try:
            fits = (
                mm.get_total_memory(self.device) - total
                > working_memory + mm.extra_reserved_memory()
            )
        except Exception:
            fits = False
        loaded_before = sum(p.loaded_size() for p in patchers)
        mm.load_models_gpu(
            patchers, memory_required=working_memory, force_full_load=bool(fits)
        )
        resident = all(p.loaded_size() >= p.model_size() for p in patchers)
        if not resident:
            logger.warning(
                "GroovaMusic: not enough free VRAM for the whole model; running without CUDA graphs (slower)."
            )
        elif loaded_before < total:
            logger.info(
                "GroovaMusic: %.1f GB resident", sum(p.loaded_size() for p in patchers) / 1e9
            )
        return resident

    def _load_for_generation(self, ids_len: int, max_frames: int) -> bool:
        working_memory = (600 << 20) + (ids_len + max_frames) * (48 << 10)
        resident = self._load_patchers([self.patcher], working_memory)
        return resident

    def _graphs_enabled(self, resident: bool) -> bool:
        if not (self.use_cuda_graphs and resident and self.device.type == "cuda"):
            return False
        if self._graphs_ok is None:
            try:
                import comfy_kitchen as ck
                self._graphs_ok = bool(
                    ck.flash_attention_decode_gqa_is_available(self.device, self.dtype)
                )
            except Exception:
                self._graphs_ok = False
        return self._graphs_ok

    def close(self):
        self._closed = True
        self.model = None
        self.patcher = None
        self.head_patcher = None
        self.decoder_patcher = None
        self.embedding = None

    # -- tokenization ----------------------------------------------------
    def _section_ids(self, name: str, text: str) -> list[int]:
        start = int(self._special[name + "_start"])
        end = int(self._special[name + "_end"])
        ids = self.tokenizer.encode(text).ids if text else []
        ids = [int(i) for i in ids if int(i) not in (start, end)]
        return [start, *ids, end]

    def style_token_ids(self, style_prompt: str) -> list[int]:
        return self._section_ids("style", style_prompt or "")

    def lyrics_token_ids(self, lyrics: str) -> list[int]:
        return self._section_ids("lyrics", lyrics or "")

    def text_token_ids(self, text: str) -> list[int]:
        return [int(i) for i in self.tokenizer.encode(text).ids] if text else []

    def decode_abc_tokens(self, tokens) -> str:
        tokens = [int(t) for t in tokens]
        if not tokens:
            return ""
        try:
            return self.tokenizer.decode(tokens, skip_special_tokens=False)
        except Exception:
            return ""

    def prompt_ids(self, style_prompt: str, lyrics: str, abc_text: str = "") -> list[int]:
        ids = self.style_token_ids(style_prompt) + self.lyrics_token_ids(lyrics)
        if abc_text and abc_text.strip():
            ids += self._section_ids("abc", abc_text)
        return ids

    def explicit_abc_tokens(self, abc_text: str) -> list[int]:
        """Tokenize a user-supplied ABC score like the reference prompt section.

        Boundary tokens that may appear in raw tokenizer output are filtered out
        and re-added exactly once by the prompt builder; other special token ids
        are rejected, and an empty score is an error rather than silently ignored.
        """
        raw = [int(i) for i in self.tokenizer.encode(abc_text).ids]
        boundaries = {int(self._special["abc_start"]), int(self._special["abc_end"])}
        tokens = [i for i in raw if i not in boundaries]
        special = [
            i for i in tokens if i >= int(self.raw_config["lm"]["text_vocab"])
        ]
        if special:
            raise ValueError(
                "ABC input contains special token ids (for example chat template tokens); "
                "pass plain ABC notation without special tokens"
            )
        if not tokens:
            raise ValueError("ABC input produced no tokens")
        if len(tokens) > self.abc_max_tokens:
            raise ValueError(
                f"ABC input is {len(tokens)} tokens, exceeding abc_max_tokens={self.abc_max_tokens}"
            )
        return tokens

    def embed_ids(self, ids):
        return self.embedding[torch.as_tensor(list(ids), dtype=torch.long)].to(
            self.device, self.dtype
        )

    # -- ABC composition -------------------------------------------------
    def _compose_tokens(
        self,
        *,
        style_prompt: str,
        lyrics: str,
        seed: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        audio_budget: int,
        progress_callback=None,
        cancel_check=None,
    ) -> list[int]:
        if not self.abc_enabled:
            raise ValueError("This GroovaMusic checkpoint was not trained with ABC support")
        limit = int(max_tokens)
        if limit < 1 or limit > self.abc_max_tokens:
            raise ValueError(f"max_tokens must be between 1 and {self.abc_max_tokens}")
        if int(audio_budget) < 1:
            raise ValueError("audio_budget must be >= 1")
        if not (math.isfinite(float(temperature)) and temperature >= 0):
            raise ValueError("Invalid ABC temperature")
        if not (math.isfinite(float(top_p)) and 0 < top_p <= 1):
            raise ValueError("Invalid ABC top_p")
        ids = self.style_token_ids(style_prompt) + self.lyrics_token_ids(lyrics) + [
            int(self._special["abc_start"])
        ]
        if len(ids) + limit + 2 + int(audio_budget) > int(self.config.max_length):
            raise ValueError(
                "ABC + prompt + requested audio budget exceeds combined max_length"
            )

        resident = self._load_patchers([self.patcher, self.head_patcher], 512 << 20)
        net = self.patcher.model
        head = self.head_patcher.model
        lm = self.raw_config["lm"]
        dim = int(lm["dim"])
        vocab = int(lm["vocab"])
        text_vocab = int(lm["text_vocab"])
        abc_end = int(self._special["abc_end"])
        allowed = torch.arange(vocab, device=self.device) < text_vocab
        allowed[abc_end] = True
        generator = torch.Generator().manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
        draws = torch.rand(limit, generator=generator).to(self.device)
        report = progress_callback if progress_callback is not None else (lambda step, total: None)

        def run_compose(graphs: bool):
            capacity = math.ceil((len(ids) + limit) / 128) * 128
            cache = net.base.new_cache(1, capacity, self.device, self.dtype)
            table = rope_rotations(
                torch.arange(capacity, device=self.device),
                dim // int(lm["heads"]),
                float(lm["theta"]),
            )
            ones = torch.ones(dim, device=self.device, dtype=self.dtype)
            position = torch.full((1,), len(ids), device=self.device, dtype=torch.int64)
            lengths = torch.full((1,), len(ids) + 1, device=self.device, dtype=torch.int32)
            prompt = self.embed_ids(ids)[None]
            first_hidden = net.base.prefill(prompt, cache, table, ones)[:, -1]
            token_in = torch.zeros(1, dim, device=self.device, dtype=self.dtype)
            token_out = torch.zeros(1, device=self.device, dtype=torch.int64)
            # Number of tokens already sampled before the next sample. The graph
            # samples the second token onward with draws[count] and increments it.
            count = torch.ones(1, device=self.device, dtype=torch.int64)
            greedy = float(temperature) == 0.0
            temp = float(temperature)
            top_p_value = float(top_p)

            def sample_first(logits):
                logits = logits.masked_fill(~allowed, -torch.inf).clone()
                logits[abc_end] = -torch.inf
                if greedy:
                    return int(logits.argmax(-1).item())
                probs = (logits / temp).softmax(-1)
                sorted_probs, sorted_ids = probs.sort(descending=True)
                cumulative = sorted_probs.cumsum(-1)
                # The first sorted element always has cumulative - prob == 0,
                # which is <= top_p (validated positive); no index assignment needed.
                keep = cumulative - sorted_probs <= top_p_value
                kept_probs = sorted_probs.masked_fill(~keep, 0.0)
                total = kept_probs.sum()
                if float(total.item()) <= 0.0:
                    return int(sorted_ids[0].item())
                target = draws[0] * total
                index = torch.searchsorted(kept_probs.cumsum(-1), target).clamp_max(
                    vocab - 1
                )
                return int(sorted_ids[index].item())

            def token_step():
                hidden = net.base.step(
                    token_in,
                    cache,
                    table.index_select(1, position),
                    ones,
                    position,
                    lengths,
                )
                position.add_(1)
                lengths.add_(1)
                logits = head(hidden).float()[0]
                logits = logits.masked_fill(~allowed, -torch.inf)
                if greedy:
                    token_out.copy_(logits.argmax(-1, keepdim=True))
                else:
                    probs = (logits / temp).softmax(-1)
                    sorted_probs, sorted_ids = probs.sort(descending=True)
                    cumulative = sorted_probs.cumsum(-1)
                    keep = cumulative - sorted_probs <= top_p_value
                    kept_probs = sorted_probs.masked_fill(~keep, 0.0)
                    total = kept_probs.sum()
                    target = draws.index_select(0, count) * total
                    index = torch.searchsorted(kept_probs.cumsum(-1), target).clamp_max(
                        vocab - 1
                    )
                    token_out.copy_(sorted_ids.index_select(0, index))
                count.add_(1)

            tokens: list[int] = []
            truncated = False
            with _replay_frames(token_step, self.device, graphs) as run_step:
                if cancel_check is not None:
                    cancel_check()
                token = sample_first(head(first_hidden).float()[0])
                while True:
                    if cancel_check is not None:
                        cancel_check()
                    if token == abc_end:
                        break
                    tokens.append(token)
                    report(len(tokens) - 1, limit)
                    if len(tokens) >= limit:
                        truncated = True
                        break
                    token_in.copy_(self.embed_ids([token]))
                    run_step()
                    token = int(token_out.item())
            return tokens, truncated

        graphs = self._graphs_enabled(resident)
        try:
            tokens, truncated = run_compose(graphs)
        except _GraphCaptureError as exc:
            if not graphs:
                raise
            logger.warning(
                "GroovaMusic: ABC token CUDA graph failed (%s); falling back to eager execution", exc
            )
            self.use_cuda_graphs = False
            tokens, truncated = run_compose(False)
        if truncated:
            warnings.warn(
                f"ABC reached {limit} content tokens; forcing abc_end and continuing audio generation",
                RuntimeWarning,
                stacklevel=2,
            )
        self.last_abc_truncated = bool(truncated and tokens)
        return tokens

    def generate_abc(
        self,
        *,
        style_prompt,
        lyrics,
        seed=42,
        max_tokens=3000,
        temperature=0.8,
        top_p=0.95,
        audio_budget=2500,
        progress_callback=None,
    ) -> str:
        with self.run_lock, torch.inference_mode():
            started = time.perf_counter()
            logger.info("GroovaMusic: writing ABC score (max %d tokens)...", int(max_tokens))
            progress = _GenerationProgress(progress_callback)
            try:
                tokens = self._compose_tokens(
                    style_prompt=style_prompt or "",
                    lyrics=lyrics or "",
                    seed=int(seed),
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    audio_budget=int(audio_budget),
                    progress_callback=progress.callback("abc"),
                    cancel_check=self._cancel_check,
                )
                truncated = bool(getattr(self, "last_abc_truncated", False))
                progress.finish(
                    "abc", len(tokens),
                    f"{len(tokens)} tokens" + (" (limit)" if truncated else ""),
                )
            except Exception:
                progress.close()
                raise
            text = self.decode_abc_tokens(tokens)
            logger.info(
                "GroovaMusic: ABC generated in %.1fs (%d tokens, truncated=%s)",
                time.perf_counter() - started,
                len(tokens),
                truncated,
            )
            return text

    def _extend_abc_to_duration(self, abc_text: str, target_seconds: float, seed: int = 0) -> str:
        return extend_abc_to_duration(abc_text, target_seconds, seed=seed)

    # -- audio generation ------------------------------------------------
    def _cancel_check(self):
        try:
            import comfy.model_management as mm
            checker = getattr(mm, "throw_exception_if_processing_interrupted", None)
            if checker is not None:
                checker()
        except ImportError:
            pass

    def _generate_latent_cpu(self, state, max_frames, run, host_flags, min_frames, cancel_check, audio_report):
        """Drive the frame loop with one-frame-lagged stop-flag pipelining."""
        limit = int(max_frames)
        end = limit
        stopped = False
        pending = deque()

        def settle():
            nonlocal end, stopped
            index, event = pending.popleft()
            if event is not None:
                event.synchronize()
            if end == limit and index > min_frames and bool(int(host_flags[index].item())):
                end = index + 1
                stopped = True
            return end < limit or index + 1 >= limit

        for index in range(limit):
            if cancel_check is not None:
                cancel_check()
            audio_report(index, limit)
            run()
            host_flags[index].copy_(state.stops[0, index], non_blocking=True)
            event = torch.cuda.current_stream(self.device).record_event()
            pending.append((index, event))
            if len(pending) > 1:
                done = settle()
                if done and end < limit:
                    break
        while pending:
            done = settle()
        return end, stopped

    def _generate_song(
        self,
        *,
        style_prompt,
        lyrics,
        abc_text,
        cot,
        seed,
        min_len,
        max_len,
        steps,
        cfg_value,
        sampler,
        abc_max_tokens,
        abc_temperature,
        abc_top_p,
        use_cfg_zero_star,
        apg_switch_ratio,
        apg_eta=0.0,
        apg_momentum=-0.5,
        apg_norm_threshold=0.0,
        progress,
        on_stage,
        cancel_check,
    ):
        import comfy.model_management as mm

        abc_tokens: list[int] = []
        if abc_text and abc_text.strip():
            abc_tokens = self.explicit_abc_tokens(abc_text)
        elif cot:
            abc_tokens = self._compose_tokens(
                style_prompt=style_prompt or "",
                lyrics=lyrics or "",
                seed=int(seed),
                max_tokens=int(abc_max_tokens),
                temperature=float(abc_temperature),
                top_p=float(abc_top_p),
                audio_budget=int(max_len),
                progress_callback=progress.callback("abc"),
                cancel_check=cancel_check,
            )
            abc_text = self.decode_abc_tokens(abc_tokens)
        else:
            abc_text = ""

        ids = self.style_token_ids(style_prompt) + self.lyrics_token_ids(lyrics)
        if abc_text and abc_text.strip() and abc_tokens:
            ids += [int(self._special["abc_start"]), *abc_tokens, int(self._special["abc_end"])]
        ids.append(int(self._special["audio_start"]))

        room = int(self.config.max_length) - len(ids)
        if room <= 0:
            raise ValueError(
                f"Prompt + score + audio budget exceeds combined max_length ({self.config.max_length}). "
                "Shorten the style prompt, lyrics or ABC input."
            )
        if max_len > room:
            logger.warning(
                "GroovaMusic: max_len=%d exceeds the combined max_length budget; reducing to %d patches",
                int(max_len), room,
            )
            max_len = room
        if min_len >= max_len:
            min_len = max(0, max_len - 1)
        if max_len < 1:
            raise ValueError("No room left for audio generation after the prompt and score.")

        resident = self._load_for_generation(len(ids), int(max_len))
        net = self.patcher.model
        prompt_emb = self.embed_ids(ids)[None]
        c = self.raw_config
        noise_shape = (
            int(max_len),
            int(c["patch"]) * (1 + int(c["history"])),
            int(c["latent"]),
        )
        generator = torch.Generator().manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
        noise = torch.randn(noise_shape, generator=generator)[None].to(self.device)
        plan = build_plan(int(steps), sampler, apg_switch_ratio)
        graphs = self._graphs_enabled(resident)

        audio_report = progress.callback("audio")
        host_flags = torch.zeros(
            int(max_len), dtype=torch.int64,
            pin_memory=self.device.type == "cuda",
        )

        for attempt in range(2):
            state = _FrameState(
                net, prompt_emb, noise, plan, float(cfg_value), sampler,
                bool(use_cfg_zero_star), self.device, self.dtype,
            )
            try:
                with torch.inference_mode():
                    with _replay_frames(state.step, self.device, graphs) as run:
                        end, stopped = self._generate_latent_cpu(
                            state, int(max_len), run, host_flags, int(min_len),
                            cancel_check, audio_report,
                        )
                break
            except _GraphCaptureError as exc:
                if not graphs or attempt == 1:
                    raise
                logger.warning(
                    "GroovaMusic: whole-frame CUDA graph failed (%s); falling back to eager execution", exc
                )
                self.use_cuda_graphs = False
                graphs = False
                try:
                    mm.soft_empty_cache()
                except Exception:
                    pass

        latent = state.latents[0, :end].reshape(-1, int(c["latent"]))  # [T, 64] on device
        latent_progress = latent.T.unsqueeze(0)  # [1, 64, T]
        if on_stage is not None:
            on_stage("decode", latent_progress)

        # Only the decoder needs to stay resident while synthesising audio.
        self._load_patchers([self.decoder_patcher], 1536 << 20)
        decoder = self.decoder_patcher.model
        try:
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
        except Exception:
            free_bytes = _MIN_FREE_VRAM_FOR_LARGE_DECODE_WINDOW + 1
        core = 650 if free_bytes > _MIN_FREE_VRAM_FOR_LARGE_DECODE_WINDOW else 150
        with torch.inference_mode():
            wave = decoder.decode(latent, core=core, progress=None)
        waveform = wave.unsqueeze(0)  # [1, 2, samples]
        return waveform, abc_tokens, bool(stopped)

    def _generate_waveform(self, **kwargs):
        return self._generate_song(**kwargs)

    def generate_audio(self, **kwargs):
        return execute_generate_audio(self, **kwargs)


# ---------------------------------------------------------------------------
# Engine cache used by the INT8/unified loader node
# ---------------------------------------------------------------------------
_current_unified_engine: UnifiedGroovaEngine | None = None
_current_unified_key = None


def load_unified_engine_cached(model_name: str, use_cuda_graphs: bool = True):
    global _current_unified_engine, _current_unified_key

    model_path = resolve_unified_model_path(model_name)
    key = (model_path, bool(use_cuda_graphs), _file_signature(model_path))
    with _states_lock:
        if (
            _current_unified_engine is not None
            and _current_unified_key == key
            and not _current_unified_engine._closed
        ):
            return _current_unified_engine, True
        if _current_unified_engine is not None:
            logger.info("GroovaMusic: replacing previously loaded unified model")
            try:
                _current_unified_engine.close()
            except Exception:
                pass
            _current_unified_engine = None
            _current_unified_key = None
            import gc
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        config, metadata = read_unified_header(model_path)
        engine = UnifiedGroovaEngine(
            model_path, config, metadata, use_cuda_graphs=bool(use_cuda_graphs)
        )
        engine.model_name = model_name
        _current_unified_engine = engine
        _current_unified_key = key
        return engine, False


def resolve_unified_engine(model):
    if isinstance(model, UnifiedGroovaEngine):
        current = _current_unified_engine
        if current is model and model.model is not None and not model._closed:
            return model
        if model.model_name is not None:
            engine, _ = load_unified_engine_cached(model.model_name, model.use_cuda_graphs)
            return engine
        raise RuntimeError(
            "GroovaMusic model handle is no longer loaded; re-run the GroovaMusic Test loader node"
        )
    raise TypeError(f"Expected a GroovaMusic engine, received {type(model).__name__}")


def peek_unified_engine():
    return _current_unified_engine
