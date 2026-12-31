"""Single-worker paged KV decode. Prefill remains on the native Qwen path."""

import atexit
import copy
import importlib.util
import logging
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from transformers.utils import is_flash_attn_2_available

try:
    from flash_attn import flash_attn_with_kvcache
except (ImportError, OSError):
    flash_attn_with_kvcache = None

logger = logging.getLogger(__name__)
_PAGE_SIZE = 256
# Native FA2 uses a different reduction for the first 128 keys.
_NATIVE_PREFIX = 128
_INITIALIZE_LOCK = threading.Lock()
_INITIALIZED_DEVICE = None
_DISTRIBUTED_DIRECTORY = None


def shutdown():
    global _INITIALIZED_DEVICE, _DISTRIBUTED_DIRECTORY
    if _INITIALIZED_DEVICE is None:
        return
    from sglang.srt.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )

    destroy_model_parallel()
    destroy_distributed_environment()
    _INITIALIZED_DEVICE = None
    if _DISTRIBUTED_DIRECTORY is not None:
        _DISTRIBUTED_DIRECTORY.cleanup()
        _DISTRIBUTED_DIRECTORY = None


def check_environment():
    if importlib.util.find_spec("sglang") is None:
        raise RuntimeError(
            "Uncomment the optional SGLang packages in requirements.txt and install them "
            "or select --backend native."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("SGLang music inference requires a CUDA GPU")
    if flash_attn_with_kvcache is None or not is_flash_attn_2_available():
        raise RuntimeError(
            "SGLang requires FlashAttention 2. Install a flash-attn build matching "
            "your PyTorch and CUDA versions or select --backend native."
        )


def initialize(config, device):
    global _INITIALIZED_DEVICE, _DISTRIBUTED_DIRECTORY
    device = torch.device(device)
    with _INITIALIZE_LOCK, torch.cuda.device(device):
        if _INITIALIZED_DEVICE is not None:
            if _INITIALIZED_DEVICE != device:
                raise RuntimeError("Use one visible CUDA device per service worker")
            return
        if torch.distributed.is_initialized():
            raise RuntimeError("SGLang music worker requires its own distributed process")
        from sglang.srt.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
        )
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )

        directory = tempfile.TemporaryDirectory(prefix="music-sglang-")
        try:
            server_config = copy.deepcopy(config)
            server_config.architectures = ["Qwen2ForCausalLM"]
            server_config.save_pretrained(directory.name)
            # These settings only bootstrap SGLang. Groova runs its own FA2
            # attention and captures the decode graph below.
            args = ServerArgs(
                model_path=directory.name,
                attention_backend="triton",
                disable_cuda_graph=True,
                disable_piecewise_cuda_graph=True,
                device="cuda",
            )
            set_global_server_args_for_scheduler(args)
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=(Path(directory.name) / "rendezvous").as_uri(),
                local_rank=device.index,
                backend="nccl",
            )
            initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
        except Exception:
            directory.cleanup()
            raise
        _DISTRIBUTED_DIRECTORY = directory
        _INITIALIZED_DEVICE = device
        atexit.register(shutdown)


class MusicNorm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def forward(self, hidden, residual=None):
        if residual is None:
            return self.norm(hidden)
        residual = hidden + residual
        return self.norm(residual), residual


class MusicSilu(nn.Module):
    def forward(self, hidden):
        gate, up = hidden.chunk(2, -1)
        return torch.nn.functional.silu(gate) * up


class SplitQKVProjection(nn.Module):
    """Keep native QKV rounding while returning SGLang's packed output."""

    def __init__(self, attention):
        super().__init__()
        self.q_proj = attention.q_proj
        self.k_proj = attention.k_proj
        self.v_proj = attention.v_proj

    def forward(self, hidden):
        # A fused projection can round BF16 values differently and change ABC sampling.
        q = self.q_proj(hidden)
        k = self.k_proj(hidden)
        v = self.v_proj(hidden)
        return torch.cat((q, k, v), dim=-1), None


class MusicRotary(nn.Module):
    def __init__(self, rotary, heads, kv_heads, head_dim):
        super().__init__()
        self.rotary = rotary
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim

    def forward(self, positions, query, key):
        batch = query.shape[0]
        cosine, sine = self.rotary(query[:, None], positions[:, None])
        query = query.view(batch, self.heads, 1, self.head_dim)
        key = key.view(batch, self.kv_heads, 1, self.head_dim)
        query, key = apply_rotary_pos_emb(query, key, cosine, sine)
        return query.reshape(batch, -1), key.reshape(batch, -1)


class PagedAttention:
    def __init__(self, runtime):
        self.runtime = runtime

    def forward(self, query, key, value, layer, forward_batch, save_kv_cache=True, **kwargs):
        runtime = self.runtime
        batch = query.shape[0]
        head_dim = layer.qk_head_dim
        keys = runtime.pool.get_key_buffer(layer.layer_id).view(
            -1, _PAGE_SIZE, layer.tp_k_head_num, head_dim
        )
        values = runtime.pool.get_value_buffer(layer.layer_id).view(
            -1, _PAGE_SIZE, layer.tp_v_head_num, head_dim
        )
        output = flash_attn_with_kvcache(
            query.view(batch, 1, layer.tp_q_head_num, head_dim),
            keys,
            values,
            k=key.view(batch, 1, layer.tp_k_head_num, head_dim),
            v=value.view(batch, 1, layer.tp_v_head_num, head_dim),
            cache_seqlens=runtime.lengths,
            softmax_scale=layer.scaling,
            # Match native FA2's split-KV heuristic. Forcing one split changes
            # BF16 reductions and can alter both ABC sampling and audio feedback.
            causal=True,
            num_splits=0,
            block_table=runtime.page_table,
        )
        return output.reshape(batch, -1)


class SGLangQwen:
    def __init__(self, adapter, pool, offset):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.models.qwen2 import Qwen2DecoderLayer

        self.adapter = adapter
        self.model = adapter._model
        self.pool = pool
        self.offset = offset
        self.original_prefill = adapter.forward_with_cache
        self.original_step = adapter.generate_step
        self.original_clear = adapter.clear_cache
        self.graph = None
        self.host_length = 0
        self.layers = []
        config = self.model.config
        weight = self.model.layers[0].self_attn.k_proj.weight
        self.device = weight.device
        self.input = torch.zeros(1, config.hidden_size, device=weight.device, dtype=weight.dtype)
        self.lengths = torch.zeros(1, dtype=torch.int32, device=weight.device)
        self.page_table = torch.arange(
            1, pool.size // _PAGE_SIZE + 1, device=weight.device, dtype=torch.int32
        ).unsqueeze(0)
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(weight.dtype)
            for index, original in enumerate(self.model.layers):
                with torch.device(weight.device):
                    layer = Qwen2DecoderLayer(config, layer_id=offset + index)
                with torch.no_grad():
                    layer.self_attn.qkv_proj = SplitQKVProjection(original.self_attn)
                    layer.self_attn.o_proj.weight.copy_(original.self_attn.o_proj.weight)
                    layer.mlp.gate_up_proj.weight.copy_(
                        torch.cat((original.mlp.gate_proj.weight, original.mlp.up_proj.weight))
                    )
                    layer.mlp.down_proj.weight.copy_(original.mlp.down_proj.weight)
                layer.input_layernorm = MusicNorm(original.input_layernorm)
                layer.post_attention_layernorm = MusicNorm(original.post_attention_layernorm)
                layer.mlp.act_fn = MusicSilu()
                layer.self_attn.rotary_emb = MusicRotary(
                    self.model.rotary_emb,
                    config.num_attention_heads,
                    config.num_key_value_heads,
                    weight.shape[0] // config.num_key_value_heads,
                )
                self.layers.append(layer.eval())
        finally:
            torch.set_default_dtype(original_dtype)
        self.forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, attn_backend=PagedAttention(self)
        )

    def attach(self):
        self.adapter.forward_with_cache = self.prefill
        self.adapter.generate_step = self.decode
        self.adapter.clear_cache = self.clear_cache

    @torch.inference_mode()
    def clear_cache(self):
        self.original_clear()
        self.host_length = 0
        self.lengths.zero_()

    @torch.inference_mode()
    def prefill(self, inputs_embeds, is_causal=True):
        self.host_length = 0
        if inputs_embeds.ndim != 3 or inputs_embeds.shape[0] != 1:
            raise ValueError("Music service supports one request per worker, batch_size=1")
        length = inputs_embeds.shape[1]
        if not 0 < length < self.pool.size:
            raise ValueError(f"Prompt length {length} must be below KV capacity {self.pool.size}")
        hidden, cache = self.original_prefill(inputs_embeds, is_causal=is_causal)
        if length >= _NATIVE_PREFIX:
            self._copy_cache(cache, length)
        self.host_length = length
        return hidden, cache

    def _copy_cache(self, cache, length):
        if len(cache.layers) != len(self.layers):
            raise ValueError("Unexpected HF prefill cache layer count")
        slots = slice(_PAGE_SIZE, _PAGE_SIZE + length)
        for index, cached in enumerate(cache.layers, start=self.offset):
            if cached.keys.shape[-2] != length:
                raise ValueError("Unexpected HF prefill cache length")
            self.pool.get_key_buffer(index)[slots].copy_(cached.keys[0].transpose(0, 1))
            self.pool.get_value_buffer(index)[slots].copy_(cached.values[0].transpose(0, 1))
        self.lengths.fill_(length)

    def forward(self, input_embed):
        hidden = input_embed
        positions = self.lengths.long()
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, self.forward_batch, None)
            hidden = hidden + residual
        self.lengths.add_(1)
        return self.model.norm(hidden)

    def capture(self):
        saved_lengths = self.lengths.clone()
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.lengths.copy_(saved_lengths)
                    self.forward(self.input)
                self.lengths.copy_(saved_lengths)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            torch._C._cuda_clearCublasWorkspaces()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.forward(self.input)
            torch.cuda.synchronize(self.device)
            torch._C._cuda_clearCublasWorkspaces()
            self.graph, self.output = graph, output
        finally:
            torch.cuda.current_stream(self.device).wait_stream(stream)
            self.lengths.copy_(saved_lengths)

    @torch.inference_mode()
    def decode(self, input_embed):
        if not self.host_length or self.adapter._cache is None:
            raise RuntimeError("Call forward_with_cache before SGLang decode")
        if input_embed.shape != self.input.shape:
            raise ValueError(f"Expected decode shape {tuple(self.input.shape)}")
        if input_embed.device != self.input.device or input_embed.dtype != self.input.dtype:
            raise ValueError("Decode embedding device/dtype must match model weights")
        if self.host_length >= self.pool.size:
            raise ValueError(f"SGLang KV capacity {self.pool.size} exhausted")
        if self.host_length < _NATIVE_PREFIX:
            output = self.original_step(input_embed)
            self.host_length += 1
            # HF owns the live cache until the first multi-block step.
            if self.host_length == _NATIVE_PREFIX:
                self._copy_cache(self.adapter._cache, self.host_length)
            return output
        with torch.cuda.device(self.device):
            self.input.copy_(input_embed)
            if self.graph is None:
                self.capture()
            self.graph.replay()
            output = self.output.clone()
        self.host_length += 1
        return output


def install(model):
    if hasattr(model, "_sglang_runtimes"):
        return model
    adapters = [model.base_lm, model.residual_lm]
    weight = adapters[0]._model.layers[0].self_attn.k_proj.weight
    if weight.device.type != "cuda" or weight.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("SGLang music decode requires CUDA bf16/fp16 model weights")
    config = adapters[0]._model.config
    head_dim = weight.shape[0] // config.num_key_value_heads
    for adapter in adapters:
        current = adapter._model
        current_weight = current.layers[0].self_attn.k_proj.weight
        if current.config.model_type != "qwen2":
            raise ValueError("This SGLang adapter supports Qwen2.5 checkpoints only")
        if (
            current.config.num_key_value_heads != config.num_key_value_heads
            or current_weight.shape[0] != weight.shape[0]
            or current_weight.device != weight.device
            or current_weight.dtype != weight.dtype
        ):
            raise ValueError("Base and residual LM must share KV head layout, dtype and device")
    pages = (model.config.max_length + _PAGE_SIZE - 1) // _PAGE_SIZE
    capacity = pages * _PAGE_SIZE
    initialize(config, weight.device)
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    layer_count = sum(len(adapter._model.layers) for adapter in adapters)
    with torch.cuda.device(weight.device):
        pool = MHATokenToKVPool(
            size=capacity,
            page_size=_PAGE_SIZE,
            dtype=weight.dtype,
            head_num=config.num_key_value_heads,
            head_dim=head_dim,
            layer_num=layer_count,
            device=str(weight.device),
            enable_memory_saver=False,
        )
        runtimes = []
        offset = 0
        for adapter in adapters:
            runtimes.append(SGLangQwen(adapter, pool, offset))
            offset += len(adapter._model.layers)
        for runtime in runtimes:
            runtime.attach()
    model._sglang_runtimes = runtimes
    logger.info("SGLang FA2 decode with CUDA Graph: layers=%s capacity=%s", layer_count, capacity)
    return model
