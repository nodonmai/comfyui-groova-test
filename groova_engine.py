# Original portions: MIT (see LICENSE-MIT).
# Unified/INT8 integration additions: GPL-3.0-only as part of the combined pack
# (see LICENSE and NOTICE).

"""GroovaMusic engine: model discovery, loading, caching and generation helpers.

This module is deliberately self-contained inside the custom node folder. It only
uses packages that ship with a current ComfyUI install (torch, transformers,
tokenizers, safetensors, einops, pydantic, numpy).
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import threading
import time
import warnings
from pathlib import Path

import torch

logger = logging.getLogger("GroovaMusic")

GROOVA_SPECIAL_TOKEN_LIMIT = 151643
VAE_CONFIG_NAME = "bigvgan_v2_48khz_25hz_base_vae64.json"

_states_lock = threading.RLock()
_current_engine: "GroovaEngine | None" = None
_current_key: tuple | None = None

# Inductor CUDA graphs ("reduce-overhead") rely on pool introspection that is
# incompatible with ComfyUI's cudaMallocAsync allocator.  Compile without
# CUDA graphs instead, and fall back to eager execution if compilation fails.
_COMPILE_MODE = "max-autotune-no-cudagraphs"


class _CompiledModule(torch.nn.Module):
    """Wrapper around a module that compiles it and transparently falls back to eager."""

    def __init__(self, original, label: str = "module", dynamic: bool = False, mode: str | None = None):
        super().__init__()
        self.original = original
        self.label = label
        self.compiled = None
        self._compile_failed = False
        try:
            # Do not mutate global torch._dynamo settings here: other ComfyUI models
            # are compiled in the same process and must keep their default config.
            kwargs = {"mode": mode or _COMPILE_MODE}
            if dynamic:
                kwargs["dynamic"] = True
            self.compiled = torch.compile(original, **kwargs)
        except Exception as exc:
            logger.warning("GroovaMusic: torch.compile unavailable for %s (%s); using eager", label, exc)
            self._compile_failed = True

    def forward(self, *args, **kwargs):
        if self.compiled is not None and not self._compile_failed:
            try:
                return self.compiled(*args, **kwargs)
            except Exception as exc:
                logger.warning("GroovaMusic: compiled %s failed (%s); falling back to eager", self.label, exc)
                self._compile_failed = True
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        return self.original(*args, **kwargs)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.original, name)


class _CompiledCallable:
    """Wrapper around a callable/method that compiles it and falls back to eager."""

    def __init__(self, original, label: str = "callable", dynamic: bool = False, mode: str | None = None):
        self.original = original
        self.label = label
        self.compiled = None
        self._compile_failed = False
        try:
            kwargs = {"mode": mode or _COMPILE_MODE}
            if dynamic:
                kwargs["dynamic"] = True
            self.compiled = torch.compile(original, **kwargs)
        except Exception as exc:
            logger.warning("GroovaMusic: torch.compile unavailable for %s (%s); using eager", label, exc)
            self._compile_failed = True

    def __call__(self, *args, **kwargs):
        if self.compiled is not None and not self._compile_failed:
            try:
                return self.compiled(*args, **kwargs)
            except Exception as exc:
                logger.warning("GroovaMusic: compiled %s failed (%s); falling back to eager", self.label, exc)
                self._compile_failed = True
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        return self.original(*args, **kwargs)


# ---------------------------------------------------------------------------
# ComfyUI helpers (kept optional so the engine can be imported in tests)
# ---------------------------------------------------------------------------
def _comfy_model_management():
    try:
        import comfy.model_management as mm
        return mm
    except Exception:
        return None


def _folder_paths():
    try:
        import folder_paths
        return folder_paths
    except Exception:
        return None


def get_device() -> torch.device:
    mm = _comfy_model_management()
    if mm is not None:
        try:
            return torch.device(mm.get_torch_device())
        except Exception:
            pass
    return torch.device("cuda", torch.cuda.current_device())


def _matches_groova_model(path: str) -> bool:
    directory = os.path.dirname(path)
    cfg_path = os.path.join(directory, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if not os.path.isfile(os.path.join(directory, name)):
            return False
    try:
        with open(cfg_path, "r", encoding="utf-8") as handle:
            cfg = json.load(handle)
    except Exception:
        return False
    return isinstance(cfg, dict) and "lm_config" in cfg and "patch_size" in cfg and "feat_dim" in cfg


def _matches_msvae(path: str) -> bool:
    return os.path.isfile(os.path.join(os.path.dirname(path), VAE_CONFIG_NAME))


# GroovaMusic has its own separate VAE, so ComfyUI users commonly place the
# checkpoint in models/diffusion_models (which also covers the legacy models/unet
# folder).  We accept both that and models/checkpoints.
MODEL_FOLDERS = ("checkpoints", "diffusion_models")


def _list_all_in_folder(folder: str) -> list[str]:
    fp = _folder_paths()
    if fp is None:
        return []
    try:
        return list(fp.get_filename_list(folder))
    except Exception:
        return []


def list_groova_models(folders: tuple[str, ...] = MODEL_FOLDERS) -> list[str]:
    """List every file in ComfyUI's checkpoints and diffusion_models folders (like the native loaders).

    The files are not pre-filtered to GroovaMusic-compatible checkpoints; selection is
    validated when the loader node runs, so users can pick any file and get a clear
    error if it is the wrong kind of model.
    """
    fp = _folder_paths()
    result = []
    seen_paths = set()
    used_names = set()
    for folder in folders:
        for name in _list_all_in_folder(folder):
            if fp is not None:
                try:
                    full = fp.get_full_path(folder, name)
                except Exception:
                    full = None
                if full:
                    real = os.path.normcase(os.path.realpath(full))
                    if real in seen_paths:
                        continue
                    seen_paths.add(real)
            option = name
            if option in used_names:
                # Same relative name exists in more than one model folder; keep both selectable.
                option = f"{name} [{folder}]"
            used_names.add(option)
            result.append(option)
    return sorted(result, key=str.lower)


def list_groova_vaes(folder: str = "vae") -> list[str]:
    """List every file in ComfyUI's vae folder; validity is checked when the loader runs."""
    return sorted(_list_all_in_folder(folder), key=str.lower)


def is_groova_model_option(name: str) -> bool:
    try:
        resolve_model_path(name)
        return True
    except Exception:
        return False


def is_groova_vae_option(name: str) -> bool:
    try:
        resolve_vae_path(name)
        return True
    except Exception:
        return False


def resolve_model_path(model_name: str) -> str:
    fp = _folder_paths()
    if fp is None:
        raise RuntimeError("ComfyUI folder_paths is not available")
    raw_name = str(model_name)
    explicit_folder = None
    for folder in MODEL_FOLDERS:
        suffix = f" [{folder}]"
        if raw_name.endswith(suffix):
            explicit_folder = folder
            raw_name = raw_name[: -len(suffix)]
            break
    folders = (explicit_folder,) if explicit_folder else MODEL_FOLDERS
    found_file = False
    for folder in folders:
        try:
            path = fp.get_full_path(folder, raw_name)
        except Exception:
            path = None
        if not path or not os.path.isfile(path):
            continue
        found_file = True
        if _matches_groova_model(path):
            return path
    if found_file:
        raise ValueError(
            f"{model_name!r} is not a recognised GroovaMusic checkpoint. Place the Hugging Face "
            "inclusionAI/GroovaMusic 'groova' folder inside ComfyUI/models/checkpoints/ or "
            "ComfyUI/models/diffusion_models/ (for example "
            "models/diffusion_models/GroovaMusic/groova/model.safetensors with config.json, tokenizer.json "
            "and tokenizer_config.json next to it)."
        )
    raise FileNotFoundError(
        f"GroovaMusic checkpoint not found: {model_name!r}. Place the Hugging Face inclusionAI/GroovaMusic "
        "'groova' folder under ComfyUI/models/checkpoints/ or ComfyUI/models/diffusion_models/ "
        "(model.safetensors with config.json, tokenizer.json and tokenizer_config.json next to it)."
    )


def fingerprint_selection(model_name: str, vae_name: str):
    """File signatures for the loader IS_CHANGED logic; tolerates unresolved selections."""
    signature = []
    for resolver, name in ((resolve_model_path, model_name), (resolve_vae_path, vae_name)):
        try:
            path = resolver(name)
            st = os.stat(path)
            signature.append((st.st_size, st.st_mtime_ns))
        except Exception:
            signature.append((0, 0))
    return tuple(signature)


def resolve_vae_path(vae_name: str) -> str:
    fp = _folder_paths()
    if fp is None:
        raise RuntimeError("ComfyUI folder_paths is not available")
    path = fp.get_full_path("vae", vae_name)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(
            f"GroovaMusic VAE not found: {vae_name!r}. Expected the GroovaMusic msvae folder "
            f"({VAE_CONFIG_NAME} + model.safetensors) under models/vae/."
        )
    if not _matches_msvae(path):
        raise ValueError(
            f"{vae_name!r} is not a recognised GroovaMusic MSVAE decoder. Place the Hugging Face "
            "inclusionAI/GroovaMusic 'msvae' folder under models/vae/ (for example "
            f"models/vae/GroovaMusic/msvae/model.safetensors with {VAE_CONFIG_NAME} next to it)."
        )
    return path


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------
def safetensors_target_bytes(path: str, target_dtype: torch.dtype) -> int:
    """Estimate in-memory parameter bytes when loading a safetensors file at target_dtype."""
    try:
        with open(path, "rb") as handle:
            header_len = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(header_len).decode("utf-8"))
        item_size = torch.empty((), dtype=target_dtype).element_size()
        total = 0
        for key, value in header.items():
            if key == "__metadata__":
                continue
            dtype = value.get("dtype", "")
            shape = value.get("shape", [])
            if not dtype.startswith(("F", "BF", "I", "U", "C")):
                continue
            numel = 1
            for dim in shape:
                numel *= int(dim)
            total += numel * item_size
        return total
    except Exception:
        return os.path.getsize(path)


def kv_cache_bytes(config) -> int:
    head_dim = config.lm_config.head_dim or (config.lm_config.hidden_size // config.lm_config.num_attention_heads)
    layers = config.lm_config.num_hidden_layers + config.residual_lm_num_layers
    dtype_bytes = 2  # bf16 / fp16
    return layers * 2 * config.lm_config.num_key_value_heads * head_dim * int(config.max_length) * dtype_bytes


def _log_vram(prefix: str):
    try:
        free, total = torch.cuda.mem_get_info()
        rgb = torch.cuda.memory_reserved() / (1024 ** 3)
        logger.info("%s VRAM free=%.2f GiB total=%.2f GiB torch_reserved=%.2f GiB", prefix, free / (1024 ** 3), total / (1024 ** 3), rgb)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Progress reporting (ComfyUI UI progress bar + console tqdm bar)
# ---------------------------------------------------------------------------
class _ConsoleBar:
    """tqdm bar printed to the ComfyUI console/terminal."""

    def __init__(self, stage: str, total: int):
        self.bar = None
        self.stage = stage
        self.total = max(1, int(total))
        self.unit = "tok" if stage == "abc" else "patch"
        self.desc = "GroovaMusic ABC" if stage == "abc" else "GroovaMusic Song"
        try:
            from tqdm import tqdm
            self.bar = tqdm(
                total=self.total,
                desc=self.desc,
                unit=self.unit,
                dynamic_ncols=True,
                leave=True,
                ascii=True,
                mininterval=0.5,
                smoothing=0.05,
            )
        except Exception:
            self.bar = None

    def update(self, value: int, postfix: str | None = None):
        if self.bar is None:
            return
        try:
            if postfix is not None:
                self.bar.set_postfix_str(postfix, refresh=False)
            value = max(0, min(int(value), self.total))
            delta = value - int(self.bar.n)
            if delta > 0:
                self.bar.update(delta)
        except Exception:
            pass

    def finish(self, value: int, postfix: str | None = None):
        if self.bar is None:
            return
        try:
            value = max(0, int(value))
            if postfix is not None:
                self.bar.set_postfix_str(postfix, refresh=False)
            if value != int(self.bar.n):
                delta = value - int(self.bar.n)
                if delta > 0:
                    self.bar.update(delta)
                else:
                    self.bar.n = value
            # If generation stopped before the upper bound, close a complete-looking bar
            # at the achieved value instead of leaving a misleading ETA on screen.
            if value < self.total:
                self.bar.total = max(value, 1)
            self.bar.refresh()
            self.bar.close()
        except Exception:
            pass
        self.bar = None


class _GenerationProgress:
    """Routes model progress callbacks to the ComfyUI UI progress bar and a console tqdm bar."""

    def __init__(self, progress_callback=None):
        self._external = progress_callback
        self._ui_bar = None
        self._ui_total = None
        self._console: _ConsoleBar | None = None
        self._console_stage: str | None = None

    def callback(self, stage: str):
        def _cb(step, total):
            self._update(stage, step, total)
        return _cb

    def _update(self, stage: str, step: int, total: int):
        step = int(step)
        total = max(1, int(total))
        if self._external is not None:
            try:
                self._external(step, total)
            except Exception:
                pass
        if self._ui_bar is None or self._ui_total != total:
            try:
                import comfy.utils
                self._ui_bar = comfy.utils.ProgressBar(total)
                self._ui_total = total
            except Exception:
                self._ui_bar = None
        if self._ui_bar is not None:
            try:
                self._ui_bar.update_absolute(min(step + 1, total), total)
            except Exception:
                pass
        if self._console is None or self._console_stage != stage or self._console.total != total:
            if self._console is not None:
                self._console.finish(self._console.bar.n if self._console.bar is not None else 0)
            self._console = _ConsoleBar(stage, total)
            self._console_stage = stage
        if self._console is not None:
            postfix = f"audio={(step + 1) * 0.16:.1f}s" if stage == "audio" else None
            self._console.update(step + 1, postfix)

    def finish(self, stage: str, value: int, postfix: str | None = None):
        if self._console is not None and self._console_stage == stage:
            self._console.finish(value, postfix)
            self._console = None
            self._console_stage = None

    def close(self):
        if self._console is not None:
            self._console.finish(self._console.bar.n if self._console.bar is not None else 0)
            self._console = None
            self._console_stage = None


# ---------------------------------------------------------------------------
# ComfyUI memory-manager adapter
# ---------------------------------------------------------------------------
class _GroovaPatcherShim:
    """Minimal ModelPatcher-like facade so ComfyUI's free_memory can evict our model."""

    def __init__(self, engine):
        self.engine = engine
        self.model = engine.model
        self.clone_base_uuid = f"groova-music-{id(engine)}"

    def is_dynamic(self):
        return False

    def is_clone(self, other):
        return other is self


class _GroovaLoadedModel:
    """Entry placed in comfy.model_management.current_loaded_models.

    ComfyUI calls model_unload() on it when another model needs VRAM, which moves
    the GroovaMusic weights to CPU; our next generation moves them back to GPU.
    """

    def __init__(self, engine):
        self.engine = engine
        self.model = _GroovaPatcherShim(engine)
        self.device = engine.device
        self.currently_used = True

    def is_dead(self):
        return False

    def real_model(self):
        return self.engine.model

    def model_memory(self):
        return int(getattr(self.engine, "footprint_bytes", 0))

    def model_loaded_memory(self):
        return self.model_memory() if self.engine.on_device else 0

    def model_offloaded_memory(self):
        return self.model_memory() if self.engine.on_device else 0

    def model_loaded_ram_size(self):
        return 0 if self.engine.on_device else self.model_memory()

    def model_memory_required(self, device):
        return 0 if self.engine.on_device else self.model_memory()

    def model_use_more_vram(self, extra_memory, force_patch_weights=False):
        return 0

    def model_unload(self, memory_to_free=None, unpatch_weights=True):
        return self.engine.offload_from_memory_manager()

    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return id(self)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class GroovaEngine:
    """One loaded GroovaMusic Producer model + MSVAE decoder."""

    def __init__(self, model, tokenizer, config, special_token_ids, model_path: str, vae_path: str, device: torch.device, compile_flow: bool = False):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.special_token_ids = special_token_ids
        self.model_path = model_path
        self.vae_path = vae_path
        self.device = device
        self.compile_flow = bool(compile_flow)
        self.model_name: str | None = None
        self.vae_name: str | None = None
        self.run_lock = threading.RLock()
        self.on_device = True
        self._mm_entry = None
        self.footprint_bytes = 0

    # -- loading ---------------------------------------------------------
    @classmethod
    def load(cls, model_path: str, vae_path: str, device: torch.device | None = None, compile_flow: bool = False) -> "GroovaEngine":
        from groova.config import GroovaConfig
        from groova.model.groova import GroovaModel
        from groova.codec.decoder import MsvaeDecoder
        from tokenizers import Tokenizer
        from safetensors import safe_open

        model_file = Path(model_path)
        model_dir = model_file.parent
        vae_dir = Path(vae_path).parent
        device = torch.device(device) if device is not None else get_device()
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("GroovaMusic requires a CUDA GPU (the model is not supported on CPU).")

        config = GroovaConfig.model_validate_json((model_dir / "config.json").read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tokenizer_config = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        special_token_ids = tokenizer_config["groova_special_tokens"]
        if config.abc_enabled and (not special_token_ids.get("abc_start_token") or not special_token_ids.get("abc_end_token")):
            raise ValueError("Checkpoint enables ABC but tokenizer_config.json lacks ABC boundary tokens")

        dtype = getattr(torch, config.dtype)
        dtype_bytes = torch.empty((), dtype=dtype).element_size()
        weights_bytes = safetensors_target_bytes(str(model_file), dtype)
        vae_bytes = safetensors_target_bytes(str(vae_path), torch.float32)
        kv_bytes = kv_cache_bytes(config)
        # Headroom for activations, allocator fragmentation, compiled graph workspaces.
        reserve = int((2.5 if compile_flow else 1.5) * 1024 ** 3)
        required = weights_bytes + vae_bytes + kv_bytes + reserve

        mm = _comfy_model_management()
        if mm is not None:
            try:
                mm.free_memory(required, device)
                mm.soft_empty_cache()
            except Exception as exc:
                logger.warning("GroovaMusic: could not ask ComfyUI to free memory up front: %s", exc)
        gc.collect()
        torch.cuda.empty_cache()
        _log_vram("GroovaMusic: before load")

        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        except Exception:
            free_bytes, total_bytes = 0, 0
        minimum = weights_bytes + vae_bytes + kv_bytes
        if free_bytes and free_bytes < minimum:
            raise RuntimeError(
                "Not enough free VRAM to load GroovaMusic: "
                f"need about {minimum / 1024 ** 3:.2f} GiB, only {free_bytes / 1024 ** 3:.2f} GiB free "
                f"of {total_bytes / 1024 ** 3:.2f} GiB. Other ComfyUI models are unloaded automatically; "
                "close GPU-heavy applications or reduce other GPU usage and try again."
            )

        started = time.perf_counter()
        with torch.inference_mode(False), torch.no_grad():
            # MSVAE decoder is loaded in fp32, then rounded through bf16 to preserve
            # the exact output of the reference implementation.
            msvae = MsvaeDecoder(vae_dir, device)
            msvae.to(dtype).to(torch.float32)

            previous_dtype = torch.get_default_dtype()
            torch.set_default_dtype(dtype)
            try:
                model = GroovaModel(config, tokenizer, msvae=None, special_token_ids=special_token_ids, device=device)
            finally:
                torch.set_default_dtype(previous_dtype)
            model.to(dtype=dtype)

            state = model.state_dict()
            seen = set()
            with safe_open(str(model_file), framework="pt", device="cpu") as weights:
                file_keys = set(weights.keys())
                expected = set(state.keys())
                missing = sorted(expected - file_keys)
                unexpected = sorted(file_keys - expected)
                if missing or unexpected:
                    raise ValueError(
                        "GroovaMusic checkpoint does not match its config.json: "
                        f"missing={missing[:8]} unexpected={unexpected[:8]}"
                    )
                for key in file_keys:
                    tensor = weights.get_tensor(key)
                    target = state[key]
                    if tuple(target.shape) != tuple(tensor.shape):
                        raise ValueError(
                            f"Shape mismatch for {key}: checkpoint {tuple(tensor.shape)} vs model {tuple(target.shape)}"
                        )
                    target.copy_(tensor.to(dtype=target.dtype))
                    seen.add(key)
                    del tensor
            del state

            model.msvae = msvae
            model.to(device=device).eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)

        model.last_abc_tokens = []
        model.last_abc_truncated = False
        engine = cls(model, tokenizer, config, special_token_ids, str(model_file), str(vae_path), device, compile_flow=compile_flow)
        try:
            param_buffers = sum(p.numel() * p.element_size() for p in model.parameters())
            param_buffers += sum(b.numel() * b.element_size() for b in model.buffers())
            engine.footprint_bytes = int(param_buffers + kv_bytes)
        except Exception:
            engine.footprint_bytes = int(weights_bytes + vae_bytes + kv_bytes)
        if compile_flow:
            engine._enable_compile()
        torch.cuda.empty_cache()
        engine._register_with_memory_manager()
        _log_vram(f"GroovaMusic: loaded in {time.perf_counter() - started:.1f}s")
        return engine

    def _enable_compile(self):
        try:
            # FlowHead benefits most from max-autotune; the encoder and the dynamic
            # KV-cache decode steps use the cheaper default mode so the one-time
            # compilation stays short (all results are cached on disk by inductor).
            self.model.feat_decoder.estimator = _CompiledModule(
                self.model.feat_decoder.estimator, "FlowHead", mode=_COMPILE_MODE
            )
            self.model.feat_encoder = _CompiledModule(
                self.model.feat_encoder, "AudioFeatureEncoder", mode="default"
            )
            self.model.base_lm.generate_step = _CompiledCallable(
                self.model.base_lm.generate_step, "base_lm.generate_step", dynamic=True, mode="default"
            )
            self.model.residual_lm.generate_step = _CompiledCallable(
                self.model.residual_lm.generate_step, "residual_lm.generate_step", dynamic=True, mode="default"
            )
            self.model.feat_decoder.use_cuda_graph = True
            logger.info(
                "GroovaMusic: optimisations enabled (FlowHead compile=%s + manual CUDA graph, encoder/LM decode compile=default)",
                _COMPILE_MODE,
            )
        except Exception as exc:
            logger.warning("GroovaMusic: torch.compile unavailable (%s); continuing eagerly", exc)

    # -- cache / ComfyUI memory-manager support ---------------------------
    def _clear_flow_graphs(self):
        try:
            cache = getattr(self.model.feat_decoder, "_graph_cache", None)
            if isinstance(cache, dict):
                cache.clear()
        except Exception:
            pass

    def _register_with_memory_manager(self):
        mm = _comfy_model_management()
        if mm is None:
            return
        try:
            loaded = getattr(mm, "current_loaded_models", None)
            if loaded is None:
                return
            entry = self._mm_entry
            if entry is not None and any(x is entry for x in loaded):
                entry.currently_used = True
                return
            entry = _GroovaLoadedModel(self)
            loaded.insert(0, entry)
            self._mm_entry = entry
        except Exception as exc:
            logger.debug("GroovaMusic: could not register with ComfyUI memory manager: %s", exc)

    def _unregister_from_memory_manager(self):
        entry = self._mm_entry
        self._mm_entry = None
        if entry is None:
            return
        mm = _comfy_model_management()
        if mm is None:
            return
        try:
            loaded = getattr(mm, "current_loaded_models", None)
            if loaded is not None:
                for index, item in enumerate(loaded):
                    if item is entry:
                        del loaded[index]
                        break
        except Exception:
            pass

    def offload_from_memory_manager(self):
        """Called by comfy.model_management.free_memory when other models need VRAM."""
        self._mm_entry = None
        if not self.on_device:
            return True
        logger.info("GroovaMusic: offloading model to CPU to free VRAM for other models")
        self._clear_flow_graphs()
        self.on_device = False
        try:
            self.model.to("cpu")
        except Exception as exc:
            logger.warning("GroovaMusic: memory-manager offload failed: %s", exc)
            self.on_device = True
            return False
        return True

    def ensure_ready(self):
        """Make sure the model is on its CUDA device and tracked by ComfyUI's memory manager."""
        mm = _comfy_model_management()
        if not self.on_device:
            required = int(getattr(self, "footprint_bytes", 0) + 1024 ** 3)
            if mm is not None:
                try:
                    mm.free_memory(required, self.device)
                    mm.soft_empty_cache()
                except Exception as exc:
                    logger.warning("GroovaMusic: could not free VRAM before reloading: %s", exc)
            self.model.to(self.device)
            self.on_device = True
            self._register_with_memory_manager()
            _log_vram("GroovaMusic: reloaded model onto GPU")
        else:
            self._register_with_memory_manager()

    def offload_to_cpu(self):
        """Move model weights to CPU and release CUDA cache (used when replacing an engine)."""
        self._unregister_from_memory_manager()
        if self.model is None:
            return
        if self.on_device:
            self._clear_flow_graphs()
            try:
                self.model.to("cpu")
                self.on_device = False
            except Exception as exc:
                logger.warning("GroovaMusic: offload failed: %s", exc)
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def close(self):
        self.offload_to_cpu()
        self.model = None

    # -- generation ------------------------------------------------------
    def _cancel_check(self):
        try:
            import comfy.model_management as mm
            checker = getattr(mm, "throw_exception_if_processing_interrupted", None)
            if checker is not None:
                checker()
        except ImportError:
            pass

    def _extend_abc_to_duration(self, abc_text: str, target_seconds: float, seed: int = 0) -> str:
        """Extend a short ABC score to the requested duration by repeating sections."""
        try:
            import abc_plan
        except Exception as exc:
            logger.warning("GroovaMusic: ABC plan utilities unavailable (%s); using ABC unchanged", exc)
            return abc_text
        try:
            score = abc_plan.parse_abc(abc_text)
            current = float(abc_plan.compute_sections_duration(score.sections, score.bpm))
            if not score.sections or current <= 0.0:
                logger.warning("GroovaMusic: could not determine the ABC plan duration; using ABC unchanged")
                return abc_text
            if current >= target_seconds - 0.5:
                logger.info("GroovaMusic: ABC plan covers %.2f s (requested %.2f s)", current, target_seconds)
                return abc_text
            bucket = abc_plan.build_song_bucket([score])
            sections = None
            extended_seconds = 0.0
            extension_target = float(target_seconds)
            # Aim for a plan that covers the full target (a plan ending early lets the
            # model's stop predictor fire before the target and the forced tail drifts).
            for _attempt in range(4):
                sections = abc_plan.extend_sections_to_duration(
                    score.sections,
                    extension_target,
                    score.bpm,
                    bucket,
                    "off",
                    0,
                    int(seed) & 0x7FFFFFFF,
                    allow_trim=True,
                )
                extended_seconds = float(abc_plan.compute_sections_duration(sections, score.bpm))
                if extended_seconds >= target_seconds - 0.05:
                    break
                extension_target += 1.5

            # Outro alignment: keep the original intro/sections and the complete outro,
            # but trim measures from the sections added by the extension so the plan
            # lands as close as possible at (or just above) the target duration.
            try:
                original_has_outro = bool(len(score.sections) >= 2 and "outro" in score.sections[-1].label.lower())
                original_non_outro = len(score.sections) - (1 if original_has_outro else 0)
                held_outro = bool(len(sections) >= 2 and "outro" in sections[-1].label.lower())
                added_end = len(sections) - (1 if held_outro else 0)
                trimmed = False
                while True:
                    total_now = float(abc_plan.compute_sections_duration(sections, score.bpm))
                    if total_now <= target_seconds + 0.05:
                        break
                    removed_any = False
                    for idx in range(added_end - 1, original_non_outro - 1, -1):
                        sec = sections[idx]
                        if not sec.measures:
                            continue
                        last_measure = sec.measures.pop()
                        new_total = float(abc_plan.compute_sections_duration(sections, score.bpm))
                        if new_total >= target_seconds - 0.05 and abs(new_total - target_seconds) < abs(total_now - target_seconds):
                            trimmed = True
                            removed_any = True
                            if not sec.measures:
                                sections.pop(idx)
                                added_end -= 1
                            break
                        sec.measures.append(last_measure)
                    if not removed_any:
                        break
                if trimmed:
                    try:
                        abc_plan._clear_boundary_ties(sections)
                    except Exception:
                        pass
                    extended_seconds = float(abc_plan.compute_sections_duration(sections, score.bpm))
            except Exception as exc:
                logger.debug("GroovaMusic: ABC outro alignment skipped: %s", exc)

            extended_abc = abc_plan.serialize_score(
                sections,
                tune_index=score.tune_index,
                title=score.title,
                unit_denom=score.unit_denom,
                bpm=score.bpm,
            )
            logger.info(
                "GroovaMusic: ABC plan was %.2f s for a %.2f s target; extended to %.2f s",
                current, target_seconds, extended_seconds,
            )
            return extended_abc
        except Exception as exc:
            logger.warning("GroovaMusic: could not extend the ABC plan (%s); using ABC unchanged", exc)
            return abc_text

    def _decode_abc(self, tokens) -> str:
        tokens = [int(t) for t in tokens]
        if not tokens:
            return ""
        try:
            return self.tokenizer.decode(tokens, skip_special_tokens=False)
        except Exception:
            return ""

    def _lyrics_ids(self, lyrics: str) -> list[int]:
        model = self.model
        ids = model.text_tokenizer.encode(lyrics).ids
        if not ids or ids[0] != model.lyrics_start_token:
            ids = [model.lyrics_start_token] + list(ids)
        if ids[-1] != model.lyrics_end_token:
            ids = list(ids) + [model.lyrics_end_token]
        return ids

    def generate_abc(
        self,
        *,
        style_prompt: str,
        lyrics: str,
        seed: int = 42,
        max_tokens: int = 3000,
        temperature: float = 0.8,
        top_p: float = 0.95,
        audio_budget: int = 2500,
        progress_callback=None,
    ) -> str:
        with self.run_lock, torch.inference_mode():
            self.ensure_ready()
            cfg = self.config
            if not cfg.abc_enabled:
                raise ValueError("This GroovaMusic checkpoint was not trained with ABC support")
            limit = int(max_tokens)
            if limit < 1 or limit > int(cfg.abc_max_tokens):
                raise ValueError(f"max_tokens must be between 1 and {cfg.abc_max_tokens}")
            if int(audio_budget) < 1:
                raise ValueError("audio_budget must be >= 1")
            torch.manual_seed(int(seed))
            lyrics_ids = self._lyrics_ids(lyrics or "")
            started = time.perf_counter()
            logger.info("GroovaMusic: writing ABC score (max %d tokens)...", limit)
            progress = _GenerationProgress(progress_callback)
            try:
                tokens = self.model.generate_abc(
                    lyrics_ids,
                    style_prompt or "",
                    max_tokens=limit,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    audio_budget=int(audio_budget),
                    progress_callback=progress.callback("abc"),
                    cancel_check=self._cancel_check,
                )
                truncated = bool(getattr(self.model, "last_abc_truncated", False))
                progress.finish("abc", len(tokens), f"{len(tokens)} tokens" + (" (limit)" if truncated else ""))
            except Exception:
                progress.close()
                raise
            self.model.last_abc_tokens = list(tokens)
            text = self._decode_abc(tokens)
            logger.info(
                "GroovaMusic: ABC generated in %.1fs (%d tokens, truncated=%s)",
                time.perf_counter() - started,
                len(tokens),
                truncated,
            )
            return text

    def decode_abc_tokens(self, tokens) -> str:
        return self._decode_abc(tokens)

    def _generate_waveform(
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
        apg_eta,
        apg_momentum,
        apg_norm_threshold,
        progress,
        on_stage,
        cancel_check,
    ):
        waveform = self.model.generate(
            target_lyrics=lyrics or "",
            natural_prompt=style_prompt or "",
            cot=bool(cot),
            abc_text=abc_text or None,
            seed=int(seed),
            min_len=int(min_len),
            max_len=int(max_len),
            inference_timesteps=int(steps),
            cfg_value=float(cfg_value),
            sampler=sampler,
            abc_max_tokens=int(abc_max_tokens),
            abc_temperature=float(abc_temperature),
            abc_top_p=float(abc_top_p),
            use_cfg_zero_star=bool(use_cfg_zero_star),
            apg_switch_ratio=float(apg_switch_ratio),
            apg_eta=float(apg_eta),
            apg_momentum=float(apg_momentum),
            apg_norm_threshold=float(apg_norm_threshold),
            progress_callback=progress.callback("audio"),
            abc_progress_callback=progress.callback("abc"),
            stage_callback=on_stage,
            cancel_check=cancel_check,
        )
        abc_tokens = list(getattr(self.model, "last_abc_tokens", []))
        stopped = bool(getattr(self.model, "last_stopped_naturally", False))
        return waveform, abc_tokens, stopped

    def generate_audio(self, **kwargs):
        return execute_generate_audio(self, **kwargs)


def extend_abc_to_duration(abc_text: str, target_seconds: float, seed: int = 0) -> str:
    """Module-level wrapper around the ABC duration extension implementation."""
    return GroovaEngine._extend_abc_to_duration(None, abc_text, target_seconds, seed)


def execute_generate_audio(
    engine,
    *,
    style_prompt,
    lyrics,
    abc="",
    cot=False,
    seed=42,
    steps=12,
    cfg_value=1.5,
    max_len=2500,
    min_len=10,
    abc_max_tokens=3000,
    abc_temperature=0.8,
    abc_top_p=0.95,
    use_cfg_zero_star=True,
    apg_switch_ratio=0.5,
    apg_eta=0.0,
    apg_momentum=-0.5,
    apg_norm_threshold=0.0,
    normalize=True,
    duration=0.0,
    end_grace=1.0,
    auto_abc_for_duration=True,
    sampler="euler",
    progress_callback=None,
):
    """Shared song-generation pipeline for both the upstream and unified engines."""
    if sampler not in ("euler", "multistep"):
        raise ValueError(f"Unknown sampler {sampler!r}; expected 'euler' or 'multistep'")
    if int(steps) < 1:
        raise ValueError("steps must be at least 1")
    if sampler == "euler" and int(steps) < 2:
        raise ValueError(
            "The euler sampler requires at least 2 steps (with 1 step the reference time grid "
            "performs no model evaluations and would return noise). Use steps >= 2 or sampler='multistep'."
        )
    with engine.run_lock, torch.inference_mode():
        ensure_ready = getattr(engine, "ensure_ready", None)
        if ensure_ready is not None:
            ensure_ready()
        started = time.perf_counter()
        abc_text = (abc or "").strip()

        # A positive duration (seconds) forces exactly that many 0.16 s patches by
        # holding the stop predictor until the target is reached. duration == 0 keeps
        # the original behaviour (max_len as an upper bound, natural early stop).
        effective_max_len = int(max_len)
        effective_min_len = int(min_len)
        requested_duration = float(duration or 0.0)
        if requested_duration > 0.0:
            if not math.isfinite(requested_duration):
                raise ValueError("duration must be a finite number of seconds (or 0 for automatic)")
            target_patches = max(1, int(round(requested_duration / 0.16)))
            effective_max_len = target_patches
            # Allow the stop predictor to end naturally inside the final grace
            # window instead of forcing extra patches that can sound like random
            # notes/crackle. end_grace = 0 gives strict exact length.
            grace_seconds = max(0.0, min(float(end_grace or 0.0), 10.0))
            grace_patches = int(round(grace_seconds / 0.16)) if grace_seconds > 0.0 else 0
            if grace_patches > 0:
                effective_min_len = max(0, target_patches - grace_patches - 1)
            else:
                effective_min_len = max(0, target_patches - 1)
            if effective_min_len >= effective_max_len:
                effective_min_len = max(0, effective_max_len - 1)
            if grace_patches > 0:
                logger.info(
                    "GroovaMusic: requested duration %.2f s -> target %d patches (%.2f s); stop predictor may end up to ~%.2f s early for a clean ending",
                    requested_duration, target_patches, target_patches * 0.16, grace_seconds,
                )
            else:
                logger.info(
                    "GroovaMusic: requested duration %.2f s -> target %d patches (%.2f s); strict length, stop predictor cannot end early",
                    requested_duration, target_patches, target_patches * 0.16,
                )

        # Forcing a song past the model's natural stop predictor produces degraded
        # audio. In duration mode, make sure an ABC musical plan covers the whole
        # requested length: generate one if none was provided, and extend a short
        # plan by repeating its verse/interlude sections.
        if requested_duration > 0.0 and auto_abc_for_duration and engine.config.abc_enabled:
            if not abc_text:
                prefix_len = len(engine.style_token_ids(style_prompt or ""))
                lyrics_len = len(engine.lyrics_token_ids(lyrics or ""))
                available_abc_tokens = int(engine.config.max_length) - prefix_len - lyrics_len - 1 - 2 - effective_max_len
                if available_abc_tokens < 1:
                    raise ValueError(
                        f"Requested duration ({requested_duration:.2f} s = {effective_max_len} patches) leaves no room "
                        f"for an ABC plan inside the model's max_length={engine.config.max_length} token budget. "
                        "Shorten the duration, style prompt or lyrics, or raise max_length and abc_max_tokens."
                    )
                plan_max_tokens = min(int(abc_max_tokens), available_abc_tokens)
                if plan_max_tokens < int(abc_max_tokens):
                    logger.info(
                        "GroovaMusic: reducing ABC plan budget from %d to %d tokens to fit the %.2f s duration",
                        int(abc_max_tokens), plan_max_tokens, requested_duration,
                    )
                logger.info("GroovaMusic: duration mode: generating an ABC plan for %.2f s...", requested_duration)
                abc_text = (
                    engine.generate_abc(
                        style_prompt=style_prompt or "",
                        lyrics=lyrics or "",
                        seed=int(seed),
                        max_tokens=max(1, plan_max_tokens),
                        temperature=float(abc_temperature),
                        top_p=float(abc_top_p),
                        audio_budget=effective_max_len,
                    )
                    or ""
                ).strip()
                if not abc_text:
                    logger.warning("GroovaMusic: ABC generation returned an empty score; continuing without ABC")
            if abc_text:
                abc_text = extend_abc_to_duration(abc_text, requested_duration, seed=int(seed))

        cot_enabled = bool(cot) and not abc_text
        if cot_enabled and not engine.config.abc_enabled:
            raise ValueError("This GroovaMusic checkpoint was not trained with ABC support")

        try:
            style_tokens = len(engine.style_token_ids(style_prompt or ""))
            lyrics_tokens = len(engine.lyrics_token_ids(lyrics or ""))
            abc_tokens = len(engine.text_token_ids(abc_text)) if abc_text else 0
            prefix_tokens = style_tokens + lyrics_tokens + (abc_tokens + 2 if abc_text else 0) + 1
            max_patches = max(0, int(engine.config.max_length) - prefix_tokens)
            max_seconds = max_patches * 0.16
            logger.info(
                "GroovaMusic: context budget with current inputs: up to %d patches = %.1f s (max_length=%d, prompt+lyrics%s=%d tokens)",
                max_patches, max_seconds, int(engine.config.max_length), "+ABC" if abc_text else "", prefix_tokens,
            )
            if requested_duration > 0.0 and requested_duration > max_seconds + 0.1:
                logger.warning(
                    "GroovaMusic: requested duration %.2f s exceeds the %.2f s context capacity for these inputs; output will be clamped",
                    requested_duration, max_seconds,
                )
        except Exception:
            pass

        if abc_text:
            logger.info("GroovaMusic: generating song with ABC plan (max %d patches = %.1f s)...", effective_max_len, effective_max_len * 0.16)
        elif cot_enabled:
            logger.info("GroovaMusic: writing ABC score (max %d tokens), then generating song (max %d patches = %.1f s)...", int(abc_max_tokens), effective_max_len, effective_max_len * 0.16)
        else:
            logger.info("GroovaMusic: generating song without ABC (max %d patches = %.1f s)...", effective_max_len, effective_max_len * 0.16)

        progress = _GenerationProgress(progress_callback)

        def on_stage(stage, payload=None):
            if stage == "decode":
                frames = int(payload.shape[-1]) if payload is not None and hasattr(payload, "shape") else 0
                duration_value = frames / 25.0
                progress.finish("audio", frames // 4, f"audio={duration_value:.1f}s")
                logger.info("GroovaMusic: decoding %.1fs of audio with MSVAE...", duration_value)

        try:
            waveform, abc_token_ids, stopped_naturally = engine._generate_waveform(
                style_prompt=style_prompt or "",
                lyrics=lyrics or "",
                abc_text=abc_text or "",
                cot=cot_enabled,
                seed=int(seed),
                min_len=effective_min_len,
                max_len=effective_max_len,
                steps=int(steps),
                cfg_value=float(cfg_value),
                sampler=sampler,
                abc_max_tokens=int(abc_max_tokens),
                abc_temperature=float(abc_temperature),
                abc_top_p=float(abc_top_p),
                use_cfg_zero_star=bool(use_cfg_zero_star),
                apg_switch_ratio=float(apg_switch_ratio),
                apg_eta=float(apg_eta),
                apg_momentum=float(apg_momentum),
                apg_norm_threshold=float(apg_norm_threshold),
                progress=progress,
                on_stage=on_stage,
                cancel_check=engine._cancel_check,
            )
        finally:
            progress.close()

        abc_used = engine.decode_abc_tokens(abc_token_ids)
        waveform = waveform.detach().to(device="cpu", dtype=torch.float32)
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 3 or waveform.shape[1] != 2:
            raise ValueError(f"Unexpected GroovaMusic waveform shape: {tuple(waveform.shape)}")
        if normalize:
            peak = waveform.abs().max()
            if torch.isfinite(peak) and float(peak) > 1e-8:
                # Same peak normalisation as Msvae.encode(normalize=True) * 32767 / 32768
                waveform = waveform / peak * (32767.0 / 32768.0)
        waveform = waveform.clamp(-1.0, 1.0).contiguous()
        stopped_naturally = bool(stopped_naturally)
        # Smooth the very end: a tiny de-click fade on natural endings, and a short
        # ~0.35 s fade when the render is cut at the requested target length.
        fade_seconds = 0.03 if stopped_naturally else 0.35
        fade_len = min(int(round(fade_seconds * 48000)), waveform.shape[-1] // 4)
        if fade_len > 1:
            ramp = torch.linspace(0.0, 1.0, fade_len, dtype=torch.float32)
            ramp = 0.5 - 0.5 * torch.cos(ramp * math.pi)
            waveform[..., -fade_len:] *= ramp
        elapsed = time.perf_counter() - started
        duration_seconds = waveform.shape[-1] / 48000.0
        if requested_duration > 0.0 and duration_seconds < requested_duration - 1.25:
            logger.warning(
                "GroovaMusic: requested %.2f s but produced %.2f s (ended early by the stop predictor or clamped by the model's combined token budget); shorten lyrics/ABC or lower duration",
                requested_duration, duration_seconds,
            )
        logger.info(
            "GroovaMusic: generated %.2fs of 48 kHz stereo audio in %.1fs (%s)",
            duration_seconds,
            elapsed,
            "natural ending" if stopped_naturally else "target length",
        )
        return waveform, abc_used, duration_seconds


# ---------------------------------------------------------------------------
# Global cache used by the loader node
# ---------------------------------------------------------------------------
def _file_signature(path: str):
    try:
        st = os.stat(path)
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return (0, 0)


def load_engine_cached(model_name: str, vae_name: str, compile_flow: bool = False) -> tuple["GroovaEngine", bool]:
    """Load (or reuse) the engine. Returns (engine, reused_from_cache)."""
    global _current_engine, _current_key
    model_path = resolve_model_path(model_name)
    vae_path = resolve_vae_path(vae_name)
    key = (model_path, vae_path, bool(compile_flow), _file_signature(model_path), _file_signature(vae_path))
    with _states_lock:
        if _current_engine is not None and _current_key == key:
            return _current_engine, True
        if _current_engine is not None:
            logger.info("GroovaMusic: replacing previously loaded model")
            try:
                _current_engine.close()
            except Exception:
                pass
            _current_engine = None
            _current_key = None
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        engine = GroovaEngine.load(model_path, vae_path, compile_flow=bool(compile_flow))
        engine.model_name = model_name
        engine.vae_name = vae_name
        _current_engine = engine
        _current_key = key
        return engine, False


def resolve_engine(model) -> "GroovaEngine":
    """Return a live engine for a loader output, reloading it if another loader replaced it."""
    if isinstance(model, GroovaEngine):
        current = _current_engine
        if current is not None and current is model and model.model is not None:
            return model
        if model.model_name is not None and model.vae_name is not None:
            engine, _ = load_engine_cached(model.model_name, model.vae_name, model.compile_flow)
            return engine
        raise RuntimeError("GroovaMusic model handle is no longer loaded; re-run the GroovaMusic Test loader node")
    if getattr(model, "_is_unified_groova_engine", False):
        from groova_quant.runtime import resolve_unified_engine
        return resolve_unified_engine(model)
    raise TypeError(f"Expected a GroovaMusic model handle, received {type(model).__name__}")


def peek_engine() -> "GroovaEngine | None":
    return _current_engine


def unload_engine():
    global _current_engine, _current_key
    with _states_lock:
        if _current_engine is not None:
            _current_engine.close()
        _current_engine = None
        _current_key = None
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
