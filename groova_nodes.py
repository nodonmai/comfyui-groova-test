# Original portions: MIT (see LICENSE-MIT).
# Unified/INT8 integration additions: GPL-3.0-only as part of the combined pack
# (see LICENSE and NOTICE).

"""ComfyUI nodes for GroovaMusic Producer (text + lyrics + optional ABC -> 48 kHz stereo audio)."""

from __future__ import annotations

import logging

from typing_extensions import override

try:
    from comfy_api.latest import ComfyExtension, io
except ImportError:  # pragma: no cover
    raise RuntimeError("comfyui-groova-test requires a recent ComfyUI build with the comfy_api V3 interface")

from groova_engine import (
    GroovaEngine,
    fingerprint_selection,
    is_groova_model_option,
    is_groova_vae_option,
    list_groova_models,
    list_groova_vaes,
    load_engine_cached,
    resolve_engine,
)
from groova_quant.runtime import (
    fingerprint_unified_selection,
    is_unified_groova_option,
    load_unified_engine_cached,
)

logger = logging.getLogger("GroovaMusic")

NO_MODEL = "<no GroovaMusic checkpoint found>"
NO_VAE = "<no GroovaMusic MSVAE found>"

GroovaModelType = io.Custom("GROOVA_TEST_MODEL")


def _require_selection(model_name: str, vae_name: str):
    if model_name == NO_MODEL or not model_name:
        raise FileNotFoundError(
            "No GroovaMusic checkpoint was found in ComfyUI's models/checkpoints or models/diffusion_models "
            "folders. Download the Hugging Face repo inclusionAI/GroovaMusic and place the 'groova' folder "
            "(model.safetensors, config.json, tokenizer.json, tokenizer_config.json) under "
            "models/diffusion_models/ (or models/checkpoints/), for example "
            "models/diffusion_models/GroovaMusic/groova/model.safetensors."
        )
    if vae_name == NO_VAE or not vae_name:
        raise FileNotFoundError(
            "No GroovaMusic MSVAE decoder was found in ComfyUI's models/vae folder. Place the repository's "
            "'msvae' folder (model.safetensors + bigvgan_v2_48khz_25hz_base_vae64.json) under models/vae/, "
            "for example models/vae/GroovaMusic/msvae/model.safetensors."
        )


class GroovaMusicTestLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        models = list_groova_models()
        vaes = list_groova_vaes()
        model_options = models or [NO_MODEL]
        vae_options = vaes or [NO_VAE]
        # Show every file like the native Load Diffusion Model / Load VAE nodes, but
        # preselect the first GroovaMusic-compatible entry when one is available.
        default_model = next((m for m in model_options if is_groova_model_option(m)), model_options[0])
        default_vae = next((v for v in vae_options if is_groova_vae_option(v)), vae_options[0])
        return io.Schema(
            node_id="GroovaMusicTestLoader",
            display_name="GroovaMusic Test Model Loader",
            category="audio/groova",
            description=(
                "Loads the GroovaMusic Producer model and its MSVAE waveform decoder. "
                "The checkpoint and VAE are cached and reused across prompts."
            ),
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=model_options,
                    default=default_model,
                    tooltip=(
                        "GroovaMusic Producer checkpoint. Lists every file from models/checkpoints and "
                        "models/diffusion_models (including models/unet and extra model paths) like the native "
                        "loaders; an error is raised when run if the selection is not a GroovaMusic checkpoint "
                        "(model.safetensors with config.json, tokenizer.json and tokenizer_config.json next to it)."
                    ),
                ),
                io.Combo.Input(
                    "vae_name",
                    options=vae_options,
                    default=default_vae,
                    tooltip=(
                        "GroovaMusic MSVAE decoder. Lists every file from models/vae like the native VAE loader; "
                        "an error is raised when run if the selection is not the GroovaMusic MSVAE decoder "
                        "(model.safetensors with bigvgan_v2_48khz_25hz_base_vae64.json next to it)."
                    ),
                ),
                io.Boolean.Input(
                    "compile_flow",
                    default=True,
                    label_on="torch.compile",
                    label_off="eager",
                    advanced=True,
                    tooltip=(
                        "Compile the flow-matching head with torch.compile (max-autotune, no CUDA graphs). Much faster "
                        "generation after a one-time compile/autotune on the first run after loading (about 1-2 "
                        "minutes). Falls back to eager automatically if compilation fails. Disable to avoid the "
                        "compile step."
                    ),
                ),
            ],
            outputs=[GroovaModelType.Output(display_name="groova_model")],
        )

    @classmethod
    def execute(cls, model_name, vae_name, compile_flow=True) -> io.NodeOutput:
        _require_selection(model_name, vae_name)
        engine, reused = load_engine_cached(model_name, vae_name, bool(compile_flow))
        logger.info("GroovaMusic: loader %s model=%s vae=%s", "reused" if reused else "loaded", model_name, vae_name)
        return io.NodeOutput(engine)

    @classmethod
    def fingerprint_inputs(cls, model_name, vae_name, compile_flow=True):
        # Re-run the loader when the selected files change on disk.
        return (model_name, vae_name, bool(compile_flow), fingerprint_selection(model_name, vae_name))


class GroovaMusicTestGenerateABC(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GroovaMusicTestGenerateABC",
            display_name="GroovaMusic Test Generate ABC",
            category="audio/groova",
            description=(
                "Generates an ABC notation score with the GroovaMusic language model (chain-of-thought). "
                "Connect the output to the 'abc' input of GroovaMusic Test Generate, or edit the score first."
            ),
            inputs=[
                GroovaModelType.Input("groova_model", tooltip="Output of a GroovaMusic Test loader node."),
                io.String.Input(
                    "style_prompt",
                    multiline=True,
                    default="",
                    placeholder="Describe genre, mood, instrumentation, vocal style...",
                    tooltip="Style prompt used to condition the ABC score (and later the audio).",
                ),
                io.String.Input(
                    "lyrics",
                    multiline=True,
                    default="",
                    placeholder="[verse]\n...\n[chorus]\n...",
                    tooltip="Structured lyrics. Section tags such as [intro], [verse], [chorus] are supported.",
                ),
                io.Float.Input(
                    "duration",
                    default=120.0,
                    min=1.0,
                    max=1440.0,
                    step=0.1,
                    tooltip=(
                        "Target song duration in seconds. Converted to round(duration / 0.16) acoustic patches and "
                        "used to check that prompt + ABC + audio fit the model's combined token limit. The generated "
                        "ABC plan is automatically extended (repeating verse/interlude sections, keeping intro/outro) "
                        "when shorter than this duration. The node outputs the matching 'max_len' (patches) and "
                        "'duration' (seconds, rounded to a patch boundary) for GroovaMusic Test Generate."
                    ),
                ),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input(
                    "max_tokens",
                    default=3000,
                    min=1,
                    max=8192,
                    tooltip="Maximum number of ABC tokens to generate (the checkpoint allows up to 8192).",
                ),
                io.Float.Input(
                    "temperature",
                    default=0.8,
                    min=0.0,
                    max=5.0,
                    step=0.01,
                    advanced=True,
                    tooltip="ABC sampling temperature (0 = greedy).",
                ),
                io.Float.Input(
                    "top_p",
                    default=0.95,
                    min=0.01,
                    max=1.0,
                    step=0.01,
                    advanced=True,
                    tooltip="ABC nucleus sampling top-p.",
                ),
            ],
            outputs=[
                io.String.Output(display_name="abc"),
                io.Int.Output(
                    display_name="max_len",
                    tooltip="Effective audio budget in acoustic patches; connect to GroovaMusic Test Generate's max_len.",
                ),
                io.Float.Output(
                    display_name="duration",
                    tooltip="Effective duration in seconds (max_len × 0.16); connect to GroovaMusic Test Generate's duration.",
                ),
            ],
        )

    @classmethod
    def execute(cls, groova_model, style_prompt, lyrics, duration=120.0, seed=42, max_tokens=3000, temperature=0.8, top_p=0.95) -> io.NodeOutput:
        engine: GroovaEngine = resolve_engine(groova_model)
        budget = max(1, int(round(float(duration) / 0.16)))
        abc = engine.generate_abc(
            style_prompt=style_prompt or "",
            lyrics=lyrics or "",
            seed=int(seed),
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            audio_budget=budget,
        )
        if abc.strip():
            abc = engine._extend_abc_to_duration(abc, float(budget) * 16.0 / 100.0, seed=int(seed))
        return io.NodeOutput(abc, budget, float(budget) * 16.0 / 100.0)


class GroovaMusicTestGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GroovaMusicTestGenerate",
            display_name="GroovaMusic Test Generate",
            category="audio/groova",
            description=(
                "Generates a full 48 kHz stereo song from a style prompt and structured lyrics. "
                "Optionally follows an ABC score (provided directly or generated with chain-of-thought)."
            ),
            inputs=[
                GroovaModelType.Input("groova_model", tooltip="Output of a GroovaMusic Test loader node."),
                io.String.Input(
                    "style_prompt",
                    multiline=True,
                    default="",
                    placeholder="Describe genre, mood, instrumentation, vocal style...",
                    tooltip="Style prompt for the song.",
                ),
                io.String.Input(
                    "lyrics",
                    multiline=True,
                    default="",
                    placeholder="[verse]\n...\n[chorus]\n...",
                    tooltip="Structured lyrics. Section tags such as [intro], [verse], [chorus] are supported.",
                ),
                io.String.Input(
                    "abc",
                    multiline=True,
                    default="",
                    placeholder="Optional ABC notation score (for example X:1\\nT:Title\\nM:4/4\\nL:1/8\\nK:C\\n...)",
                    tooltip=(
                        "Optional ABC score used as a musical plan. If non-empty it takes precedence over the "
                        "cot toggle. Wire it from GroovaMusic Generate ABC or type/paste your own score. "
                        "Leave empty to let duration mode or cot generate a score automatically."
                    ),
                ),
                io.Boolean.Input(
                    "auto_abc_for_duration",
                    default=True,
                    label_on="auto ABC plan",
                    label_off="off",
                    tooltip=(
                        "Used when duration > 0. Forced generation past the model's natural stop predictor degrades "
                        "into noise after a while. With this enabled, if no ABC score is connected one is generated, "
                        "and a short ABC plan is extended (repeating its verse/interlude sections) to cover the full "
                        "requested duration, keeping long songs coherent. Disable for the old raw forced-duration "
                        "behaviour."
                    ),
                ),
                io.Float.Input(
                    "duration",
                    default=0.0,
                    min=0.0,
                    max=1440.0,
                    step=0.1,
                    tooltip=(
                        "Target song length in seconds. 0 = automatic: generation runs until the model's stop "
                        "predictor fires (max_len is only an upper bound, so songs can end early). "
                        "Any value > 0 (for example 180 = 3:00) forces exactly that duration; max_len is then set "
                        "internally to round(duration / 0.16) patches, so max_len does not need to be raised manually. "
                        "Accepts a FLOAT connection, e.g. the 'duration' output of GroovaMusic Generate ABC, "
                        "MusicModel-ABC-REM, or a float primitive."
                    ),
                ),
                io.Float.Input(
                    "end_grace",
                    default=1.0,
                    min=0.0,
                    max=10.0,
                    step=0.05,
                    advanced=True,
                    tooltip=(
                        "Used when duration > 0. Lets the model's stop predictor end the song naturally if it fires "
                        "within this many seconds before the target (cleaner endings; actual length may be up to this "
                        "much shorter and is reported on the duration output). 0 = strict exact length, the stop "
                        "predictor is never allowed to end early."
                    ),
                ),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Combo.Input(
                    "sampler",
                    options=["euler", "multistep"],
                    default="euler",
                    tooltip=(
                        "Flow solver. euler is the upstream reference schedule (default, preserves existing "
                        "outputs). multistep is a second-order variable-step solver that gets closer to the "
                        "exact trajectory with fewer steps; try it with 8–12 steps for faster generation. "
                        "The timestep-warping/guidance controls (APG eta/momentum/norm threshold) apply to euler; "
                        "multistep uses rescaled CFG then projected guidance switched by apg_switch_ratio."
                    ),
                ),
                io.Int.Input(
                    "steps",
                    default=12,
                    min=2,
                    max=200,
                    tooltip=(
                        "Flow-matching sampling steps per acoustic patch (0.16 s). 12 is a good fast default "
                        "for euler; the upstream reference uses 40 for maximum detail, at roughly 3× the "
                        "per-patch cost. With multistep, 8–12 steps are usually enough. Euler needs at least "
                        "2 steps (with 1 step the reference schedule has no model evaluations)."
                    ),
                ),
                io.Float.Input(
                    "cfg_value",
                    default=1.5,
                    min=0.0,
                    max=20.0,
                    step=0.01,
                    tooltip="Classifier-free guidance scale for the flow head.",
                ),
                io.Int.Input(
                    "max_len",
                    default=2500,
                    min=1,
                    max=9000,
                    tooltip=(
                        "Upper bound on acoustic patches when duration = 0 (1 patch = 0.16 s; 2500 patches = 400 s, "
                        "the upstream default budget). The stop predictor may end earlier. Ignored when duration > 0, "
                        "because duration sets the patch budget automatically. Connect GroovaMusic Generate ABC's "
                        "'max_len' output here to keep the ABC budget in sync."
                    ),
                ),
                io.Int.Input(
                    "min_len",
                    default=10,
                    min=0,
                    max=8999,
                    advanced=True,
                    tooltip="Minimum number of acoustic patches before the model may stop. Ignored when duration > 0.",
                ),
                io.Boolean.Input(
                    "cot",
                    default=False,
                    label_on="auto ABC",
                    label_off="off",
                    tooltip=(
                        "Chain-of-thought ABC planning. When 'abc' is empty and this is enabled, the model first "
                        "writes an ABC score and then uses it to guide the audio. Ignored when 'abc' is provided."
                    ),
                ),
                io.Int.Input(
                    "abc_max_tokens",
                    default=3000,
                    min=1,
                    max=8192,
                    advanced=True,
                    tooltip="Maximum ABC tokens when the model writes the score (cot or duration auto ABC plan).",
                ),
                io.Float.Input(
                    "abc_temperature",
                    default=0.8,
                    min=0.0,
                    max=5.0,
                    step=0.01,
                    advanced=True,
                    tooltip="ABC sampling temperature when the model writes the score (0 = greedy).",
                ),
                io.Float.Input(
                    "abc_top_p",
                    default=0.95,
                    min=0.01,
                    max=1.0,
                    step=0.01,
                    advanced=True,
                    tooltip="ABC nucleus sampling top-p when the model writes the score.",
                ),
                io.Boolean.Input(
                    "use_cfg_zero_star",
                    default=True,
                    advanced=True,
                    tooltip="Use CFG-Zero* (rescaled unconditional velocity) on the CFG steps. Applies to both samplers; disable for plain CFG.",
                ),
                io.Float.Input(
                    "apg_switch_ratio",
                    default=0.5,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    advanced=True,
                    tooltip="Fraction of sampling steps using CFG before switching to APG guidance.",
                ),
                io.Float.Input(
                    "apg_eta",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    advanced=True,
                    tooltip="APG parallel guidance weight.",
                ),
                io.Float.Input(
                    "apg_momentum",
                    default=-0.5,
                    min=-2.0,
                    max=2.0,
                    step=0.01,
                    advanced=True,
                    tooltip="APG momentum.",
                ),
                io.Float.Input(
                    "apg_norm_threshold",
                    default=0.0,
                    min=0.0,
                    max=100.0,
                    step=0.01,
                    advanced=True,
                    tooltip="APG gradient norm threshold (0 disables).",
                ),
                io.Boolean.Input(
                    "normalize",
                    default=True,
                    advanced=True,
                    tooltip="Peak-normalize the waveform, matching the reference infer.py output.",
                ),
            ],
            outputs=[
                io.Audio.Output(display_name="audio"),
                io.String.Output(display_name="abc"),
                io.Float.Output(display_name="duration"),
            ],
        )

    @classmethod
    def execute(
        cls,
        groova_model,
        style_prompt,
        lyrics,
        abc="",
        auto_abc_for_duration=True,
        duration=0.0,
        end_grace=1.0,
        seed=42,
        sampler="euler",
        steps=12,
        cfg_value=1.5,
        max_len=2500,
        min_len=10,
        cot=False,
        abc_max_tokens=3000,
        abc_temperature=0.8,
        abc_top_p=0.95,
        use_cfg_zero_star=True,
        apg_switch_ratio=0.5,
        apg_eta=0.0,
        apg_momentum=-0.5,
        apg_norm_threshold=0.0,
        normalize=True,
    ) -> io.NodeOutput:
        engine: GroovaEngine = resolve_engine(groova_model)
        waveform, abc_used, duration_seconds = engine.generate_audio(
            style_prompt=style_prompt or "",
            lyrics=lyrics or "",
            abc=abc or "",
            cot=bool(cot),
            seed=int(seed),
            max_len=int(max_len),
            min_len=int(min_len),
            steps=int(steps),
            cfg_value=float(cfg_value),
            abc_max_tokens=int(abc_max_tokens),
            abc_temperature=float(abc_temperature),
            abc_top_p=float(abc_top_p),
            use_cfg_zero_star=bool(use_cfg_zero_star),
            apg_switch_ratio=float(apg_switch_ratio),
            apg_eta=float(apg_eta),
            apg_momentum=float(apg_momentum),
            apg_norm_threshold=float(apg_norm_threshold),
            normalize=bool(normalize),
            duration=float(duration or 0.0),
            end_grace=float(end_grace if end_grace is not None else 1.0),
            auto_abc_for_duration=bool(auto_abc_for_duration),
            sampler=str(sampler or "euler"),
        )
        audio = {"waveform": waveform, "sample_rate": 48000}
        return io.NodeOutput(audio, abc_used, float(duration_seconds))


class GroovaMusicTestInt8Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        models = list_groova_models()
        options = models or [NO_MODEL]
        default_model = next((m for m in options if is_unified_groova_option(m)), options[0])
        return io.Schema(
            node_id="GroovaMusicTestInt8Loader",
            display_name="GroovaMusic Test INT8 Loader",
            category="audio/groova",
            description=(
                "Loads a single-file unified GroovaMusic checkpoint (INT8 ConvRot, BF16 or FP32) "
                "that contains the producer networks, tokenizer and MSVAE decoder in one safetensors file. "
                "INT8 checkpoints run through ComfyUI's quantized ops with fused norm/activation kernels and "
                "whole-frame CUDA graphs; the model is cached and managed by ComfyUI's memory manager."
            ),
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=options,
                    default=default_model,
                    tooltip=(
                        "Single-file converted GroovaMusic checkpoint. Lists every file from "
                        "models/checkpoints and models/diffusion_models like the native loaders; an error is "
                        "raised when run if the selection is not a unified GroovaMusic checkpoint "
                        "(safetensors file with groova_config metadata). For upstream split 'groova' + 'msvae' "
                        "files use GroovaMusic Test Model Loader instead."
                    ),
                ),
                io.Boolean.Input(
                    "use_cuda_graphs",
                    default=True,
                    label_on="CUDA graphs",
                    label_off="eager",
                    advanced=True,
                    tooltip=(
                        "Capture the complete per-patch frame (flow solver steps, patch encoder and both "
                        "language-model decode steps) in one CUDA graph when the model is fully resident. "
                        "Disable for eager execution (slower, useful for debugging)."
                    ),
                ),
            ],
            outputs=[GroovaModelType.Output(display_name="groova_model")],
        )

    @classmethod
    def execute(cls, model_name, use_cuda_graphs=True) -> io.NodeOutput:
        if model_name == NO_MODEL or not model_name:
            raise FileNotFoundError(
                "No GroovaMusic checkpoint was found in ComfyUI's models/checkpoints or "
                "models/diffusion_models folders. Place a single-file unified GroovaMusic checkpoint "
                "(for example groovamusic_int8_convrot.safetensors) there."
            )
        engine, reused = load_unified_engine_cached(model_name, bool(use_cuda_graphs))
        logger.info(
            "GroovaMusic: unified loader %s model=%s",
            "reused" if reused else "loaded", model_name,
        )
        return io.NodeOutput(engine)

    @classmethod
    def fingerprint_inputs(cls, model_name, use_cuda_graphs=True):
        return (model_name, bool(use_cuda_graphs), fingerprint_unified_selection(model_name))


class GroovaMusicExtension(ComfyExtension):
    @override
    async def get_node_list(self):
        return [
            GroovaMusicTestLoader,
            GroovaMusicTestGenerateABC,
            GroovaMusicTestGenerate,
            GroovaMusicTestInt8Loader,
        ]


async def comfy_entrypoint():
    return GroovaMusicExtension()
