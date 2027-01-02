# comfyui-groova-test
Very experimental and personal-educational-use implementation of GroovaMusic, as ComfyUI nodes.

## Original Github and Hugging Face pages
https://github.com/inclusionAI/GroovaMusic

https://huggingface.co/inclusionAI/GroovaMusic

## Scope
Very experimental and basically just made for me (and maybe a couple of other educational enjoyers). 

Node is provided as is.

Please note the original model's license is non-commercial and academic/educational purposes only (making this was very academic/educational).

## Usage

Clone the node into your `ComfyUI\custom_nodes` folder.

`git clone https://github.com/nodonmai/comfyui-groova-test`

Download the models (download all the files too).

Get the whole main model's folder from here:

https://huggingface.co/inclusionAI/GroovaMusic/tree/main/groova

Then place it in:

`ComfyUI\models\checkpoints` or `ComfyUI\models\diffusion_models` (both should work)

Get the whole VAE's folder from here:

https://huggingface.co/inclusionAI/GroovaMusic/tree/main/msvae

Then place it in:

`ComfyUI\models\VAE`


Use the provided example workflows in `\example_workflows`.

The node also takes in ABC notation, which means you can use ABC generating methods (provided separately) or even (wink wink) https://github.com/nodonmai/ComfyUI-MusicModel-ABC-REM.

The node doesn't need any additional dependencies, aside those already included with ComfyUI 0.50.0.

Compile option needs Triton (can be run without).

## INT8 ConvRot support

You can now also use the INT8 ConvRot version too (original implementation and quantization by https://github.com/NidAll/ComfyUI-GroovaMusic-INT8)

You can get it from here:

https://huggingface.co/NidAll/GroovaMusic-INT8-ConvRot-ComfyUI/blob/main/groovamusic_int8_convrot.safetensors

Place it in `ComfyUI/models/checkpoints` or `ComfyUI/models/diffusion_models`.

Replace the original model loader with `GroovaMusic Test INT8 Loader`. INT8 ConvRot already includes the VAE and all other additional files.

## Credits

Unified INT8 support and related modifications are adapted from **Nid All (NidAll)**, `https://github.com/NidAll/ComfyUI-GroovaMusic-INT8` (GPL-3.0). See `NOTICE` for attribution, change notes and third-party notices. No endorsement by Nid All, Ant Group, inclusionAI, NVIDIA or Comfy-Org is implied.

Original GroovaMusic team at inclusionAI for model release and original code.

DeepSeek V4.1 Flash 1214 for implementation as a ComfyUI node. 

## License

- Combined pack code is distributed under **GPL-3.0** (`LICENSE`).
- Original pre-INT8 portions remain available under **MIT** (`LICENSE-MIT`); MIT terms are retained for those original portions within the combined GPL-3.0 distribution.
- Upstream vendored `groova/` code and GroovaMusic weights are under the **GroovaMusic Academic Research License** (`LICENSE.txt`): non-commercial academic research only.
- Unified INT8 support and related modifications are adapted from **Nid All (NidAll)**, `https://github.com/NidAll/ComfyUI-GroovaMusic-INT8` (GPL-3.0). See `NOTICE` for attribution, change notes and third-party notices. No endorsement by Nid All, Ant Group, inclusionAI, NVIDIA or Comfy-Org is implied.
