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

## Credits
Original GroovaMusic team at inclusionAI for model release and original code.

DeepSeek V4.1 Flash 1214 for implementation as a ComfyUI node. 

## License

This node is MIT License.

Original GroovaMusic license included as LICENSE.txt.
