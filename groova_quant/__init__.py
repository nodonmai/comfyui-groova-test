# SPDX-License-Identifier: GPL-3.0-only
# Adapted from NidAll/ComfyUI-GroovaMusic-INT8 (GPL-3.0); changes were made.
# See LICENSE and NOTICE.

"""Support for unified GroovaMusic checkpoints (INT8 ConvRot / BF16 / FP32).

The checkpoint contains the producer networks, text head, waveform decoder, tokenizer
and configuration in one safetensors file.  Tensor names, merged projections and folded
constants follow the ComfyUI unified-checkpoint layout.
"""
