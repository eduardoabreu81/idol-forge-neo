"""Idol on ComfyUI's code, for reForge (Panchovix): the extension's denoiser as a ComfyUI model, and the loading of its files.

The denoiser has the layout of TripoSplat's, which ComfyUI has a class for, and nothing in a file tells the two apart: so the
model is built here, from the file the Idol tab chose, and never registered in ComfyUI's list, where it would take
TripoSplat's files away from reForge's 3D tab.

Imports ComfyUI: only reforge.py loads this module.
"""

import comfy.clip_vision
import comfy.latent_formats
import comfy.model_base
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.supported_models_base
import comfy.utils
import torch

from .contracts import SHIFT, IdolError
from .native import detect
from .native.decoder import IdolDecoders
from .native.denoiser import IdolDenoiser
from .native.layers import built_with


def cast_linear(dtype=None, device=None):
    """ComfyUI's Linear that casts its weights to the type of its input, as the blocks need (native/layers.py)."""
    def make(in_features, out_features, bias=True):
        return comfy.ops.manual_cast.Linear(in_features, out_features, bias=bias, dtype=dtype, device=device)

    return make


class ComfyIdolDenoiser(IdolDenoiser):
    def __init__(self, image_model=None, dtype=None, device=None, operations=None, **config):
        with built_with(cast_linear(dtype, device)):
            super().__init__(**config)
        self.dtype = dtype


class PackedLatent(comfy.latent_formats.LatentFormat):
    """The object and its camera in one [B, 1, 1, N] tensor (native/streams.py)."""
    latent_channels = 1
    spacial_downscale_ratio = 1


class IdolModel(comfy.model_base.BaseModel):
    def __init__(self, model_config, device=None):
        super().__init__(model_config, comfy.model_base.ModelType.FLOW, device=device, unet_model=ComfyIdolDenoiser)


class Idol(comfy.supported_models_base.BASE):
    unet_config = {"image_model": "idol"}
    unet_extra_config = {}
    sampling_settings = {"shift": SHIFT, "multiplier": 1000}  # the timestep the denoiser expects is sigma * 1000
    latent_format = PackedLatent
    memory_usage_factor = 0.34  # about 1.8 GB for the 12,294 tokens
    # the latent and the context stay in fp32, as the SDK has them; the denoiser moves to fp16 for its blocks
    supported_inference_dtypes = [torch.float32]
    custom_operations = comfy.ops.manual_cast

    def get_model(self, state_dict, prefix="", device=None):
        return IdolModel(self, device=device)


def load_denoiser(path) -> comfy.model_patcher.ModelPatcher:
    weights = comfy.utils.load_torch_file(str(path), safe_load=True)
    weights.pop("pos_pe", None)  # the SDK's weights store the positions the denoiser computes
    found = detect.detect(weights)
    if found is None:
        raise IdolError(f"{path} is not an Idol denoiser.")
    config = Idol(found)
    stored = comfy.utils.weight_dtype(weights)
    config.set_inference_dtype(stored, None if stored == torch.float32 else torch.float32)
    offload = comfy.model_management.unet_offload_device()
    model = config.get_model(weights, device=offload)
    # asked of the loader: with its dynamic VRAM on, reForge creates a layer's weights only when they are loaded
    missing, unexpected = model.diffusion_model.load_state_dict(weights, strict=False)
    if missing or unexpected:
        raise IdolError(f"{path} does not hold the whole Idol denoiser ({len(missing)} tensors missing, {len(unexpected)} unknown).")
    return comfy.model_patcher.ModelPatcher(model, load_device=comfy.model_management.get_torch_device(), offload_device=offload)


def load_decoders(paths) -> comfy.model_patcher.ModelPatcher:
    weights = {}
    for path in paths:
        part = comfy.utils.load_torch_file(str(path), safe_load=True)
        prefix = "" if any(k.startswith(("octree.", "gs.")) for k in part) else "gs." if "points_offset_perturbation" in part else "octree."
        weights.update({prefix + k: v for k, v in part.items()})
    with built_with(cast_linear(comfy.utils.weight_dtype(weights))):
        model = IdolDecoders()
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)
    return comfy.model_patcher.ModelPatcher(model, load_device=comfy.model_management.vae_device(),
                                            offload_device=comfy.model_management.vae_offload_device())


def load_background_remover(path) -> comfy.model_patcher.ModelPatcher:
    """BiRefNet, a plain module loaded whole: its BatchNorms have no ComfyUI operation to stream them from system RAM."""
    from .native.birefnet import BiRefNet

    class Remover(BiRefNet):
        device = None  # ComfyUI's patcher writes where the model is; BiRefNet's own property cannot be written

    model = Remover().eval().requires_grad_(False)
    model.load_state_dict(comfy.utils.load_torch_file(str(path), safe_load=True), strict=True)
    device = comfy.model_management.get_torch_device()
    if device.type == "cuda":
        model.half()
    return comfy.model_patcher.ModelPatcher(model, load_device=device, offload_device=comfy.model_management.vae_offload_device())


def load(files) -> dict:
    """Everything a generation needs, from the files of models.Components."""
    return {
        "model": load_denoiser(files.dit),
        "clip_vision": comfy.clip_vision.load(files.dinov3),
        "ref_vae": comfy.sd.VAE(sd=comfy.utils.load_torch_file(files.flux2, safe_load=True)),
        "decoders": load_decoders(files.decoders),
    }
