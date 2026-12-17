"""Idol on reForge (Panchovix): a tab of its own, beside reForge's 3D tab.

reForge runs on ComfyUI's code. Idol's denoiser has the layout of TripoSplat's, so a file does not say which of the two it is,
and as a checkpoint of the list it would take reForge's TripoSplat away: the tab finds Idol's files in the model folders,
builds the model itself (reforge_model.py) and keeps it in the cache of reForge's own 3D tools, one at a time.

What makes the object is the extension's, the same as on Forge Neo: the picture's preparation, the denoiser, the Turbo LoRAs,
the decoders, the files and their rotation. ComfyUI brings the DINOv3 image encoder, the FLUX.2 VAE, the sampler and the memory
management. No reForge file is edited.
"""

import contextlib
import importlib
import os
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import assets, integration
from .camera import decode_camera
from .contracts import (
    CFG,
    DEFAULT_FORMATS,
    DEFAULT_GAUSSIANS,
    DEFAULT_MODE,
    GAUSSIANS_PER_ANCHOR,
    SHIFT,
    STEPS,
    TURBO_CFG,
    TURBO_STEPS,
    GenerationRequest,
    IdolError,
    align_gaussians,
    crop_margin,
)
from .mesh import DEFAULT_RESOLUTION, DEFAULT_SMOOTH
from .models import Components, inspect_model
from .native import streams, turbo
from .native.encoders import IMAGENET_MEAN, IMAGENET_STD
from .preprocess import prepare_image

TAG = "[Idol]"
FOLDERS = ("Stable-diffusion", "diffusion_models", "unet", "clip_vision", "text_encoder", "text_encoders", "VAE", "vae", "Idol")
# what a file of each role is usually called: those are read first, the rest of the folders only when none fits
NAMES = {"dit": ("idol",), "decoders": ("idol",), "octree": ("decoder",), "gs": ("decoder",), "dinov3": ("dino",), "flux2": ("flux2", "flux.2", "flux-2")}
OTHER_MODEL = "tripo"  # TripoSplat's files have the same tensors
FILES = {
    "dit": "the Idol denoiser (idol_fp16, in models/diffusion_models)",
    "dinov3": "the DINOv3 image encoder (dino_v3_vit_h_bf16, in models/clip_vision)",
    "flux2": "the FLUX.2 VAE (flux2-vae, in models/VAE)",
    "decoders": "the Idol decoder (idol_decoder_fp16, in models/VAE)",
}
REQUIRED = {
    "comfy.clip_vision": ("load",),
    "comfy.latent_formats": ("LatentFormat",),
    "comfy.model_base": ("BaseModel", "ModelType"),
    "comfy.model_management": ("load_models_gpu", "vae_device", "vae_offload_device"),
    "comfy.model_patcher": ("ModelPatcher",),
    "comfy.ops": ("manual_cast",),
    "comfy.sample": ("prepare_noise",),
    "comfy.sd": ("VAE",),
    "comfy.supported_models_base": ("BASE",),
    "modules.call_queue": ("wrap_gradio_gpu_call",),
    "modules.sd_vae_taesd": ("download_model",),
    "modules_forge.mesh_export": ("resolve_3d_outdir",),
    "modules_forge.sampling_host": ("sample_native",),
    "modules_forge.vision_tools": ("get_cached_tool_model",),
    "modules_forge.comfy_recipes.model_advanced": ("model_sampling_sd3",),
}


def available() -> bool:
    try:
        import comfy.model_detection  # noqa: F401
        import modules_forge.vision_tools  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    problems = []
    for module_name, names in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as e:
            problems.append(f"{module_name} could not be imported ({type(e).__name__}: {e})")
            continue
        missing = [n for n in names if not hasattr(module, n)]
        if missing:
            problems.append(f"{module_name} is missing {', '.join(missing)}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"       {problem}")


# --- the files --------------------------------------------------------------------------------------------------------


def model_roots() -> list[Path]:
    from modules import paths_internal, shared

    roots = [Path(paths_internal.models_path) / name for name in FOLDERS]
    roots += [Path(d) for d in (getattr(shared.cmd_opts, name, None) for name in ("ckpt_dir", "vae_dir")) if d]
    with contextlib.suppress(Exception):
        from modules_forge import role_loader

        roots += [Path(d) for role in ("diffusion_model", "clip_vision", "text_encoder", "vae") for d in role_loader.role_roots(role)]
    return roots


def safetensors_files(roots) -> list[Path]:
    """Every .safetensors under the roots, once each, through links to other folders."""
    found = {}
    for root in roots:
        for folder, _, names in os.walk(root, followlinks=True):
            for name in names:
                if name.lower().endswith(".safetensors"):
                    found.setdefault(os.path.realpath(os.path.join(folder, name)), Path(folder) / name)
    return list(found.values())


def find_files(roots=None) -> Components:
    """Idol's files in the model folders, told apart by their tensor names; says which are missing and where they go."""
    files = [f for f in safetensors_files(model_roots() if roots is None else roots) if OTHER_MODEL not in f.name.lower()]

    def role(path):
        with contextlib.suppress(IdolError):  # another program's broken or foreign file is not Idol's business
            return inspect_model(path)

    def first(wanted):
        named = [f for f in files if any(n in f.name.lower() for n in NAMES[wanted])]
        rest = [f for f in files if f not in named]
        return next((str(f) for f in [*named, *rest] if role(f) == wanted), None)

    found = {name: first(name) for name in FILES}
    parts = (found["decoders"],) if found["decoders"] else tuple(p for p in (first("octree"), first("gs")) if p)
    if len(parts) == 2 or found["decoders"]:
        found["decoders"] = parts
    missing = [text for name, text in FILES.items() if not found[name]]
    if missing:
        raise IdolError(f"Idol needs {' and '.join(missing)}. Put the files there and press Refresh.")
    return Components(found["dit"], found["dinov3"], found["flux2"], found["decoders"])


def files_text(files: Components) -> str:
    return "Ready. Files: " + ", ".join(Path(p).name for p in (files.dit, files.dinov3, files.flux2, *files.decoders))


# --- the generation ---------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def seeded(seed: int, device: torch.device):
    """The VAE's sampling and the octree's random placement follow the seed, and leave the RNG as it was."""
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed & 0xFFFFFFFFFFFFFFFF)
        yield


def decoder_memory(num_gaussians: int) -> int:
    """As Forge Neo's engine: ComfyUI's estimate, and the anchors' self attention grows with their number."""
    return 3 * (streams.LATENT_SIZE // 16 * 4 + num_gaussians // GAUSSIANS_PER_ANCHOR * 10) * 1024 * 2


def finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor.amax()) and torch.isfinite(tensor.amin()))


def remove_background(bundle, image):
    """BiRefNet, only for pictures without a real alpha channel; downloaded once, on first use."""
    import comfy.model_management

    from . import reforge_model

    if "background" not in bundle:
        bundle["background"] = reforge_model.load_background_remover(assets.ensure(assets.BIREFNET))
    patcher = bundle["background"]
    comfy.model_management.load_models_gpu([patcher], memory_required=2 * 1024**3, force_full_load=True)
    return patcher.model.remove_background(image)


def picture_tokens(clip_vision, vae, picture, seed) -> torch.Tensor:
    """The conditioning [1, 4101, 1408] of the prepared picture: DINOv3's tokens under a non-affine norm, and the FLUX.2
    latent as tokens behind 5 empty ones that line it up with DINOv3's class and register tokens."""
    import comfy.model_management

    pixels = torch.from_numpy(np.array(picture)).float().div(255.0)[None]
    comfy.model_management.load_model_gpu(clip_vision.patcher)
    device = clip_vision.load_device
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))
    tokens = clip_vision.model(pixel_values=(pixels.movedim(-1, 1).to(device) - mean) / std)[0].float()
    feature1 = F.layer_norm(tokens, tokens.shape[-1:]).cpu()

    # a sample of the VAE's distribution, as in the SDK; ComfyUI takes its mean
    regularization = vae.first_stage_model.regularization
    sampled, regularization.sample = regularization.sample, True
    try:
        with seeded(seed, vae.device):
            latent = vae.encode(pixels).float().cpu()
    finally:
        regularization.sample = sampled
    feature2 = F.pad(latent.flatten(2).transpose(1, 2), (0, 0, 5, 0))
    return streams.pack_context(feature1, feature2)


def sample(patcher, tokens, seed, steps, cfg, shift=SHIFT) -> torch.Tensor:
    """The packed latent, through reForge's sampler: Euler on the Simple schedule, the SDK's time grid. The picture stands for
    the prompt and zeros for the negative prompt."""
    import comfy.sample
    from modules_forge import sampling_host
    from modules_forge.comfy_recipes import model_advanced

    if shift != SHIFT:
        patcher = model_advanced.model_sampling_sd3(patcher, shift, multiplier=1000)
    latent = torch.zeros((1, *streams.PACKED_SHAPE))
    return sampling_host.sample_native(patcher, [[tokens, {}]], [[torch.zeros_like(tokens), {}]], latent, seed=seed, sampler="euler", steps=steps, scheduler="simple", cfg=cfg,
                                       noise=comfy.sample.prepare_noise(latent, seed), p=types.SimpleNamespace(seeds=[seed], scripts=None, extra_generation_params={}))


def decode(patcher, packed, num_gaussians, seed):
    """(the Gaussians on the CPU, the predicted input camera)."""
    import comfy.model_management

    if not finite(packed):
        raise IdolError("Idol sampling produced NaN or Inf values: the object would come out empty. Try another attention option.")
    latent, camera = streams.unpack(packed.float())
    comfy.model_management.load_models_gpu([patcher], memory_required=decoder_memory(num_gaussians))
    device = patcher.load_device
    with seeded(seed, device):
        gaussian = patcher.model.decode(latent.to(device), num_gaussians)
    if not finite(gaussian.xyz):
        raise IdolError("The Idol decoder produced NaN or Inf values: the object would come out empty.")
    for name in ("xyz", "features_dc", "scaling", "rotation", "opacity"):
        setattr(gaussian, name, getattr(gaussian, name).float().cpu())
    return gaussian, decode_camera(camera[0, 0].tolist())


@torch.no_grad()
def generate(image, mode=DEFAULT_MODE, num_gaussians=DEFAULT_GAUSSIANS, use_turbo=False, formats=DEFAULT_FORMATS, mesh_resolution=DEFAULT_RESOLUTION, mesh_smooth=DEFAULT_SMOOTH,
             steps=None, cfg=None, shift=SHIFT, seed=-1) -> tuple:
    """One object from one picture. Returns the request, the picture the model saw and the lines for the user; the files are
    written and the object becomes the viewer's."""
    from modules import processing, shared
    from modules_forge import mesh_export, vision_tools

    from . import reforge_model

    if image is None:
        raise IdolError("Add an input image: the object is made from it.")
    margin, formats = crop_margin(mode), integration.chosen_formats(formats)
    steps = int(steps) if steps else (TURBO_STEPS if use_turbo else STEPS)
    cfg = TURBO_CFG if use_turbo else float(CFG if cfg is None else cfg)  # the turbo's guidance is folded into its LoRAs
    request = GenerationRequest(image=image, mode=mode, num_gaussians=align_gaussians(num_gaussians), turbo=bool(use_turbo), seed=int(processing.get_fixed_seed(seed)), formats=formats,
                                mesh_resolution=int(mesh_resolution), mesh_smooth=int(mesh_smooth))
    files = find_files()
    print(f"{TAG} {integration.request_text(request, steps, cfg)}")
    try:
        bundle = vision_tools.get_cached_tool_model("idol", files.dit, lambda path: reforge_model.load(files), extra_paths=(files.dinov3, files.flux2, files.decoders))
        prepared = prepare_image(image, lambda picture: remove_background(bundle, picture), margin)
        tokens = picture_tokens(bundle["clip_vision"], bundle["ref_vae"], prepared, request.seed)
        turbo.set_turbo(bundle["model"].model.diffusion_model, integration.turbo_loras() if request.turbo else None)
        packed = sample(bundle["model"], tokens, request.seed, steps, cfg, float(shift))
        if shared.state.interrupted or shared.state.skipped:
            return request, prepared, "Idol object not written: the generation was interrupted"
        gaussian, camera = decode(bundle["decoders"], packed, request.num_gaussians, request.seed)
    finally:
        with contextlib.suppress(ImportError, AttributeError):
            from modules_forge import dynamic_vram

            dynamic_vram.after_stage()
    settings = dict(steps=steps, sampler="Euler", scheduler="Simple", cfg=cfg, shift=float(shift))
    return request, prepared, integration.write_object(mesh_export.resolve_3d_outdir(), request, gaussian, camera, settings)
