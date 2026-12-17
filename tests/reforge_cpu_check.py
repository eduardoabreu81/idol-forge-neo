"""reForge CPU check of the Idol tab, with toy models (no weights, no GPU).
Not part of the pytest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import gzip
import json
import os
import struct
import sys
import tempfile
import types
from pathlib import Path

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
from modules import initialize  # noqa: E402

initialize.imports()  # the WebUI's import order (its modules import each other)
from modules import shared_init  # noqa: E402

shared_init.initialize()  # the WebUI's options, as at startup (no model loads)
import comfy.image_encoders.dino3 as dino3  # noqa: E402
import comfy.model_detection  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.supported_models  # noqa: E402
from modules_forge import mesh_export, sampling_link, vision_tools  # noqa: E402
from modules_forge.comfy_recipes import model_advanced  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

counts = len(comfy.supported_models.models)
from forge_idol import integration, reforge, reforge_model, reforge_ui  # noqa: E402
from forge_idol.contracts import IdolError  # noqa: E402
from forge_idol.models import role_of  # noqa: E402
from forge_idol.native import decoder, encoders, streams, turbo  # noqa: E402
from forge_idol.native.denoiser import IdolDenoiser  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


def close(a, b, tolerance=2e-4):
    return a.shape == b.shape and torch.allclose(a.float(), b.float(), atol=tolerance, rtol=tolerance)


def off(a, b):
    return f"{(a.float() - b.float()).abs().max():.1e} of {b.abs().max():.1e}"


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
check("ComfyUI's model list is untouched", len(comfy.supported_models.models) == counts)

# the files: real tensor names, next to TripoSplat's, which are the same
with gzip.open(os.path.join(EXT, "tests", "fixtures", "idol_headers.json.gz"), "rt") as f:
    headers = json.load(f)


def header_only(path, names):
    data = json.dumps({n: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for n in names}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(data)) + data + b"\0\0")


ROLE_KEYS = {}
for value in headers.values():
    names = list(value)
    role = role_of(names)
    if role and role not in ROLE_KEYS:
        ROLE_KEYS[role] = names
check("the real headers have every role", {"dit", "decoders", "dinov3", "flux2"} <= set(ROLE_KEYS), str(sorted(ROLE_KEYS)))
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    header_only(root / "diffusion_models" / "a_triposplat_fp16.safetensors", ROLE_KEYS["dit"])
    header_only(root / "vae" / "a_triposplat_decoder.safetensors", ROLE_KEYS["decoders"])
    header_only(root / "vae" / "flux2-vae.safetensors", ROLE_KEYS["flux2"])
    (root / "vae" / "broken.safetensors").write_bytes(b"xx")
    try:
        reforge.find_files([root])
        told = ""
    except IdolError as e:
        told = str(e)
    check("TripoSplat's files are not Idol's, and the missing ones are named", all(x in told for x in ("idol_fp16", "dino_v3_vit_h_bf16", "idol_decoder_fp16")) and "flux2-vae" not in told)
    header_only(root / "diffusion_models" / "sub" / "idol_fp16.safetensors", ROLE_KEYS["dit"])
    header_only(root / "clip_vision" / "dino_v3_vit_h_bf16.safetensors", ROLE_KEYS["dinov3"])
    header_only(root / "vae" / "idol_decoder_fp16.safetensors", ROLE_KEYS["decoders"])
    files = reforge.find_files([root])
    check("Idol's files are found", [Path(p).name for p in (files.dit, files.dinov3, files.flux2, *files.decoders)]
          == ["idol_fp16.safetensors", "dino_v3_vit_h_bf16.safetensors", "flux2-vae.safetensors", "idol_decoder_fp16.safetensors"], reforge.files_text(files))

# a toy denoiser, through the loader of the tab
torch.manual_seed(0)
TOY = dict(model_channels=128, num_blocks=2, num_refiner_blocks=2, num_heads=2, num_head_channels=64)
toy = IdolDenoiser(**TOY).eval()
with torch.no_grad():
    for name, parameter in toy.named_parameters():
        if parameter.ndim > 1 and not name.endswith("gamma"):
            parameter.copy_(torch.randn_like(parameter) * 0.05)
weights = {k: v.detach().half().contiguous() for k, v in toy.state_dict().items()}
reference = IdolDenoiser(**TOY).eval()
reference.load_state_dict(weights, strict=True)
for module in reference.modules():  # torch's own Linear, cast to its input as Forge's and ComfyUI's are
    if isinstance(module, torch.nn.Linear):
        module.forward = types.MethodType(lambda self, x: torch.nn.functional.linear(x, self.weight.to(x), None if self.bias is None else self.bias.to(x)), module)
scratch = tempfile.mkdtemp()
path = os.path.join(scratch, "idol_toy.safetensors")
save_file({**weights, "pos_pe": torch.zeros(1)}, path)
patcher = reforge_model.load_denoiser(path)
model = patcher.model
loaded = model.diffusion_model.state_dict()
check("every weight arrived", loaded.keys() == weights.keys() and all(torch.equal(loaded[k].float(), weights[k].float()) for k in weights))
# with a GPU, reForge turns its dynamic VRAM on and creates a layer's weights only when they are loaded
import comfy.memory_management  # noqa: E402

read_file = comfy.utils.load_torch_file


def read_without_gpu(*args, **kwargs):
    """The file reader of the dynamic VRAM needs a GPU; only the layers are tried with it on."""
    before, comfy.memory_management.aimdo_enabled = comfy.memory_management.aimdo_enabled, False
    try:
        return read_file(*args, **kwargs)
    finally:
        comfy.memory_management.aimdo_enabled = before


comfy.utils.load_torch_file = read_without_gpu
save_file({k: v for k, v in weights.items() if k != sorted(weights)[0]}, os.path.join(scratch, "idol_short.safetensors"))
for dynamic in (False, True):
    before, comfy.memory_management.aimdo_enabled = comfy.memory_management.aimdo_enabled, dynamic
    try:
        lazy = reforge_model.load_denoiser(path).model.diffusion_model.state_dict()
        check(f"every weight arrived, dynamic VRAM {dynamic}", lazy.keys() == weights.keys() and all(torch.equal(lazy[k].float(), weights[k].float()) for k in weights))
        try:
            reforge_model.load_denoiser(os.path.join(scratch, "idol_short.safetensors"))
            told = ""
        except IdolError as e:
            told = str(e)
        check(f"an incomplete denoiser is refused, dynamic VRAM {dynamic}", "1 tensors missing" in told or "is not an Idol denoiser" in told, told[-70:])
    finally:
        comfy.memory_management.aimdo_enabled = before
check("TripoSplat stays ComfyUI's", comfy.model_detection.detect_unet_config({**weights}, "")["image_model"] == "triposplat")
check("the latent stays in fp32", model.get_dtype_inference() == torch.float32, str(model.get_dtype_inference()))
tokens = torch.randn(1, 21, 1408)
x, sigma = torch.randn(1, *streams.PACKED_SHAPE), 0.7
with torch.inference_mode():
    ours = model.diffusion_model(x, torch.tensor([700.0]), tokens)
    wanted = reference(x, torch.tensor([700.0]), tokens)
check("ComfyUI's layers give the same velocity", close(ours, wanted, 1e-3) and wanted.abs().max() > 1e-3, off(ours, wanted))


def euler(steps, cfg, shift, seed):
    """The SDK's loop on the extension's model: Euler on t = shift * u / (1 + (shift - 1) * u), u from 1 to 0, with ComfyUI's
    rounding of the grid to thousandths."""
    u = torch.linspace(1, 0, steps + 1)
    exact = shift * u / (1 + (shift - 1) * u)
    sampling = model_advanced.model_sampling_sd3(patcher, shift, multiplier=1000).get_model_object("model_sampling")
    grid = sampling_link.native_sigmas(sampling, "simple", steps)
    assert (grid - exact).abs().max() < 2e-3
    x = torch.randn((1, *streams.PACKED_SHAPE), generator=torch.Generator().manual_seed(seed))
    with torch.inference_mode():
        for a, b in zip(grid[:-1], grid[1:]):
            t = (a * 1000)[None]
            v = reference(x, t, tokens)
            if cfg != 1.0:
                u_ = reference(x, t, torch.zeros_like(tokens))
                v = u_ + cfg * (v - u_)
            x = x + (b - a) * v
    return x


result, wanted = reforge.sample(patcher, tokens, 7, 4, 4.0), euler(4, 4.0, 3.0, 7)
check("the sampler is the SDK's: Euler, Simple, shift 3, CFG 4", close(result, wanted, 5e-3), off(result, wanted))
result, wanted = reforge.sample(patcher, tokens, 7, 4, 1.0, shift=5.0), euler(4, 1.0, 5.0, 7)
check("another shift, CFG 1", close(result, wanted, 5e-3), off(result, wanted))
phase = {name: (torch.randn(4, m.in_features) * 0.1, torch.randn(m.out_features, 4) * 0.1) for name, m in reference.named_modules() if isinstance(m, torch.nn.Linear) and "blocks.0" in name}
other = {k: (-a, b) for k, (a, b) in phase.items()}
before = reforge.sample(patcher, tokens, 7, 5, 1.0)
turbo.set_turbo(model.diffusion_model, turbo.TurboLoras(phase, other))
turbo.set_turbo(reference, turbo.TurboLoras(phase, other))
result, wanted = reforge.sample(patcher, tokens, 7, 5, 1.0), euler(5, 1.0, 3.0, 7)
check("Idol Turbo's two phases", close(result, wanted, 5e-3) and not close(result, before, 5e-3), off(result, wanted))
turbo.set_turbo(model.diffusion_model, None)
check("and nothing of them afterwards", torch.equal(reforge.sample(patcher, tokens, 7, 5, 1.0), before))

# the decoders, smaller, through the loader of the tab
decoder.OCTREE_ARGS = {**decoder.OCTREE_ARGS, "model_channels": 128, "num_blocks": 1, "num_heads": 2}
decoder.GS_ARGS = {**decoder.GS_ARGS, "model_channels": 128, "num_blocks": 1, "num_heads": 2}
toy_decoders = decoder.IdolDecoders()
part = {k: (torch.randn_like(v) * 0.05 if v.ndim > 1 and not k.endswith("gamma") else v).detach().half().contiguous() for k, v in toy_decoders.state_dict().items()}
together = os.path.join(scratch, "idol_decoder_toy.safetensors")
save_file(part, together)
apart = []
for prefix in ("octree.", "gs."):
    apart.append(os.path.join(scratch, f"{prefix}safetensors"))
    save_file({k[len(prefix):]: v for k, v in part.items() if k.startswith(prefix)}, apart[-1])
decoders = reforge_model.load_decoders([together])
check("the decoders of the SDK's two files are the same", all(torch.equal(a, b) for a, b in zip(decoders.model.state_dict().values(), reforge_model.load_decoders(apart).model.state_dict().values())))
comfy.memory_management.aimdo_enabled = True
try:
    lazy = reforge_model.load_decoders([together]).model.state_dict()
finally:
    comfy.memory_management.aimdo_enabled = False
check("the decoders load with dynamic VRAM", all(torch.equal(v, lazy[k]) for k, v in decoders.model.state_dict().items()))
gaussian, camera = reforge.decode(decoders, result, 32768, 7)
again, _ = reforge.decode(decoders, result, 32768, 7)
from forge_idol.native.birefnet import BiRefNet  # noqa: E402

whole = BiRefNet().eval()
remover_file = os.path.join(scratch, "birefnet_random.safetensors")
save_file({k: v.contiguous().clone() for k, v in whole.state_dict().items()}, remover_file)
photo = Image.new("RGB", (96, 64), (200, 40, 40))
bundle = {"background": reforge_model.load_background_remover(remover_file)}
cut = reforge.remove_background(bundle, photo)
check("the background remover runs through ComfyUI's memory manager", cut.size == photo.size and cut.mode == whole.remove_background(photo).mode, f"{cut.mode} {cut.size}")
check("and gives what it gives on Forge Neo", np.abs(np.asarray(cut).astype(int) - np.asarray(whole.remove_background(photo)).astype(int)).max() <= 1)
check("the same seed gives the same object", torch.equal(gaussian.xyz, again.xyz) and gaussian.xyz.shape == (32768, 3) and gaussian.xyz.dtype == torch.float32)
try:
    reforge.decode(decoders, result * float("nan"), 32768, 7)
    told = False
except IdolError:
    told = True
check("a broken latent is refused", told)

# DINOv3: ComfyUI's against transformers', the one Forge Neo uses
from transformers.models.dinov3_vit import DINOv3ViTConfig, DINOv3ViTModel  # noqa: E402

small = {**encoders.DINOV3_CONFIG, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4}
theirs = DINOv3ViTModel(DINOv3ViTConfig(**small)).eval()
mine = dino3.DINOv3ViTModel({**dino3.DINOV3_VITH_CONFIG, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4}, torch.float32, None, comfy.ops.manual_cast)
# transformers 5 puts "model." before the layers; the files have the older names, as ComfyUI does
missing, unexpected = mine.load_state_dict({k.removeprefix("model."): v for k, v in theirs.state_dict().items()}, strict=False)
check("DINOv3's weights have the same names", not missing and not unexpected, str((missing + unexpected)[:4]))


class Vae:
    """Stands for ComfyUI's FLUX.2 VAE: one 128-channel latent of the right size, and whether it was asked for a sample."""
    device = torch.device("cpu")
    first_stage_model = types.SimpleNamespace(regularization=types.SimpleNamespace(sample=False))

    def encode(self, pixels):
        self.sampled, self.seen = self.first_stage_model.regularization.sample, pixels
        return torch.randn(1, 128, pixels.shape[1] // 16, pixels.shape[2] // 16)


picture = Image.effect_noise((64, 64), 80).convert("RGB")
vae, clip_vision = Vae(), types.SimpleNamespace(model=mine, load_device=torch.device("cpu"), patcher=None)
load_gpu, comfy.model_management.load_model_gpu = comfy.model_management.load_model_gpu, lambda *a, **k: None
with torch.inference_mode():
    stream = reforge.picture_tokens(clip_vision, vae, picture, 3)
    pixels = torch.from_numpy(np.array(picture)).permute(2, 0, 1).float().div(255.0)[None]
    wanted = encoders.dinov3_tokens(theirs, pixels)
comfy.model_management.load_model_gpu = load_gpu
check("the picture's DINOv3 tokens are Forge Neo's", close(stream[..., :64], wanted, 1e-3), off(stream[..., :64], wanted))
check("the VAE's latent as tokens, behind 5 empty ones", stream.shape == (1, 21, 64 + 128) and not stream[:, :5, 64:].any() and bool(stream[:, 5:, 64:].any()))
check("a sample of the VAE's distribution, its setting put back", vae.sampled and vae.first_stage_model.regularization.sample is False)

# a whole generation, from the picture to the files
drawing = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
ImageDraw.Draw(drawing).ellipse((90, 40, 210, 160), fill=(200, 60, 40, 255))
bundle = {"model": patcher, "clip_vision": None, "ref_vae": None, "decoders": decoders}
reforge.find_files = lambda roots=None: files
reforge.picture_tokens = lambda clip, vae, prepared, seed: tokens
vision_tools.get_cached_tool_model = lambda *a, **k: bundle
output = tempfile.mkdtemp()
mesh_export.resolve_3d_outdir = lambda outdir=None: output
request, prepared, text = reforge.generate(drawing, num_gaussians=32768, formats=[".ply", ".spz"], steps=2, seed=11)
written = sorted(p.suffix for p in Path(output).iterdir())
check("the files of an object", written == [".json", ".ply", ".spz"] and request.seed == 11 and prepared.size == (1024, 1024), text.strip()[-40:])
sidecar = json.loads(next(Path(output).glob("*.json")).read_text())
check("its settings beside it", (sidecar["steps"], sidecar["cfg"], sidecar["shift"], sidecar["sampler"], sidecar["num_gaussians"]) == (2, 4.0, 3.0, "Euler", 32768))
check("the viewer opens it", Path(integration.latest_object()).is_file())
_, line = integration.rotate_latest(90, 0, 0, [".ply"])
check("it can be turned", len(list(Path(output).glob("*-rotated-x90*.ply"))) == 1, line[:60])
values = reforge_ui.run(None, "synthetic", 32768, False, [".ply"], 256, 0, 2, 4.0, 3.0, -1)
check("without a picture the tab says so", "Add an input image" in values[3] and len(values) == 5)
blocks = reforge_ui.build()
check("the tab builds", blocks[0][1:] == ("Idol", "idol"))

print("ALL OK" if ok else "SOMETHING FAILED")
sys.stdout.flush()
os._exit(0 if ok else 1)  # ComfyUI's patcher complains while Python shuts down
