"""The Idol tab of reForge (Gradio 6): a picture on the left, its object on the right. And its route in reForge's API."""

import html

import gradio as gr

from . import integration, reforge
from .contracts import (
    CFG,
    DEFAULT_FORMATS,
    DEFAULT_GAUSSIANS,
    DEFAULT_MODE,
    SHIFT,
    STEPS,
    TURBO_CFG,
    TURBO_STEPS,
    IdolError,
)
from .mesh import DEFAULT_RESOLUTION, DEFAULT_SMOOTH
from .ui import HIDDEN_PROGRESS, Options, viewer_update

PREFIX = "idol_tab"
ROUTE = "/idol/v1/generate"


def status_text() -> str:
    try:
        return html.escape(reforge.files_text(reforge.find_files()))
    except IdolError as error:
        return html.escape(str(error))


def turbo_settings(on):
    """What the Turbo checkbox sets: the steps and CFG."""
    return gr.update(value=TURBO_STEPS if on else STEPS), gr.update(value=TURBO_CFG if on else CFG, interactive=not on)


def run(image, mode, num_gaussians, use_turbo, formats, mesh_resolution, mesh_smooth, steps, cfg, shift, seed):
    """Generate, as reForge's queue calls it: (viewer, the prepared picture, the seed used, status, reForge's log line)."""
    try:
        request, prepared, text = reforge.generate(image, mode, num_gaussians, use_turbo, formats, mesh_resolution, mesh_smooth, steps, cfg, shift, -1 if seed is None else seed)
    except IdolError as error:
        return gr.update(), gr.update(), gr.update(), html.escape(str(error)), ""
    return viewer_update(), gr.update(value=prepared), f"Seed used: {request.seed}", html.escape(text.strip()), ""


def build():
    """[(blocks, title, id)] for script_callbacks.on_ui_tabs."""
    from modules import shared
    from modules.call_queue import wrap_gradio_gpu_call

    with gr.Blocks(analytics_enabled=False) as blocks:
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Input image", type="pil", image_mode="RGBA", sources=["upload", "clipboard"], height=420, elem_id=f"{PREFIX}_image")
                gr.Markdown("The picture becomes a **3D object**. Use one object on a plain background, or a PNG with transparency.")
                options = Options(PREFIX)
                with gr.Row():
                    steps = gr.Slider(minimum=1, maximum=150, step=1, value=STEPS, label="Idol steps", elem_id=f"{PREFIX}_steps")
                    cfg = gr.Slider(minimum=1.0, maximum=15.0, step=0.5, value=CFG, label="Idol CFG", elem_id=f"{PREFIX}_cfg")
                with gr.Row():
                    shift = gr.Slider(minimum=1.0, maximum=12.0, step=0.1, value=SHIFT, label="Idol shift", elem_id=f"{PREFIX}_shift")
                    seed = gr.Number(value=-1, precision=0, label="Idol seed (-1 = random)", elem_id=f"{PREFIX}_seed")
            with gr.Column():
                with gr.Row():
                    button = gr.Button("Generate", variant="primary", elem_id=f"{PREFIX}_generate")
                    stop = gr.Button("Interrupt", elem_id=f"{PREFIX}_interrupt")
                    refresh = gr.Button("Refresh", elem_id=f"{PREFIX}_refresh")
                status = gr.Markdown("", elem_id=f"{PREFIX}_status")
                viewer = gr.Model3D(label="Idol object", interactive=False, height=520, elem_id=f"{PREFIX}_viewer")
                prepared = gr.Image(label="The picture the model saw", type="pil", interactive=False, height=260, elem_id=f"{PREFIX}_prepared")
                used_seed = gr.Markdown("", elem_id=f"{PREFIX}_used_seed")
                log = gr.HTML("", elem_id=f"html_log_{PREFIX}")

        options.turbo.change(turbo_settings, inputs=[options.turbo], outputs=[steps, cfg], queue=False, show_progress=HIDDEN_PROGRESS)
        options.connect_rotation(viewer)
        refresh.click(status_text, outputs=[status], queue=False, show_progress=HIDDEN_PROGRESS)
        blocks.load(status_text, outputs=[status], queue=False, show_progress=HIDDEN_PROGRESS)
        stop.click(lambda: shared.state.interrupt(), queue=False, show_progress=HIDDEN_PROGRESS)
        button.click(lambda: "Working...", outputs=[status], queue=False, show_progress=HIDDEN_PROGRESS).then(
            wrap_gradio_gpu_call(run, extra_outputs=[gr.update(), gr.update(), gr.update(), "The generation failed: see the console."]),
            inputs=[image, *options.inputs, steps, cfg, shift, seed], outputs=[viewer, prepared, used_seed, status, log])
    return [(blocks, "Idol", "idol")]


def add_api(_blocks, app) -> None:
    """POST /idol/v1/generate: the same generation, the picture as base64, the files' paths in the answer."""
    from fastapi import Body, HTTPException
    from modules.api.api import decode_base64_to_image
    from modules.call_queue import queue_lock

    @app.post(ROUTE)
    def idol_generate(image: str = Body(...), mode: str = Body(DEFAULT_MODE), num_gaussians: int = Body(DEFAULT_GAUSSIANS), turbo: bool = Body(False),
                      formats: list[str] = Body(list(DEFAULT_FORMATS)), mesh_resolution: int = Body(DEFAULT_RESOLUTION), mesh_smooth: int = Body(DEFAULT_SMOOTH),
                      steps: int | None = Body(None), cfg: float | None = Body(None), shift: float = Body(SHIFT), seed: int = Body(-1)):
        from modules import shared
        from modules_forge import multigpu

        picture = decode_base64_to_image(image)
        with queue_lock:
            multigpu.sync_thread_device()
            shared.state.begin(job="idol")
            try:
                request, _, text = reforge.generate(picture, mode, num_gaussians, turbo, formats, mesh_resolution, mesh_smooth, steps, cfg, shift, seed)
            except IdolError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            finally:
                shared.state.end()
        return {"seed": request.seed, "base": str(integration._latest_base), "message": text.strip()}
