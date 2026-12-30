import math
from pathlib import Path

from .storage import save_pack
from .auto_node import MiniMaxH3ReferenceToVideoAutoCache
from comfy_api.latest import ComfyExtension, io
from comfy_extras.nodes_minimax_h3 import (
    CANVAS_MULTIPLE, FPS, REF_IMAGE_SHORT_EDGE, _resize, adapt_canvas, temporal_shape,
)


class RefPackBuilder(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RefPackStudioBuilder",
            display_name="RefPack Builder",
            category="RefPack Studio",
            description="Save MiniMax H3 reference latents and Qwen visual inputs to a safetensors package.",
            inputs=[
                io.Vae.Input("vae", tooltip="MiniMax H3 video VAE."),
                io.String.Input("package_name", default="refpack"),
                io.Combo.Input("ref_image_size", options=["max", "match"], default="max"),
                io.Int.Input("width", default=1344, min=32, max=16384, step=32, tooltip="Generation width, used by match."),
                io.Int.Input("height", default=768, min=32, max=16384, step=32, tooltip="Generation height, used by match."),
                io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip="Generation frame count at 24 fps; limits reference videos as in the native H3 node."),
                io.Autogrow.Input("pictures", optional=True, template=io.Autogrow.TemplateNames(
                    io.Image.Input("Picture"), names=[f"Picture {i}" for i in range(1, 101)], min=0)),
                io.Autogrow.Input("videos", optional=True, template=io.Autogrow.TemplateNames(
                    io.Image.Input("Video", tooltip="Video frames at 24 fps."), names=[f"Video {i}" for i in range(1, 101)], min=0)),
            ],
            outputs=[io.String.Output("package_path"), io.String.Output("reference_map")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, vae, package_name, ref_image_size, width, height, length, pictures=None, videos=None):
        name = package_name.strip()
        if not name or name in (".", "..") or any(c in name for c in '<>:"/\\|?*') or name.endswith(('.', ' ')):
            raise ValueError("Package name must be a plain file name.")
        if name.lower().endswith(".safetensors"):
            name = name[:-12]
        if not name:
            raise ValueError("Package name must be a plain file name.")

        entries = []
        frame_count = temporal_shape(length)[0]
        for kind, group in (("picture", pictures or {}), ("video", videos or {})):
            ordered = sorted(((int(key.rsplit(" ", 1)[1]), value) for key, value in group.items() if value is not None))
            for ordinal, (slot, image) in enumerate(ordered, 1):
                h, w = image.shape[1:3]
                if kind == "picture":
                    scale = min(1.0, math.sqrt(width * height / (w * h))) if ref_image_size == "match" else min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
                    tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                    th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                    frames = _resize(image[:1], tw, th, "disabled")
                    vision = frames
                    timestamps = None
                else:
                    tw, th = adapt_canvas(w, h)
                    if w * h < tw * th:
                        tw = max(CANVAS_MULTIPLE, round(w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                        th = max(CANVAS_MULTIPLE, round(h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                    frames = _resize(image, tw, th, "disabled")[:frame_count]
                    n = frames.shape[0]
                    if n < 5:
                        raise ValueError("MiniMax H3 reference videos need at least 5 frames at 24 fps.")
                    n -= (n - 5) % 17
                    frames = frames[:n]
                    indices = list(range(0, n, FPS // 2))
                    vision = frames[indices]
                    timestamps = [i / 2.0 for i in range(len(indices))]
                latent = vae.encode(frames)
                if latent.ndim != 5 or latent.shape[0] != 1 or latent.shape[1] != 24:
                    raise ValueError("Expected a MiniMax H3 video VAE producing 24-channel reference latents.")
                entry = {"kind": "image" if kind == "picture" else kind, "ordinal": ordinal, "input_slot": slot,
                         "tag": f"<{kind.title()} {ordinal}>", "vision": vision, "latent": latent,
                         "latent_h": th // 16, "latent_w": tw // 16, "frame_count": frames.shape[0],
                         "source_shape": list(image.shape), "prepared_shape": list(frames.shape)}
                if kind == "video":
                    entry.update(latent_t=latent.shape[2], ref_audio_t=0, timestamps=timestamps)
                entries.append(entry)

        if not entries:
            raise ValueError("Connect at least one picture or video.")
        manifest = {"format": "comfyui-refpack-studio", "version": 1, "model": "minimax_h3_ref2va",
                    "preprocessing": "comfyui_minimax_h3_reference_to_video", "ref_image_size": ref_image_size,
                    "width": width, "height": height, "length": length, "frame_count": frame_count,
                    "fps": FPS, "vae_class": type(vae.first_stage_model).__module__ + "." + type(vae.first_stage_model).__name__, "references": entries}
        output_dir = Path(__file__).resolve().parent / "refpacks"
        output_dir.mkdir(exist_ok=True)
        path = output_dir / (name + ".safetensors")
        save_pack(manifest, path)
        reference_map = "\n".join(f"{entry['tag']} (input {entry['input_slot']})" for entry in entries)
        return io.NodeOutput(str(path), reference_map)


class RefPackPrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RefPackStudioPrompt",
            display_name="RefPack Prompt",
            category="RefPack Studio",
            description="Paste a SceneForge prompt from the clipboard and see its take and cast.",
            inputs=[io.String.Input("prompt", default="", multiline=True, socketless=True,
                                    dynamic_prompts=False, placeholder="Текст рефпака")],
            outputs=[io.String.Output("prompt")],
        )

    @classmethod
    def execute(cls, prompt):
        return io.NodeOutput(prompt)


class RefPackStudioExtension(ComfyExtension):
    async def get_node_list(self):
        return [RefPackBuilder, MiniMaxH3ReferenceToVideoAutoCache, RefPackPrompt]


async def comfy_entrypoint():
    return RefPackStudioExtension()


WEB_DIRECTORY = "./web"

from server import PromptServer
from aiohttp import web
from .autocache import clear_cache
from . import forge_transfer

if getattr(PromptServer, "instance", None) is not None:
    @PromptServer.instance.routes.post("/refpack_studio/clear_cache")
    async def clear_autocache(request):
        clear_cache()
        return web.json_response({"ok": True})

    forge_transfer.register(PromptServer.instance)
