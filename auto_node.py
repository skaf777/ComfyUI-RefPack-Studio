"""AutoCache adapter around the installed native H3 conditioning node."""
import logging
import re
import sys
import time
from functools import partial
from importlib import import_module
from pathlib import Path

import torch
import folder_paths
from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo, align_frame_count

from . import autocache
from . import previs_control

# An unresolved lazy link is passed as None. An unwired socket is omitted.
_UNWIRED = object()


def _reference_encoder(vae):
    """Resolve only the wrapper exported by the registered CrispVAE loader."""
    if type(vae).__name__ != "CrispVAEWrapper":
        return vae
    # ComfyUI imports custom nodes under installation-specific module names.
    registry = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", {})
    loader = registry.get("MiniMaxH3CrispVAELoader")
    module = sys.modules.get(getattr(loader, "__module__", ""))
    if module is None or type(vae) is not getattr(module, "CrispVAEWrapper", None):
        return vae
    if "encode" in vars(vae) or "_encoder" in vars(vae):
        raise autocache.CacheBypass("CrispVAE encoding was overridden")
    encoder = vars(vae).get("_enc_vae")
    if encoder is None:
        raise autocache.CacheBypass("CrispVAE has no H3 encoder. Select a crispvae_enc file.")
    return encoder


class _VAEAdapter:
    def __init__(self, vae, references, signature, metrics, status, mode="OFF", strength=0, factor=4, radius=2, seed=0):
        self.vae = vae
        self.references = iter(references)
        self.signature = signature
        self.metrics = metrics
        self.status = status
        self.mode, self.strength, self.factor, self.radius = mode, strength, factor, radius
        self.seed = seed
        self.video_seen = False
        self.previs_report = []

    def encode(self, frames):
        kind, label = next(self.references)
        selected = kind == "video" and not self.video_seen
        if kind == "video":
            self.video_seen = True
        if selected and self.mode == "SMOOTH":
            frames = previs_control.smooth_video_rgb(frames, self.strength, self.radius)
            self.previs_report = [f"Previs: SMOOTH | {label} | strength={self.strength:.2f} | radius={self.radius} | sigma_color=0.08 | chunk=8",
                                  f"VAE RGB: {list(frames.shape)} | cache keyed by filtered pixels"]
        if self.signature is None:
            autocache.synchronize(getattr(self.vae, "device", None))
            start = time.perf_counter()
            latent = self.vae.encode(frames)
            autocache.synchronize(getattr(self.vae, "device", None))
            self.metrics["vae"] += time.perf_counter() - start
            state = "BYPASS"
        else:
            latent, state = autocache.cached_encode(self.vae, kind, frames, self.signature, self.metrics)
        self.status.append(f"{label}: {state}")
        if selected and self.mode == "BLUR":
            before = list(latent.shape)
            latent = previs_control.blur_video_latent(latent, self.strength, self.factor)
            self.previs_report = [f"Previs: BLUR | {label} | strength={self.strength:.2f} | factor={self.factor}",
                                  f"Video latent: {before} -> {list(latent.shape)}"]
        elif selected and self.mode == "NOISE":
            latent = previs_control.noise_video_latent(latent, self.strength, self.seed)
            self.previs_report = [f"Previs: NOISE (experimental) | {label} | strength={self.strength:.2f} | seed={self.seed}",
                                  f"Video latent: {list(latent.shape)} | H3 timestep modulation unchanged"]
        return latent


class _ClipAdapter:
    def __init__(self, clip, metrics, mode="OFF", strength=0):
        self.clip = clip
        self.metrics = metrics
        self.mode = mode
        self.strength = strength
        self.video_modified = False
        self.device = getattr(getattr(clip, "patcher", None), "load_device", None)

    def tokenize(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            if self.mode == "SPATIAL_ONLY" and self.strength > 0:
                items = list(kwargs.get("minimax_ref_items") or [])
                for index, item in enumerate(items):
                    if item.get("type") == "video":
                        item = item.copy()
                        frames = item["data"]
                        item["data"] = torch.lerp(frames, torch.full_like(frames, 0.5), self.strength)
                        items[index] = item
                        kwargs["minimax_ref_items"] = items
                        self.video_modified = True
                        break
                else:
                    raise ValueError("SPATIAL_ONLY could not locate Video 1 in the Qwen presentation")
            return self.clip.tokenize(*args, **kwargs)
        finally:
            self.metrics["qwen"] += time.perf_counter() - start

    def encode_from_tokens_scheduled(self, *args, **kwargs):
        autocache.synchronize(self.device)
        start = time.perf_counter()
        try:
            return self.clip.encode_from_tokens_scheduled(*args, **kwargs)
        finally:
            autocache.synchronize(self.device)
            self.metrics["qwen"] += time.perf_counter() - start


NATIVE_FILTERS = ["OFF", "BLUR", "NOISE", "SMOOTH", "SPATIAL_ONLY"]


def effective_mode(previs_mode, previs_source):
    if previs_source is None:
        return previs_mode
    if previs_source == "Mundo":
        return "MUNDO"
    if previs_source in ("Clay", "WorldRender"):
        return "OFF" if previs_mode == "MUNDO" else previs_mode
    raise ValueError(f"Unknown H3 previs source: {previs_source}")


class MiniMaxH3ReferenceToVideoAutoCache(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        schema = MiniMaxH3ReferenceToVideo.define_schema()
        schema.node_id = "MiniMaxH3ReferenceToVideoAutoCache"
        schema.display_name = "MiniMax H3 Reference to Video AutoCache"
        # A Mundo prompt can bind Picture 9 with gaps before it. Keep the nine
        # socket names stable even when an intermediate photo is unplugged.
        pictures = next(i for i in schema.inputs if i.id == "ref_images")
        pictures.template = io.Autogrow.TemplateNames(
            io.Image.Input("ref_image", optional=True), pictures.template.names, min=len(pictures.template.names))
        schema.outputs = [io.Conditioning.Output("positive"), io.Latent.Output("latent"), io.Model.Output("model", display_name="MODEL"),
                          io.Sampler.Output("sampler", display_name="SAMPLER"),
                          io.Sigmas.Output("sigmas", display_name="SIGMAS")]
        files = [f for f in folder_paths.get_filename_list("loras")
                 if f.lower().endswith(".safetensors") and "mundo" in Path(f).name.lower()]
        default = next((f for f in files if Path(f).name.lower() == "mundo_lora.safetensors"), None)
        choices = files or ["mundo_lora.safetensors"]
        schema.inputs.append(io.Boolean.Input("auto_cache", display_name="Auto Cache", default=True))
        schema.inputs.extend([
            io.Combo.Input("previs_mode", options=[*NATIVE_FILTERS, "MUNDO"], default="OFF",
                           tooltip="MUNDO uses ref_video_0 + MUNDO_DATA, source-numbered pictures and the Mundo sampler. Width, height and length set the output."),
            io.Float.Input("previs_strength", default=0.40, min=0.0, max=1.0, step=0.05),
            io.Int.Input("blur_factor", default=4, min=2, max=8),
            io.Int.Input("smooth_radius", default=2, min=1, max=4),
            io.Int.Input("noise_seed", default=0, min=0, max=2**63-1),
            io.Model.Input("model", optional=True),
            io.Custom("MUNDO_DATA").Input("mundo_data", display_name="MUNDO_DATA", optional=True, lazy=True,
                                          tooltip="Connect MUNDO_DATA from the node supplying ref_video_0."),
            io.Combo.Input("mundo_lora", display_name="Mundo LoRA", options=choices, default=default or choices[0], optional=True),
            io.Float.Input("mundo_strength", display_name="Mundo LoRA strength", default=1.0, min=0.0, max=2.0, step=0.05, optional=True,
                           tooltip="Scales the adapter and its subject reference embedding together. 0 bypasses both; 1 uses the trained weights."),
            io.Sampler.Input("native_sampler", optional=True, lazy=True, tooltip="Sampler for every mode except MUNDO. Existing native workflows can keep their direct sampler connection."),
            io.Sigmas.Input("native_sigmas", optional=True, lazy=True, tooltip="Scheduler output for every mode except MUNDO."),
            io.String.Input("previs_source", display_name="Previs source", optional=True, force_input=True,
                            tooltip="Optional Branch selection: Clay, WorldRender or Mundo."),
        ])
        return schema

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        if ("previs_source" in kwargs or kwargs.get("previs_mode", "OFF") in ("MUNDO", None)) and kwargs.get("mundo_strength", 1.0) and kwargs.get("mundo_lora"):
            path = folder_paths.get_full_path("loras", kwargs["mundo_lora"])
            if path:
                stat = Path(path).stat()
                return (autocache.EPOCH, path, stat.st_mtime_ns, stat.st_size)
        return autocache.EPOCH

    @classmethod
    def validate_inputs(cls, mundo_lora=None):
        # Only the active Mundo branch needs a checkpoint. It validates the
        # registered path and checkpoint contents at the point of use.
        return True

    @classmethod
    def check_lazy_status(cls, previs_mode="OFF", previs_source=None, **kwargs):
        previs_mode = effective_mode(previs_mode, previs_source)
        names = ("mundo_data",) if previs_mode == "MUNDO" else ("native_sampler", "native_sigmas")
        return [name for name in names if name in kwargs and kwargs[name] is None]

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None, auto_cache=True,
                previs_mode="OFF", previs_strength=0.40, blur_factor=4, smooth_radius=2, noise_seed=0, model=None,
                mundo_data=_UNWIRED, mundo_lora=None, mundo_strength=1.0, native_sampler=None, native_sigmas=None,
                previs_source=None):
        start = time.perf_counter()
        previs_mode = effective_mode(previs_mode, previs_source)
        mundo = previs_mode == "MUNDO"
        if not mundo:
            previs_control.validate(previs_mode, previs_strength, blur_factor, smooth_radius, noise_seed)
        noise_limit_notice = None
        if previs_mode == "NOISE" and previs_strength > 0.8:
            noise_limit_notice = f"NOISE strength requested: {previs_strength:g}; applied: 0.8 (maximum)"
            logging.warning("[AutoCache] %s", noise_limit_notice)
            previs_strength = 0.8
        mode = previs_mode if mundo or previs_strength > 0 else "OFF"
        if mode != "OFF" and not mundo:
            if not any(value is not None for value in (ref_videos or {}).values()):
                raise ValueError(f"{mode} requires a connected Video 1")
            if vae is None:
                raise ValueError(f"{mode} requires a connected video VAE")
        metrics = {"hashing": 0.0, "disk": 0.0, "vae": 0.0, "qwen": 0.0}
        status = []
        refs = []
        for kind, group, title in (("image", ref_images or {}, "Picture"), ("video", ref_videos or {}, "Video")):
            ordinal = 0
            for name, value in group.items():
                if value is not None:
                    ordinal += 1
                    refs.append((kind, f"{title} {ordinal} ({name})"))
        signature = None
        bypass_reason = None
        if auto_cache and vae is not None and refs:
            t = time.perf_counter()
            try:
                # Fingerprint and encode with the same object. Preserve the wrapper
                # on validation failure and leave the separate Mundo path alone.
                encoder = vae if mundo else _reference_encoder(vae)
                signature = autocache.vae_signature(encoder)
                vae = encoder
            except autocache.CacheBypass as error:
                bypass_reason = str(error)
                logging.warning("[AutoCache] Cache disabled: %s", bypass_reason)
            except (AttributeError, TypeError, RuntimeError, OSError, ValueError) as error:
                bypass_reason = f"{type(error).__name__}: {error}"
                logging.warning("[AutoCache] Cannot fingerprint VAE; running without disk cache: %s", error)
            metrics["hashing"] += time.perf_counter() - t
        elif auto_cache and vae is None and refs:
            bypass_reason = "no VAE connected"
            logging.warning("[AutoCache] Cache disabled: %s", bypass_reason)
        elif auto_cache and not refs:
            bypass_reason = "no visual references connected"
            logging.info("[AutoCache] Cache disabled: %s", bypass_reason)
        if mundo:
            import nodes
            provider = nodes.NODE_CLASS_MAPPINGS.get("SpatialDirectorMundoPrevis")
            if provider is None:
                raise ValueError("MUNDO requires SpatialDirector Mundo Previs. Enable the SpatialDirector pack.")
            pipeline = import_module(".pipeline", provider.__module__.rpartition(".")[0])
            encode = partial(pipeline.conditioning.posterior, vae)

            def encode_reference(kind, label, frames):
                if signature is None:
                    latent, state = encode(frames), "BYPASS"
                else:
                    # The native VAE encodes the same pixels differently. Mundo samples
                    # the posterior with a private seed and performs an fp16 round trip.
                    profile = {"vae": signature, "encoder": "mundo-posterior-seed42-fp16-v1"}
                    latent, state = autocache.cached_encode(vae, kind, frames, profile, metrics, encode)
                status.append(f"{label}: {state}")
                return latent

            pictures = {f"picture_{int(k.rsplit('_', 1)[1]) + 1}": v
                        for k, v in (ref_images or {}).items() if v is not None}
            branch, positive, latent, sampler, sigmas = pipeline.prepare(
                model, clip, vae, (ref_videos or {}).get("ref_video_0"), None if mundo_data is _UNWIRED else mundo_data, prompt,
                pictures, mundo_lora, mundo_strength, encode_reference, width=width, height=height, length=length)
            report_lines = [f"MUNDO | {width}x{height} | {align_frame_count(max(5, length))} frames | 24 fps", f"LoRA: {mundo_lora} | strength={mundo_strength:g}" if mundo_strength else "LoRA: OFF",
                            "CACHE ACTIVE" if signature is not None else f"CACHE BYPASSED: {bypass_reason}" if bypass_reason else "CACHE OFF", *status]
            unused = [k for k, v in (ref_videos or {}).items() if k != "ref_video_0" and v is not None]
            unused.extend(k for group in (ref_video_audios, ref_audios) for k, v in (group or {}).items() if v is not None)
            if unused:
                report_lines.append("Inactive references in MUNDO: " + ", ".join(unused))
            report = "\n".join(report_lines)
            logging.info("[AutoCache] %s", report.replace("\n", "; "))
            return io.NodeOutput(positive, latent, branch, sampler, sigmas, ui={"text": [report]})
        if vae is not None:
            actual_vae = _VAEAdapter(vae, refs, signature, metrics, status, mode, previs_strength, blur_factor, smooth_radius, noise_seed)
        else:
            actual_vae = None
            status = [f"{label}: NO VAE" for _, label in refs]
        actual_clip = _ClipAdapter(clip, metrics, mode, previs_strength)
        if mundo_data is not _UNWIRED:
            # Keep authored scene picture numbers when switching a Mundo graph
            # to native H3, which numbers only connected images in input order.
            connected = [name for name, image in (ref_images or {}).items() if image is not None]
            numbers = {int(name.rsplit("_", 1)[1]) + 1: i for i, name in enumerate(connected, 1)}

            def native_picture(match):
                source = int(match[1])
                if source not in numbers:
                    raise ValueError(f"Prompt uses unconnected Picture {source}")
                return f"<Picture {numbers[source]}>"

            prompt = re.sub(r"<Picture\s+(\d+)>", native_picture, prompt, flags=re.I)
        native_output = MiniMaxH3ReferenceToVideo.execute(
            actual_clip, prompt, width, height, length, ref_image_size,
            actual_vae, audio_vae, ref_images, ref_videos, ref_video_audios, ref_audios,
        )
        hits = sum(line.endswith("HIT") for line in status)
        updates = sum(line.endswith(("UPDATED", "BYPASS")) for line in status)
        state = "CACHE ACTIVE" if signature is not None else "CACHE OFF" if not auto_cache else "CACHE BYPASSED"
        report_lines = [state]
        if bypass_reason is not None:
            report_lines.append(f"Reason: {bypass_reason}")
        report_lines.extend(status)
        report_lines.append(f"Reused: {hits}   Encoded: {updates}")
        if noise_limit_notice is not None:
            report_lines.append(noise_limit_notice)
        if mode == "SPATIAL_ONLY":
            if not actual_vae.video_seen or not actual_clip.video_modified:
                raise ValueError("SPATIAL_ONLY could not locate Video 1 in the VAE and Qwen paths")
            spatial_report = ["SPATIAL_ONLY ACTIVE", "Video 1 VAE: UNCHANGED",
                              f"Video 1 Qwen: RGB blend toward 0.5 | strength={previs_strength:.2f}",
                              "Picture references: UNCHANGED", "Audio references: UNCHANGED"]
            report_lines.extend(spatial_report)
            for line in spatial_report:
                logging.info("[AutoCache] %s", line)
        elif mode != "OFF":
            if not actual_vae.video_seen or not actual_vae.previs_report:
                raise ValueError(f"{mode} could not locate Video 1 in the native VAE calls")
            report_lines.extend(actual_vae.previs_report)
            report_lines.append("Other references, Qwen presentation and timing: unchanged")
        report = "\n".join(report_lines)
        elapsed = time.perf_counter() - start
        image_total = sum(kind == "image" for kind, _ in refs)
        video_total = len(refs) - image_total
        image_hits = sum(line.startswith("Picture ") and line.endswith("HIT") for line in status)
        video_hits = sum(line.startswith("Video ") and line.endswith("HIT") for line in status)
        source = autocache.vae_source_path(vae) if signature is not None else None
        logging.info("[AutoCache] Images %s/%s cached; Videos %s/%s cached; VAE source %s; Hashing %.3fs; Disk %.3fs; VAE %.3fs; Qwen %.3fs; Total %.3fs",
                     image_hits, image_total, video_hits, video_total, source or "in-memory", metrics["hashing"], metrics["disk"], metrics["vae"], metrics["qwen"], elapsed)
        logging.info("[AutoCache] %s", report.replace("\n", "; "))
        sampler = native_sampler if native_sampler is not None else ExecutionBlocker("Connect native_sampler to use AutoCache's SAMPLER output in native mode.")
        sigmas = native_sigmas if native_sigmas is not None else ExecutionBlocker("Connect native_sigmas to use AutoCache's SIGMAS output in native mode.")
        return io.NodeOutput(*native_output.result, model, sampler, sigmas, ui={"text": [report]})
