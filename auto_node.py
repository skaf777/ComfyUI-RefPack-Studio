"""AutoCache adapter around the installed native H3 conditioning node."""
import logging
import time

import torch
from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

from . import autocache
from . import previs_control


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


class MiniMaxH3ReferenceToVideoAutoCache(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        schema = MiniMaxH3ReferenceToVideo.define_schema()
        schema.node_id = "MiniMaxH3ReferenceToVideoAutoCache"
        schema.display_name = "MiniMax H3 Reference to Video AutoCache"
        schema.outputs = [io.Conditioning.Output("positive"), io.Latent.Output("latent"), io.Model.Output("model", display_name="MODEL")]
        schema.inputs.append(io.Boolean.Input("auto_cache", display_name="Auto Cache", default=True))
        schema.inputs.extend([
            io.Combo.Input("previs_mode", options=["OFF", "BLUR", "NOISE", "SMOOTH", "SPATIAL_ONLY"], default="OFF"),
            io.Float.Input("previs_strength", default=0.40, min=0.0, max=1.0, step=0.05),
            io.Int.Input("blur_factor", default=4, min=2, max=8),
            io.Int.Input("smooth_radius", default=2, min=1, max=4),
            io.Int.Input("noise_seed", default=0, min=0, max=2**63-1),
            io.Model.Input("model", optional=True),
        ])
        return schema

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return autocache.EPOCH

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None, auto_cache=True,
                previs_mode="OFF", previs_strength=0.40, blur_factor=4, smooth_radius=2, noise_seed=0, model=None):
        start = time.perf_counter()
        previs_control.validate(previs_mode, previs_strength, blur_factor, smooth_radius, noise_seed)
        noise_limit_notice = None
        if previs_mode == "NOISE" and previs_strength > 0.8:
            noise_limit_notice = f"NOISE strength requested: {previs_strength:g}; applied: 0.8 (maximum)"
            logging.warning("[AutoCache] %s", noise_limit_notice)
            previs_strength = 0.8
        mode = previs_mode if previs_strength > 0 else "OFF"
        if mode != "OFF":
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
                signature = autocache.vae_signature(vae)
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
        if vae is not None:
            actual_vae = _VAEAdapter(vae, refs, signature, metrics, status, mode, previs_strength, blur_factor, smooth_radius, noise_seed)
        else:
            actual_vae = None
            status = [f"{label}: NO VAE" for _, label in refs]
        actual_clip = _ClipAdapter(clip, metrics, mode, previs_strength)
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
        return io.NodeOutput(*native_output.result, model, ui={"text": [report]})
