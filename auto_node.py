"""AutoCache adapter around the installed native H3 conditioning node."""
import logging
import time

from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

from . import autocache


class _VAEAdapter:
    def __init__(self, vae, references, signature, metrics, status):
        self.vae = vae
        self.references = iter(references)
        self.signature = signature
        self.metrics = metrics
        self.status = status

    def encode(self, frames):
        kind, label = next(self.references)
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
        return latent


class _ClipAdapter:
    def __init__(self, clip, metrics):
        self.clip = clip
        self.metrics = metrics
        self.device = getattr(getattr(clip, "patcher", None), "load_device", None)

    def tokenize(self, *args, **kwargs):
        start = time.perf_counter()
        try:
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
        schema.outputs = [io.Conditioning.Output("positive"), io.Latent.Output("latent")]
        schema.inputs.append(io.Boolean.Input("auto_cache", display_name="Auto Cache", default=True))
        return schema

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return autocache.EPOCH

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None, auto_cache=True):
        start = time.perf_counter()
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
        if auto_cache and vae is not None and refs:
            t = time.perf_counter()
            try:
                signature = autocache.vae_signature(vae)
            except (AttributeError, TypeError, RuntimeError, OSError, ValueError) as error:
                logging.warning("[AutoCache] Cannot fingerprint VAE; running without disk cache: %s", error)
            metrics["hashing"] += time.perf_counter() - t
        if vae is not None:
            actual_vae = _VAEAdapter(vae, refs, signature, metrics, status)
        else:
            actual_vae = None
            status = [f"{label}: NO VAE" for _, label in refs]
        native_output = MiniMaxH3ReferenceToVideo.execute(
            _ClipAdapter(clip, metrics), prompt, width, height, length, ref_image_size,
            actual_vae, audio_vae, ref_images, ref_videos, ref_video_audios, ref_audios,
        )
        hits = sum(line.endswith("HIT") for line in status)
        updates = sum(line.endswith(("UPDATED", "BYPASS")) for line in status)
        state = "CACHE ACTIVE" if signature is not None else "CACHE OFF" if not auto_cache else "CACHE BYPASSED"
        report = "\n".join([state, *status, f"Reused: {hits}   Encoded: {updates}"])
        elapsed = time.perf_counter() - start
        image_total = sum(kind == "image" for kind, _ in refs)
        video_total = len(refs) - image_total
        image_hits = sum(line.startswith("Picture ") and line.endswith("HIT") for line in status)
        video_hits = sum(line.startswith("Video ") and line.endswith("HIT") for line in status)
        logging.info("[AutoCache] Images %s/%s cached; Videos %s/%s cached; Hashing %.3fs; Disk %.3fs; VAE %.3fs; Qwen %.3fs; Total %.3fs",
                     image_hits, image_total, video_hits, video_total, metrics["hashing"], metrics["disk"], metrics["vae"], metrics["qwen"], elapsed)
        logging.info("[AutoCache] %s", report.replace("\n", "; "))
        return io.NodeOutput(*native_output.result, ui={"text": [report]})
