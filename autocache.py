"""Per-reference disk cache for the native MiniMax H3 VAE path."""
import hashlib
import inspect
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
import weakref

import torch
from safetensors import SafetensorError

from .storage import load_pack, save_pack
from comfy_extras import nodes_minimax_h3
import comfy.sd
import comfy.ops
import comfy.utils
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE

CACHE_DIR = Path(__file__).resolve().parent / "cache"
MAX_CACHE_BYTES = 20 * 1024**3
CACHE_VERSION = 1
PATTERN = re.compile(r"^(image|video)_[0-9a-f]{64}\.safetensors$")
LOCK = threading.RLock()
EPOCH = 0
FINGERPRINTS = weakref.WeakKeyDictionary()


def _hash_tensor(digest, tensor):
    value = tensor.detach().to("cpu").contiguous()
    digest.update(json.dumps([list(value.shape), str(value.dtype)], separators=(",", ":")).encode())
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())


def vae_signature(vae):
    """Fingerprint immutable weights once per VAE object, rechecking tensor versions."""
    if type(vae) is not comfy.sd.VAE or type(vae.first_stage_model) is not MiniMaxH3VideoVAE:
        return None
    model = vae.first_stage_model
    patcher = vae.patcher
    if patcher.patches or patcher.object_patches:
        return None
    state = model.state_dict(keep_vars=True)
    state.update({"__buffer__." + name: value for name, value in model.named_buffers()})
    if not state:
        return None
    try:
        versions = tuple((name, id(tensor), tensor._version, str(tensor.dtype), tuple(tensor.shape))
                         for name, tensor in state.items())
    except RuntimeError:
        return None
    previous = FINGERPRINTS.get(vae)
    if previous is not None and previous[0] == versions:
        weights = previous[1]
    else:
        digest = hashlib.sha256()
        for name, tensor in sorted(state.items()):
            if tensor.device.type == "meta" or tensor.is_nested:
                return None
            digest.update(name.encode("utf-8") + b"\0")
            _hash_tensor(digest, tensor)
        weights = digest.hexdigest()
        FINGERPRINTS[vae] = (versions, weights)
    return {
        "weights": weights,
        "model": type(model).__module__ + "." + type(model).__qualname__,
        "vae": type(vae).__module__ + "." + type(vae).__qualname__,
        "dtype": str(vae.vae_dtype), "device": str(vae.device),
        "output_dtype": str(vae.vae_output_dtype()), "output_device": str(vae.output_device),
        "not_video": vae.not_video, "handles_tiling": vae.handles_tiling,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_allow_tf32": torch.backends.cudnn.conv.fp32_precision,
        "matmul_precision": torch.backends.cuda.matmul.fp32_precision,
        "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "hardware": str(torch.cuda.get_device_properties(vae.device)) if vae.device.type == "cuda" else str(vae.device),
        "model_settings": {name: getattr(model, name) for name in ("clip_length", "token_drop", "tiling", "tile_size", "tile_overlap_min", "still_frame", "vae_ratio", "vae_ratio_t")},
        "vae_source": hashlib.sha256(Path(inspect.getfile(type(model))).read_bytes()).hexdigest(),
        "comfy_vae_source": hashlib.sha256(Path(comfy.sd.__file__).read_bytes()).hexdigest(),
        "ops_source": hashlib.sha256(Path(comfy.ops.__file__).read_bytes()).hexdigest(),
    }


def _key(kind, frames, signature):
    digest = hashlib.sha256()
    profile = {"kind": kind, "version": CACHE_VERSION, "vae": signature,
               "native_source": hashlib.sha256(Path(nodes_minimax_h3.__file__).read_bytes()).hexdigest(),
               "upscale_source": hashlib.sha256(Path(comfy.utils.__file__).read_bytes()).hexdigest()}
    digest.update(json.dumps(profile, sort_keys=True, separators=(",", ":")).encode())
    _hash_tensor(digest, frames)
    return digest.hexdigest()


def _tensor_digest(tensor):
    digest = hashlib.sha256()
    _hash_tensor(digest, tensor)
    return digest.hexdigest()


def _valid(entry, frames, kind):
    latent, vision = entry["latent"], entry["vision"]
    expected = frames if kind == "image" else frames[::nodes_minimax_h3.FPS // 2]
    return (latent.ndim == 5 and latent.shape[0] == 1 and latent.shape[1] == 24
            and latent.is_floating_point() and vision.dtype == frames.dtype
            and vision.shape == expected.shape and torch.equal(vision, expected.detach().cpu())
            and entry["latent_hash"] == _tensor_digest(latent))


def clear_cache():
    global EPOCH
    with LOCK:
        if CACHE_DIR.exists():
            for path in CACHE_DIR.iterdir():
                if path.is_file() and PATTERN.fullmatch(path.name):
                    path.unlink()
        EPOCH += 1


def _prune():
    files = [p for p in CACHE_DIR.iterdir() if p.is_file() and PATTERN.fullmatch(p.name)]
    files.sort(key=lambda p: p.stat().st_mtime_ns)
    total = sum(p.stat().st_size for p in files)
    for path in files:
        if total <= MAX_CACHE_BYTES:
            break
        size = path.stat().st_size
        path.unlink(missing_ok=True)
        total -= size


def synchronize(device):
    if device is not None and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def cached_encode(vae, kind, frames, signature, metrics):
    start = time.perf_counter()
    key = _key(kind, frames, signature)
    metrics["hashing"] += time.perf_counter() - start
    path = CACHE_DIR / f"{kind}_{key}.safetensors"
    with LOCK:
        start = time.perf_counter()
        if path.exists():
            try:
                pack = load_pack(path)
                entry = pack["references"][0]
                if pack.get("cache_key") != key or not _valid(entry, frames, kind):
                    raise ValueError("Invalid cache entry")
                latent = entry["latent"].to(vae.output_device)
                os.utime(path, None)
                metrics["disk"] += time.perf_counter() - start
                return latent, "HIT"
            except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, SafetensorError) as error:
                logging.warning("[AutoCache] Discarding invalid cache entry: %s", error)
                try:
                    path.unlink(missing_ok=True)
                except OSError as remove_error:
                    logging.warning("[AutoCache] Could not remove invalid entry: %s", remove_error)
        metrics["disk"] += time.perf_counter() - start
        synchronize(vae.device)
        start = time.perf_counter()
        latent = vae.encode(frames)
        synchronize(vae.device)
        metrics["vae"] += time.perf_counter() - start
        if latent.ndim != 5 or latent.shape[0] != 1 or latent.shape[1] != 24:
            return latent, "BYPASS"
        pack = {"format": "comfyui-refpack-studio", "version": 1, "cache_key": key,
                "references": [{"kind": kind, "vision": frames if kind == "image" else frames[::nodes_minimax_h3.FPS // 2],
                                "latent": latent, "latent_hash": _tensor_digest(latent)}]}
        try:
            save_pack(pack, path)
            _prune()
        except FileExistsError:
            pass
        except OSError as error:
            logging.warning("[AutoCache] Could not write cache: %s", error)
            return latent, "BYPASS"
        return latent, "UPDATED"
