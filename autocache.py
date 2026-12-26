"""Per-reference disk cache for the native MiniMax H3 VAE path."""
import hashlib
import inspect
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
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
CACHE_VERSION = 2
PATTERN = re.compile(r"^(image|video)_[0-9a-f]{64}\.safetensors$")
LOCK = threading.RLock()
EPOCH = 0
FINGERPRINTS = weakref.WeakKeyDictionary()
PARALLEL_HASH_BYTES = 32 * 1024**2


class CacheBypass(RuntimeError):
    """Raised when a VAE cannot be fingerprinted safely."""


def _hash_tensor(digest, tensor):
    value = tensor.detach().to("cpu").contiguous()
    digest.update(json.dumps([list(value.shape), str(value.dtype)], separators=(",", ":")).encode())
    digest.update(memoryview(value.reshape(-1).view(torch.uint8).numpy()))


def _tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def _weights_digest(items):
    def digest_item(item):
        name, tensor = item
        digest = hashlib.sha256()
        digest.update(name.encode("utf-8") + b"\0")
        _hash_tensor(digest, tensor)
        return digest.digest()

    total = sum(_tensor_bytes(tensor) for _, tensor in items)
    workers = min(8, os.cpu_count() or 1, len(items))
    if workers > 1 and total >= PARALLEL_HASH_BYTES:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pieces = list(pool.map(digest_item, items))
    else:
        pieces = [digest_item(item) for item in items]
    digest = hashlib.sha256(b"comfyui-refpack-weights-v2\0")
    for piece in pieces:
        digest.update(piece)
    return digest.hexdigest()


def vae_source_path(vae):
    """Best-effort source file from the stock VAE patcher reload factory."""
    patcher = getattr(vae, "patcher", None)
    init = getattr(patcher, "cached_patcher_init", None)
    if not isinstance(init, (tuple, list)) or len(init) < 2:
        return None
    args = init[1]
    if not isinstance(args, (tuple, list)):
        return None
    for value in args:
        if not isinstance(value, (str, os.PathLike)):
            continue
        try:
            path = Path(value)
            if path.is_file():
                return str(path.resolve())
        except (OSError, ValueError):
            continue
    return None


def vae_signature(vae):
    """Fingerprint immutable weights once per execution, rechecking tensor versions when possible."""
    if type(vae) is not comfy.sd.VAE:
        raise CacheBypass("unsupported VAE class {} (expected comfy.sd.VAE)".format(
            type(vae).__module__ + "." + type(vae).__qualname__))
    model = getattr(vae, "first_stage_model", None)
    if type(model) is not MiniMaxH3VideoVAE:
        raise CacheBypass("unsupported first_stage_model {} (expected MiniMaxH3VideoVAE)".format(
            "None" if model is None else type(model).__module__ + "." + type(model).__qualname__))
    patcher = getattr(vae, "patcher", None)
    if patcher is None:
        raise CacheBypass("VAE has no patcher")
    problems = []
    for attr, label in (("patches", "model patches"), ("object_patches", "object patches"),
                        ("weight_wrapper_patches", "weight wrappers"),
                        ("hook_patches", "hook patches"), ("additional_models", "additional models")):
        value = getattr(patcher, attr, None)
        if value:
            size = len(value) if hasattr(value, "__len__") else 1
            problems.append(f"{label}: {size}")
    if problems:
        raise CacheBypass("VAE patcher has unsupported modifications ({})".format(", ".join(problems)))
    state = model.state_dict(keep_vars=True)
    state.update({"__buffer__." + name: value for name, value in model.named_buffers()})
    if not state:
        raise CacheBypass("VAE state dict is empty")
    has_inference = False
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise CacheBypass("VAE state entry '{}' is not a tensor".format(name))
        if tensor.device.type == "meta":
            raise CacheBypass("VAE tensor '{}' is on the meta device".format(name))
        if tensor.is_nested:
            raise CacheBypass("VAE tensor '{}' is nested".format(name))
        if tensor.layout != torch.strided:
            raise CacheBypass("VAE tensor '{}' has unsupported layout {}".format(name, tensor.layout))
        if tensor.is_inference():
            has_inference = True
    items = sorted(state.items())
    if has_inference:
        # Inference tensors have no version counter; hash their current contents on every execution.
        FINGERPRINTS.pop(vae, None)
        weights = _weights_digest(items)
    else:
        try:
            versions = tuple((name, id(tensor), tensor._version, str(tensor.dtype), tuple(tensor.shape))
                             for name, tensor in items)
        except RuntimeError as error:
            raise CacheBypass("VAE tensor versions are unavailable: {}".format(error)) from error
        with LOCK:
            previous = FINGERPRINTS.get(vae)
            if previous is not None and previous[0] == versions:
                weights = previous[1]
            else:
                weights = _weights_digest(items)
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


def cached_encode(vae, kind, frames, signature, metrics, encode=None):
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
        latent = (vae.encode if encode is None else encode)(frames)
        synchronize(vae.device)
        metrics["vae"] += time.perf_counter() - start
        if latent.ndim != 5 or latent.shape[0] != 1 or latent.shape[1] != 24:
            logging.warning("[AutoCache] VAE returned unexpected latent shape %s; cache entry not saved", tuple(latent.shape))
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
