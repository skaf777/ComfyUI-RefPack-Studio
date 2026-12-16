"""Versioned safetensors storage, adapted from BExplains/ComfyUI-RefPacks storage.py."""
import json
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file


def save_pack(pack, destination):
    tensors = {}
    manifest = {k: v for k, v in pack.items() if k != "references"}
    manifest["references"] = []
    for i, entry in enumerate(pack["references"]):
        record = {k: v for k, v in entry.items() if k not in ("latent", "vision")}
        for field in ("latent", "vision"):
            key = f"references.{i}.{field}"
            tensors[key] = entry[field].detach().cpu().contiguous()
            record[field + "_key"] = key
        manifest["references"].append(record)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".refpack-", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        save_file(tensors, temporary, metadata={"manifest": json.dumps(manifest, ensure_ascii=False)})
        os.link(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return str(destination)


def load_pack(source):
    with safe_open(str(source), framework="pt", device="cpu") as file:
        raw = (file.metadata() or {}).get("manifest")
        if raw is None:
            raise ValueError("Not a RefPack Studio package.")
        manifest = json.loads(raw)
        if manifest.get("format") != "comfyui-refpack-studio" or manifest.get("version") != 1:
            raise ValueError("Unsupported RefPack Studio format or version.")
        entries = []
        for record in manifest["references"]:
            entry = dict(record)
            for field in ("latent", "vision"):
                entry[field] = file.get_tensor(entry.pop(field + "_key")).clone()
            entries.append(entry)
    manifest["references"] = entries
    return manifest
