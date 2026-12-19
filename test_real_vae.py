import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
spec = importlib.util.spec_from_file_location("refpack_studio", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

import torch
import comfy.sd
import comfy.utils
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
from refpack_studio.auto_node import MiniMaxH3ReferenceToVideoAutoCache as Auto
from refpack_studio import autocache


class Clip:
    def tokenize(self, prompt, minimax_ref_items):
        self.items = minimax_ref_items
        return None
    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1), {}]]


with torch.inference_mode():
    start = time.perf_counter()
    weights, metadata = comfy.utils.load_torch_file(os.environ["REFPACK_H3_VAE"], safe_load=True, return_metadata=True)
    vae = comfy.sd.VAE(sd=weights, metadata=metadata)
    del weights
    print(f"VAE loaded in {time.perf_counter()-start:.2f}s: {type(vae.first_stage_model).__name__}", flush=True)
    signature = autocache.vae_signature(vae)
    assert signature is not None and signature["weights"]
    image = torch.rand(1, 64, 64, 3)
    refs = {"ref_image_0": image}
    video = {"ref_video_0": torch.rand(5, 64, 64, 3)}
    clip = Clip()
    start = time.perf_counter()
    native = MiniMaxH3ReferenceToVideo.execute(clip, "hello", 64, 64, 5, "max", vae, None, refs, video)
    print(f"Native: {time.perf_counter()-start:.2f}s", flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        autocache.CACHE_DIR = Path(temp)
        t = time.perf_counter()
        first = Auto.execute(Clip(), "hello", 64, 64, 5, "max", vae, None, refs, video)
        print(f"Cold AutoCache: {time.perf_counter()-t:.2f}s {first.ui['text']}", flush=True)
        t = time.perf_counter()
        second = Auto.execute(Clip(), "changed", 64, 64, 5, "max", vae, None, refs, video)
        print(f"Warm AutoCache: {time.perf_counter()-t:.2f}s {second.ui['text']}", flush=True)
        a = native[0][0][1]["minimax_refs"][0]["latent"]
        b = first[0][0][1]["minimax_refs"][0]["latent"]
        c = second[0][0][1]["minimax_refs"][0]["latent"]
        print(f"native/cold exact={torch.equal(a,b)} cold/warm exact={torch.equal(b,c)} dtype={a.dtype} shape={tuple(a.shape)}", flush=True)
        assert torch.equal(a, b) and torch.equal(b, c)
        assert "HIT" in second.ui["text"][0]
        va = native[0][0][1]["minimax_refs"][1]["latent"]
        vb = first[0][0][1]["minimax_refs"][1]["latent"]
        vc = second[0][0][1]["minimax_refs"][1]["latent"]
        print(f"video native/cold exact={torch.equal(va,vb)} cold/warm exact={torch.equal(vb,vc)} shape={tuple(va.shape)}", flush=True)
        assert torch.equal(va, vb) and torch.equal(vb, vc)
