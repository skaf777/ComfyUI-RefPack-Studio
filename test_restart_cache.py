"""Optional two-process test using the locally installed H3 video VAE."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
if len(sys.argv) == 1:
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        env = os.environ.copy()
        env["REFPACK_TEST_CACHE"] = folder
        for expected in ("UPDATED", "HIT"):
            result = subprocess.run([sys.executable, __file__, expected], env=env, text=True, capture_output=True, check=True)
            print(result.stdout.strip(), flush=True)
    sys.exit(0)

import importlib.util
sys.path.insert(0, str(ROOT.parents[1]))
spec = importlib.util.spec_from_file_location("refpack_studio", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
import torch
import comfy.sd
import comfy.utils
from refpack_studio import autocache
from refpack_studio.auto_node import MiniMaxH3ReferenceToVideoAutoCache as Auto

class Clip:
    def tokenize(self, prompt, minimax_ref_items): return None
    def encode_from_tokens_scheduled(self, tokens): return [[torch.zeros(1), {}]]

with torch.inference_mode():
    weights = comfy.utils.load_torch_file(os.environ["REFPACK_H3_VAE"], safe_load=True)
    vae = comfy.sd.VAE(sd=weights)
    del weights
    autocache.CACHE_DIR = Path(os.environ["REFPACK_TEST_CACHE"])
    image = torch.full((1, 64, 64, 3), 0.5)
    out = Auto.execute(Clip(), "restart", 64, 64, 5, "max", vae, None, {"ref_image_0": image})
    report = out.ui["text"][0]
    print(report, flush=True)
    assert sys.argv[1] in report
