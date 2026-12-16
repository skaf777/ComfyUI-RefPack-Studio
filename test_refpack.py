import importlib.util
import json
from pathlib import Path
import sys
import unittest
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
sys.argv = [sys.argv[0], "--cpu"]
spec = importlib.util.spec_from_file_location("refpack_studio", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

import torch
from safetensors import safe_open
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo


class FakeVAE:
    first_stage_model = object()

    def __init__(self):
        self.inputs = []

    def encode(self, frames):
        self.inputs.append(frames.clone())
        # Distinct values and model-shaped output make ordering and serialization observable.
        t = 2 if len(frames) <= 5 else ((len(frames) - 5) // 17) * 5 + 2
        return frames.mean().expand(1, 24, t, frames.shape[1] // 16, frames.shape[2] // 16).clone()


class FakeClip:
    def tokenize(self, prompt, minimax_ref_items):
        self.items = minimax_ref_items
        return None

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1), {}]]


class BuilderTest(unittest.TestCase):
    def test_native_and_roundtrip(self):
        pictures = {"Picture 10": torch.rand(1, 71, 103, 3), "Picture 2": torch.rand(2, 55, 87, 3)}
        videos = {"Video 9": torch.rand(31, 48, 80, 3), "Video 3": torch.rand(23, 64, 96, 3)}
        for size in ("max", "match"):
            with self.subTest(size=size):
                name = "test_" + uuid.uuid4().hex
                vae = FakeVAE()
                path = Path(module.RefPackBuilder.execute(vae, name, size, 64, 64, 22, pictures, videos)[0])
                try:
                    from refpack_studio.storage import load_pack
                    loaded = load_pack(path)
                    native_vae, clip = FakeVAE(), FakeClip()
                    out = MiniMaxH3ReferenceToVideo.execute(clip, "", 64, 64, 22, size, native_vae, None,
                        {"ref_image_0": pictures["Picture 2"], "ref_image_1": pictures["Picture 10"]},
                        {"ref_video_0": videos["Video 3"], "ref_video_1": videos["Video 9"]})
                    blocks = out[0][0][1]["minimax_refs"]
                    entries = loaded["references"]
                    self.assertEqual([e["tag"] for e in entries], ["<Picture 1>", "<Picture 2>", "<Video 1>", "<Video 2>"])
                    self.assertEqual([e["input_slot"] for e in entries], [2, 10, 3, 9])
                    self.assertEqual(loaded["ref_image_size"], size)
                    self.assertEqual(loaded["frame_count"], 22)
                    for entry, item, block, actual, expected in zip(entries, clip.items, blocks, vae.inputs, native_vae.inputs):
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertTrue(torch.equal(entry["vision"], item["data"]))
                        self.assertTrue(torch.equal(entry["latent"], block["latent"]))
                        self.assertEqual(entry["vision"].dtype, item["data"].dtype)
                        self.assertEqual(entry["latent"].dtype, block["latent"].dtype)
                        if entry["kind"] == "video":
                            self.assertEqual(entry["timestamps"], item["timestamps"])
                            self.assertEqual(entry["latent_t"], block["latent_t"])
                    with safe_open(str(path), framework="pt", device="cpu") as f:
                        raw = json.loads(f.metadata()["manifest"])
                        self.assertEqual([e["tag"] for e in raw["references"]], [e["tag"] for e in entries])
                        self.assertEqual(len(f.keys()), 8)
                        for key, value in raw.items():
                            if key != "references":
                                self.assertEqual(loaded[key], value)
                        for record, entry in zip(raw["references"], entries):
                            for key, value in record.items():
                                if not key.endswith("_key"):
                                    self.assertEqual(entry[key], value)
                    with self.assertRaises(FileExistsError):
                        module.RefPackBuilder.execute(vae, name, size, 64, 64, 22, pictures, videos)
                finally:
                    path.unlink(missing_ok=True)

    def test_schema_and_invalid_name(self):
        schema = module.RefPackBuilder.define_schema()
        schema.validate()
        with self.assertRaises(ValueError):
            module.RefPackBuilder.execute(FakeVAE(), "../bad", "max", 64, 64, 22)
        with self.assertRaises(ValueError):
            module.RefPackBuilder.execute(FakeVAE(), "empty", "max", 64, 64, 22)
        with self.assertRaisesRegex(ValueError, "at least 5 frames"):
            module.RefPackBuilder.execute(FakeVAE(), "short", "max", 64, 64, 22, videos={"Video 1": torch.rand(4, 32, 32, 3)})
        class WrongVAE(FakeVAE):
            def encode(self, frames):
                return torch.zeros(1, 4, 2, 2)
        with self.assertRaisesRegex(ValueError, "MiniMax H3 video VAE"):
            module.RefPackBuilder.execute(WrongVAE(), "wrong", "max", 64, 64, 22, pictures={"Picture 1": torch.rand(1, 32, 32, 3)})


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
