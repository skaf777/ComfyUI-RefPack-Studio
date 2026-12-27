import json
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_refpack as setup
import torch
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo, _resize
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
from refpack_studio.auto_node import MiniMaxH3ReferenceToVideoAutoCache as Auto
from refpack_studio import autocache


class VAE:
    def __init__(self, value=1):
        self.first_stage_model = torch.nn.Linear(1, 1, bias=False)
        self.first_stage_model.weight.data.fill_(value)
        self.patcher = SimpleNamespace(patches={}, object_patches={})
        self.vae_dtype = torch.float32
        self.device = torch.device("cpu")
        self.output_device = torch.device("cpu")
        self.not_video = False
        self.handles_tiling = False
        self.calls = 0

    def vae_output_dtype(self):
        return torch.float32

    def encode(self, frames):
        self.calls += 1
        n = len(frames)
        t = 1 if n == 1 else 2 + ((n - 5) // 17) * 5
        return (frames.mean() * self.first_stage_model.weight[0, 0]).expand(1, 24, t, frames.shape[1] // 16, frames.shape[2] // 16).clone()


class AudioVAE:
    audio_sample_rate = 32000
    def __init__(self):
        self.calls = 0
    def encode(self, samples):
        self.calls += 1
        return torch.ones(1, 32, 2, 4) * samples.mean()


class Clip:
    def tokenize(self, prompt, minimax_ref_items):
        self.prompt = prompt
        self.items = minimax_ref_items
        return {"prompt": prompt, "items": minimax_ref_items}
    def encode_from_tokens_scheduled(self, tokens):
        tags = [x["type"] for x in tokens["items"]]
        return [[torch.tensor([len(tokens["prompt"])], dtype=torch.float32), {"minimax_token_tags": tags}]]


def assert_value(case, a, b):
    if isinstance(a, torch.Tensor):
        case.assertTrue(torch.equal(a, b))
        case.assertEqual(a.dtype, b.dtype)
    elif isinstance(a, dict):
        case.assertEqual(a.keys(), b.keys())
        for k in a: assert_value(case, a[k], b[k])
    elif isinstance(a, (list, tuple)):
        case.assertEqual(len(a), len(b))
        for x, y in zip(a, b): assert_value(case, x, y)
    else:
        case.assertEqual(a, b)


class AutoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.old = autocache.CACHE_DIR
        autocache.CACHE_DIR = Path(self.tmp.name)
        self.signature_patch = patch.object(autocache, "vae_signature", side_effect=lambda vae: {"weight": float(vae.first_stage_model.weight[0, 0].detach())})
        self.signature_patch.start()
        self.vae = VAE()
        self.images = {f"ref_image_{i}": torch.full((1, 32, 32, 3), (i + 1) / 20) for i in range(9)}
        self.video = {"ref_video_0": torch.rand(23, 32, 32, 3)}

    def tearDown(self):
        self.signature_patch.stop()
        autocache.CACHE_DIR = self.old
        self.tmp.cleanup()

    def run_node(self, prompt="hello", images=None, videos=None, length=22, size="max", vae=None, enabled=True, audio=False):
        clip = Clip()
        a = AudioVAE() if audio else None
        sound = {"waveform": torch.ones(1, 1, 50), "sample_rate": 32000}
        out = Auto.execute(clip, prompt, 64, 64, length, size, self.vae if vae is None else vae, a,
                           self.images if images is None else images, videos,
                           {"ref_video_audio_0": sound} if audio else None,
                           {"ref_audio_0": sound} if audio else None, enabled)
        return out, clip, a

    def test_native_equivalence_audio_and_prompt(self):
        text = "  <Picture 1>\n  текст <Video 1>  "
        result, clip, audio = self.run_node(text, videos=self.video, audio=True)
        native_vae, native_clip, native_audio = VAE(), Clip(), AudioVAE()
        sound = {"waveform": torch.ones(1, 1, 50), "sample_rate": 32000}
        expected = MiniMaxH3ReferenceToVideo.execute(native_clip, text, 64, 64, 22, "max", native_vae, native_audio,
                    self.images, self.video, {"ref_video_audio_0": sound}, {"ref_audio_0": sound})
        self.assertEqual(clip.prompt, text)
        assert_value(self, clip.items, native_clip.items)
        tokenizer = MiniMaxH3Tokenizer.__new__(MiniMaxH3Tokenizer)
        tokenizer.clip = "stub"
        class TextTokenizer:
            def tokenize_with_weights(self, text, **kwargs):
                return [[(ord(c), 1.0) for c in text]]
        tokenizer.stub = TextTokenizer()
        assert_value(self, tokenizer.tokenize_with_weights(text, minimax_ref_items=clip.items),
                     tokenizer.tokenize_with_weights(text, minimax_ref_items=native_clip.items))
        assert_value(self, result[0], expected[0])
        for a, b in zip(result[1]["samples"].tensors, expected[1]["samples"].tensors): assert_value(self, a, b)
        self.assertEqual(audio.calls, 2)
        result2, clip2, audio2 = self.run_node(text, videos=self.video, audio=True)
        assert_value(self, clip2.items, native_clip.items)
        assert_value(self, result2[0], expected[0])
        self.assertEqual(audio2.calls, 2)
        self.assertEqual(self.vae.calls, 10)
        self.assertIn("Reused: 10", result2.ui["text"][0])

    def test_native_source_numbers_with_lazy_mundo_link(self):
        images = {k: self.images[k] for k in ("ref_image_2", "ref_image_4", "ref_image_8")}
        text = "<Picture 9> <Video 1> <Picture 3> <Picture 5>"
        for kwargs, expected in (({}, text), ({"mundo_data": None}, "<Picture 3> <Video 1> <Picture 1> <Picture 2>")):
            clip = Clip()
            Auto.execute(clip, text, 64, 64, 22, ref_images=images, **kwargs)
            self.assertEqual(clip.prompt, expected)

    def test_independent_and_persistent(self):
        t0 = time.perf_counter()
        self.run_node()
        cold = time.perf_counter() - t0
        self.assertEqual(self.vae.calls, 9)
        t0 = time.perf_counter()
        self.run_node("new prompt")
        warm = time.perf_counter() - t0
        self.assertEqual(self.vae.calls, 9)
        changed = dict(self.images)
        changed["ref_image_2"] = torch.rand(1, 32, 32, 3)
        self.run_node(images=changed)
        self.assertEqual(self.vae.calls, 10)
        reordered = dict(reversed(list(changed.items())))
        result, clip, _ = self.run_node(images=reordered)
        self.assertEqual(self.vae.calls, 10)
        self.assertTrue(torch.equal(clip.items[0]["data"], _resize(reordered["ref_image_8"], 32, 32, "disabled")))
        self.assertIn("Picture 1 (ref_image_8): HIT", result.ui["text"][0])
        vae2 = VAE()
        self.run_node(images=changed, vae=vae2)
        self.assertEqual(vae2.calls, 0)
        vae3 = VAE(2)
        self.run_node(images=changed, vae=vae3)
        self.assertEqual(vae3.calls, 9)
        self.run_node(images=changed, enabled=False)
        self.assertEqual(self.vae.calls, 19)
        print(f"\nMock CPU: 9 images cold={cold:.4f}s warm={warm:.4f}s")

    def test_addition_profile_and_off(self):
        images = {"ref_image_0": torch.rand(1, 96, 128, 3)}
        self.run_node(images=images, enabled=False)
        self.assertEqual(self.vae.calls, 1)
        self.assertEqual(list(autocache.CACHE_DIR.iterdir()), [])
        self.run_node(images=images)
        self.assertEqual(self.vae.calls, 2)
        self.run_node(images=images, size="match")
        self.assertEqual(self.vae.calls, 3)
        added = images | {"ref_image_1": torch.rand(1, 64, 64, 3)}
        self.run_node(images=added, size="match")
        self.assertEqual(self.vae.calls, 4)
        self.run_node(images=added, size="match", length=39)
        self.assertEqual(self.vae.calls, 4)
        result, clip, _ = self.run_node(images=added, size="match", enabled=False)
        self.assertEqual(self.vae.calls, 6)
        self.assertIn("CACHE OFF", result.ui["text"][0])

    def test_unknown_vae_is_bypassed(self):
        self.signature_patch.stop()
        with self.assertRaises(autocache.CacheBypass) as raised:
            autocache.vae_signature(self.vae)
        self.assertIn("unsupported VAE class", str(raised.exception))
        out, _, _ = self.run_node(images={"ref_image_0": self.images["ref_image_0"]})
        self.assertIn("CACHE BYPASSED", out.ui["text"][0])
        self.assertIn("Reason: unsupported VAE class", out.ui["text"][0])
        self.assertEqual(self.vae.calls, 1)
        self.assertEqual(list(autocache.CACHE_DIR.iterdir()), [])
        self.signature_patch.start()

    def test_registered_crisp_encoder_cache_and_invalidation(self):
        import types
        from refpack_studio.auto_node import _reference_encoder

        module = types.ModuleType("test_crisp_loader")
        exec("class CrispVAEWrapper:\n"
             " def __init__(self, encoder): self._enc_vae = encoder\n"
             " def encode(self, frames): return self._enc_vae.encode(frames)\n"
             "class MiniMaxH3CrispVAELoader: pass\n", module.__dict__)
        registry = types.SimpleNamespace(NODE_CLASS_MAPPINGS={"MiniMaxH3CrispVAELoader": module.MiniMaxH3CrispVAELoader})
        with patch.dict(sys.modules, {module.__name__: module, "nodes": registry}):
            wrapper = module.CrispVAEWrapper(self.vae)
            self.assertIs(_reference_encoder(wrapper), self.vae)
            images = {k: self.images[k] for k in list(self.images)[:3]}
            cold, _, _ = self.run_node(images=images, videos=self.video, vae=wrapper)
            warm, _, _ = self.run_node("new prompt", images=images, videos=self.video, vae=wrapper)
            off, _, _ = self.run_node(images=images, videos=self.video, vae=wrapper, enabled=False)
            self.assertIn("Reused: 0   Encoded: 4", cold.ui["text"][0])
            self.assertIn("Reused: 4   Encoded: 0", warm.ui["text"][0])
            assert_value(self, cold[0], off[0])
            assert_value(self, cold[0][0][1]["minimax_refs"], warm[0][0][1]["minimax_refs"])
            images = dict(images, ref_image_1=torch.rand(1, 32, 32, 3))
            changed, _, _ = self.run_node(images=images, videos=self.video, vae=wrapper)
            self.assertIn("Reused: 3   Encoded: 1", changed.ui["text"][0])
            video = {"ref_video_0": torch.rand(23, 32, 32, 3)}
            changed, _, _ = self.run_node(images=images, videos=video, vae=wrapper)
            self.assertIn("Reused: 3   Encoded: 1", changed.ui["text"][0])
            with torch.no_grad():
                self.vae.first_stage_model.weight.fill_(2)
            changed, _, _ = self.run_node(images=images, videos=video, vae=wrapper)
            self.assertIn("Reused: 0   Encoded: 4", changed.ui["text"][0])
            wrapper.encode = lambda frames: self.vae.encode(frames)
            with self.assertRaisesRegex(autocache.CacheBypass, "overridden"):
                _reference_encoder(wrapper)
            with self.assertRaisesRegex(autocache.CacheBypass, "no H3 encoder"):
                _reference_encoder(module.CrispVAEWrapper(None))
            registry.NODE_CLASS_MAPPINGS.clear()
            self.assertIs(_reference_encoder(wrapper), wrapper)

    def test_no_vae_and_concurrent_cache(self):
        clip = Clip()
        result = Auto.execute(clip, "untouched", 64, 64, 5, "max", None, None,
                              {"ref_image_0": self.images["ref_image_0"]})
        self.assertEqual(clip.prompt, "untouched")
        self.assertNotIn("minimax_refs", result[0][0][1])
        self.assertIn("NO VAE", result.ui["text"][0])
        one = {"ref_image_0": self.images["ref_image_0"]}
        with ThreadPoolExecutor(max_workers=2) as pool:
            outputs = list(pool.map(lambda _: self.run_node(images=one)[0], range(2)))
        self.assertEqual(self.vae.calls, 1)
        self.assertEqual(len(list(autocache.CACHE_DIR.glob("*.safetensors"))), 1)
        self.assertTrue(any("HIT" in out.ui["text"][0] for out in outputs))

    def test_video_profiles_corruption_clear(self):
        self.run_node(images={}, videos=self.video)
        self.assertEqual(self.vae.calls, 1)
        self.run_node("changed", images={}, videos=self.video)
        self.assertEqual(self.vae.calls, 1)
        self.run_node(images={}, videos={"ref_video_0": torch.rand(23, 32, 32, 3)})
        self.assertEqual(self.vae.calls, 2)
        self.run_node(images={}, videos=self.video, length=5)
        self.assertEqual(self.vae.calls, 3)
        files = list(autocache.CACHE_DIR.glob("*.safetensors"))
        for path in files: path.write_bytes(b"corrupt")
        self.run_node(images={}, videos=self.video)
        self.assertEqual(self.vae.calls, 4)
        before = Auto.fingerprint_inputs()
        autocache.clear_cache()
        self.assertNotEqual(before, Auto.fingerprint_inputs())
        self.run_node(images={}, videos=self.video)
        self.assertEqual(self.vae.calls, 5)
        Auto.define_schema().validate()


if __name__ == "__main__":
    unittest.main(argv=[__file__])
