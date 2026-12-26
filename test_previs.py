"""CPU-only tests with fake VAE and CLIP; no model weights or sampling."""
import unittest
import importlib.util
import math
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_autocache as base
import torch
from refpack_studio import autocache, previs_control
from refpack_studio.auto_node import MiniMaxH3ReferenceToVideoAutoCache as Auto, _ClipAdapter
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
from comfy.text_encoders.minimax import MiniMaxH3Tokenizer, process_video_block


class FilterTests(unittest.TestCase):
    def test_noise_formula_and_validation(self):
        z = torch.randn(1, 24, 3, 5, 6, dtype=torch.float16)
        original = z.clone()
        state = torch.random.get_rng_state().clone()
        self.assertIs(previs_control.noise_video_latent(z, 0, 0), z)
        result = previs_control.noise_video_latent(z, .5, 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        x = z.float()
        mean = x.mean((2, 3, 4), keepdim=True)
        std = x.std((2, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-6)
        g = torch.Generator(device="cpu").manual_seed(42)
        expected = (mean + math.sqrt(.5) * (x - mean) + math.sqrt(.5) * std * torch.randn(x.shape, generator=g)).to(z.dtype)
        self.assertTrue(torch.equal(result, expected))
        self.assertTrue(torch.equal(result, previs_control.noise_video_latent(z, .5, 42)))
        self.assertFalse(torch.equal(result, previs_control.noise_video_latent(z, .5, 43)))
        self.assertTrue(torch.equal(z, original))
        self.assertEqual((result.shape, result.dtype, result.device), (z.shape, z.dtype, z.device))
        for invalid in (torch.zeros(1, 23, 1, 1, 1), torch.zeros(1, 24, 1, 1, 1, dtype=torch.int64),
                        torch.full((1, 24, 1, 1, 1), float('nan'))):
            with self.assertRaises(ValueError):
                previs_control.noise_video_latent(invalid, .5, 0)
        for strength in (-.1, .9, float('nan')):
            with self.assertRaises(ValueError):
                previs_control.noise_video_latent(z, strength, 0)
        with self.assertRaises(ValueError):
            previs_control.noise_video_latent(z, .5, -1)

    def test_spatial_clip_copy_and_native_tokenizer(self):
        frames = torch.rand(3, 32, 32, 3)
        original = frames.clone()
        picture = torch.rand(1, 32, 32, 3)
        other_video = torch.rand(2, 32, 32, 3)
        items = [{"type": "image", "data": picture}, {"type": "audio"},
                 {"type": "video", "data": frames, "timestamps": [0., .5, 1.]},
                 {"type": "video", "data": other_video, "timestamps": [0., .5]}]
        clip = base.Clip()
        adapter = _ClipAdapter(clip, {"qwen": 0.}, "SPATIAL_ONLY", .5)
        adapter.tokenize("hello", minimax_ref_items=items)
        self.assertIsNot(clip.items, items)
        self.assertIsNot(clip.items[2], items[2])
        for i in (0, 1, 3):
            self.assertIs(clip.items[i], items[i])
        self.assertIs(clip.items[2]["timestamps"], items[2]["timestamps"])
        self.assertEqual(clip.items[2]["data"].shape, frames.shape)
        self.assertEqual(clip.items[2]["data"].dtype, frames.dtype)
        self.assertEqual(clip.items[2]["data"].device, frames.device)
        self.assertTrue(torch.equal(clip.items[2]["data"], torch.lerp(frames, torch.full_like(frames, .5), .5)))
        self.assertTrue(torch.equal(frames, original))

        tokenizer = MiniMaxH3Tokenizer.__new__(MiniMaxH3Tokenizer)
        tokenizer.clip = "stub"
        class TextTokenizer:
            def tokenize_with_weights(self, text, **kwargs):
                return [[(ord(c), 1.) for c in text]]
        tokenizer.stub = TextTokenizer()
        off = tokenizer.tokenize_with_weights("hello", minimax_ref_items=items)["stub"][0]
        spatial = tokenizer.tokenize_with_weights("hello", minimax_ref_items=clip.items)["stub"][0]
        self.assertEqual(len(off), len(spatial))
        changed = 0
        for before, after in zip(off, spatial):
            if isinstance(before[0], dict):
                self.assertEqual(before[0].keys(), after[0].keys())
                self.assertEqual(before[0]["data"].shape, after[0]["data"].shape)
                self.assertEqual(before[0].get("minimax_video_block"), after[0].get("minimax_video_block"))
                if not torch.equal(before[0]["data"], after[0]["data"]):
                    changed += 1
                    _, grid_before = process_video_block(before[0]["data"])
                    _, grid_after = process_video_block(after[0]["data"])
                    self.assertTrue(torch.equal(grid_before, grid_after))
            else:
                self.assertEqual(before, after)
        self.assertEqual(changed, 2)  # odd frame is padded to two temporal blocks
        adapter = _ClipAdapter(clip, {"qwen": 0.}, "SPATIAL_ONLY", 1.)
        adapter.tokenize("hello", minimax_ref_items=items)
        self.assertTrue(torch.equal(clip.items[2]["data"], torch.full_like(frames, .5)))
        normalized, _ = process_video_block(clip.items[2]["data"][:2])
        self.assertTrue(torch.equal(normalized, torch.zeros_like(normalized)))
        adapter = _ClipAdapter(clip, {"qwen": 0.}, "SPATIAL_ONLY", 0.)
        adapter.tokenize("hello", minimax_ref_items=items)
        self.assertIs(clip.items, items)

    def test_blur(self):
        z = torch.zeros(1, 24, 2, 8, 8)
        z[:, :, 0, ::2, ::2] = 1
        z[:, :, 1] = 3
        before = z.clone()
        self.assertIs(previs_control.blur_video_latent(z, 0, 4), z)
        result = previs_control.blur_video_latent(z, 1, 4)
        self.assertTrue(torch.equal(z, before))
        self.assertEqual(result.shape, z.shape)
        self.assertEqual(result.dtype, z.dtype)
        self.assertTrue(torch.allclose(result[:, :, 1], z[:, :, 1]))
        self.assertLess(result[:, :, 0].std(), z[:, :, 0].std())
        self.assertTrue(torch.equal(result, previs_control.blur_video_latent(z, 1, 4)))

    def test_smooth(self):
        frames = torch.zeros(9, 8, 8, 3)
        frames[:, :, 4:] = 1
        frames[:, 3, 2] = .05
        before = frames.clone()
        self.assertIs(previs_control.smooth_video_rgb(frames, 0, 2), frames)
        result = previs_control.smooth_video_rgb(frames, 1, 2, chunk=2)
        self.assertTrue(torch.equal(frames, before))
        self.assertLess(result[0, 3, 2, 0], .05)
        self.assertLess(result[0, 0, 3, 0], .01)
        self.assertGreater(result[0, 0, 4, 0], .99)
        self.assertTrue(torch.allclose(result, previs_control.smooth_video_rgb(frames, 1, 2, chunk=8)))
        constant = torch.full((1, 1, 1, 3), .5)
        self.assertTrue(torch.allclose(constant, previs_control.smooth_video_rgb(constant, 1, 4)))
        with self.assertRaisesRegex(ValueError, "finite"):
            previs_control.smooth_video_rgb(torch.full((1, 1, 1, 3), float('nan')), 1, 1)


class IntegrationTests(base.AutoTests):
    def test_noise_first_video_cache_and_references(self):
        class SpatialVAE(base.VAE):
            def encode(self, frames):
                self.calls += 1
                x = torch.nn.functional.adaptive_avg_pool2d(frames[:1].permute(0, 3, 1, 2), (2, 2))
                return x[:, :1].unsqueeze(2).expand(1, 24, 2, 2, 2).clone()
        self.vae = SpatialVAE()
        videos = {"ref_video_0": None, "ref_video_1": torch.rand(5, 32, 32, 3),
                  "ref_video_2": torch.rand(5, 32, 32, 3)}
        originals = {k: v.clone() if v is not None else None for k, v in videos.items()}
        sound = {"waveform": torch.rand(1, 1, 50), "sample_rate": 32000}
        model = object()
        def run(mode, strength=.5, seed=0, input_model=None):
            clip = base.Clip()
            result = Auto.execute(clip, "hello <Video 1>", 64, 64, 5, "max", self.vae,
                                  base.AudioVAE(), self.images, videos, {"ref_video_audio_1": sound},
                                  {"ref_audio_0": sound}, True, mode, strength,
                                  noise_seed=seed, model=input_model)
            return result, clip
        off, off_clip = run("OFF", input_model=model)
        cache = {p.name: p.read_bytes() for p in autocache.CACHE_DIR.glob("*.safetensors")}
        noise, noise_clip = run("NOISE", input_model=model)
        repeat, _ = run("NOISE")
        different, _ = run("NOISE", seed=1)
        zero, _ = run("NOISE", strength=0)
        off_again, _ = run("OFF")
        self.assertEqual(self.vae.calls, 11)
        self.assertEqual(cache, {p.name: p.read_bytes() for p in autocache.CACHE_DIR.glob("*.safetensors")})
        self.assertIs(noise[2], model)
        self.assertIsNone(repeat[2])
        base.assert_value(self, off_clip.items, noise_clip.items)
        before = off[0][0][1]["minimax_refs"]
        after = noise[0][0][1]["minimax_refs"]
        self.assertEqual([x["kind"] for x in before], ["image"] * 9 + ["video_audio", "video", "audio"])
        for i in list(range(9)) + [10, 11]:
            base.assert_value(self, before[i], after[i])
        for key in before[9]:
            if key != "latent":
                base.assert_value(self, before[9][key], after[9][key])
        expected = previs_control.noise_video_latent(before[9]["latent"], .5, 0)
        self.assertTrue(torch.equal(after[9]["latent"], expected))
        self.assertFalse(torch.equal(before[9]["latent"], expected))
        self.assertTrue(torch.equal(repeat[0][0][1]["minimax_refs"][9]["latent"], expected))
        self.assertFalse(torch.equal(different[0][0][1]["minimax_refs"][9]["latent"], expected))
        base.assert_value(self, off[0], zero[0])
        base.assert_value(self, off[0], off_again[0])
        for a, b in zip(off[1]["samples"].tensors, noise[1]["samples"].tensors):
            self.assertTrue(torch.equal(a, b))
        self.assertIn("H3 timestep modulation unchanged", noise.ui["text"][0])
        self.assertIn("Video 1 (ref_video_1): HIT", noise.ui["text"][0])
        for name, value in videos.items():
            if value is not None:
                self.assertTrue(torch.equal(value, originals[name]))

    def test_spatial_only_preserves_refs_and_cache(self):
        videos = {"ref_video_0": None, "ref_video_1": torch.rand(22, 32, 32, 3),
                  "ref_video_2": torch.rand(22, 32, 32, 3)}
        saved = {k: v.clone() if v is not None else None for k, v in videos.items()}
        sound = {"waveform": torch.rand(1, 1, 50), "sample_rate": 32000}
        model = object()
        def run(mode, strength):
            clip = base.Clip()
            result = Auto.execute(clip, "hello <Video 1>", 64, 64, 22, "max", self.vae,
                                  base.AudioVAE(), self.images, videos, {"ref_video_audio_1": sound},
                                  {"ref_audio_0": sound}, True, mode, strength, model=model)
            return result, clip
        off, original_clip = run("OFF", .4)
        cache_files = {p.name: p.read_bytes() for p in autocache.CACHE_DIR.glob("*.safetensors")}
        spatial, spatial_clip = run("SPATIAL_ONLY", .5)
        zero, zero_clip = run("SPATIAL_ONLY", 0.)
        self.assertEqual(self.vae.calls, 11)
        self.assertEqual(cache_files, {p.name: p.read_bytes() for p in autocache.CACHE_DIR.glob("*.safetensors")})
        self.assertIs(spatial[2], model)
        base.assert_value(self, off[0], spatial[0])  # fake CLIP returns identical conditioning
        base.assert_value(self, off[0], zero[0])
        base.assert_value(self, original_clip.items, zero_clip.items)
        old_refs = off[0][0][1]["minimax_refs"]
        new_refs = spatial[0][0][1]["minimax_refs"]
        self.assertEqual([x["kind"] for x in old_refs], ["image"] * 9 + ["video_audio", "video", "audio"])
        for before, after in zip(old_refs, new_refs):
            base.assert_value(self, before, after)
            if "latent" in before:
                self.assertTrue(torch.equal(before["latent"].contiguous().view(torch.uint8),
                                            after["latent"].contiguous().view(torch.uint8)))
        for before, after in zip(off[1]["samples"].tensors, spatial[1]["samples"].tensors):
            self.assertTrue(torch.equal(before, after))
        oi, si = original_clip.items, spatial_clip.items
        first_video = next(i for i, item in enumerate(oi) if item["type"] == "video")
        for i, (before, after) in enumerate(zip(oi, si)):
            if i != first_video:
                base.assert_value(self, before, after)
            else:
                self.assertEqual(before["timestamps"], after["timestamps"])
                self.assertEqual(before["data"].shape, after["data"].shape)
                self.assertTrue(torch.equal(after["data"], torch.lerp(before["data"], torch.full_like(before["data"], .5), .5)))
        self.assertEqual(original_clip.prompt, spatial_clip.prompt)
        self.assertIn("SPATIAL_ONLY ACTIVE", spatial.ui["text"][0])
        self.assertIn("Video 1 VAE: UNCHANGED", spatial.ui["text"][0])
        self.assertIn("Reused: 11", spatial.ui["text"][0])
        for name, value in videos.items():
            if value is not None:
                self.assertTrue(torch.equal(value, saved[name]))

        turbo_path = Path(__file__).resolve().parent.parent / "comfyui-minimax-h3-turbo" / "__init__.py"
        if turbo_path.exists():
            spec = importlib.util.spec_from_file_location("refpack_test_h3turbo", turbo_path)
            turbo = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(turbo)
            class Patcher:
                def add_wrapper_with_key(self, kind, key, wrapper):
                    self.wrapper = wrapper
            class DiffusionModel:
                def named_buffers(self): return []
                def named_parameters(self): return []
            patcher = Patcher()
            with patch.object(turbo, "_egrid", return_value=torch.zeros(2, 4)):
                turbo._inject_adaln_egrid(patcher, DiffusionModel(), {}, [], 1.)
            calls = []
            def executor(*args, **kwargs):
                calls.append(kwargs["minimax_payload"])
                return "forward-called"
            for refs in (old_refs, new_refs):
                result = patcher.wrapper(executor, None, torch.tensor([500.]), torch.zeros(1, 1, 4),
                                         minimax_payload={"refs": refs})
                self.assertEqual(result, "forward-called")
            self.assertEqual(len(calls), 2)
            self.assertEqual(turbo._unique_t(torch.tensor([500.]), 12., 3., calls[0]),
                             turbo._unique_t(torch.tensor([500.]), 12., 3., calls[1]))

    def call(self, mode="OFF", strength=.4, model=None, videos=None, vae=True, **kwargs):
        clip = base.Clip()
        video = self.video if videos is None else videos
        result = Auto.execute(clip, "hello", 64, 64, 22, "max", self.vae if vae else None,
                              None, {}, video, None, None, True, mode, strength, model=model, **kwargs)
        return result, clip

    def test_schema_and_passthrough(self):
        native = MiniMaxH3ReferenceToVideo.define_schema()
        schema = Auto.define_schema()
        schema.validate()
        self.assertEqual([x.id for x in schema.inputs[:len(native.inputs)]], [x.id for x in native.inputs])
        self.assertEqual([x.id for x in schema.inputs[len(native.inputs):]],
                         ["auto_cache", "previs_mode", "previs_strength", "blur_factor", "smooth_radius", "noise_seed", "model",
                           "mundo_data", "mundo_lora", "mundo_strength", "native_sampler", "native_sigmas", "previs_source"])
        self.assertEqual([x.id for x in schema.outputs], ["positive", "latent", "model", "sampler", "sigmas"])
        model = object()
        off, _ = self.call(model=model)
        zero, _ = self.call("NOISE", 0, model=model)
        self.assertIs(off[2], model)
        self.assertIs(zero[2], model)
        base.assert_value(self, off[0], zero[0])
        self.assertEqual(self.vae.calls, 1)
        no_model = self.call()[0]
        self.assertIsNone(no_model[2])
        import execution
        merged, _, _ = execution.get_output_from_returns([no_model], Auto)
        self.assertEqual(merged[2], [None])

    def test_native_sampling_is_preserved_when_switching_modes(self):
        sampler, sigmas = object(), torch.tensor([1., .4, 0.])
        for mode in ("OFF", "BLUR", "NOISE", "SMOOTH", "SPATIAL_ONLY"):
            result, _ = self.call(mode, native_sampler=sampler, native_sigmas=sigmas,
                                  mundo_lora="removed-file.safetensors", mundo_strength=.65)
            self.assertIs(result[3], sampler)
            self.assertIs(result[4], sigmas)
        lazy = dict(mundo_data=None, native_sampler=None, native_sigmas=None)
        self.assertEqual(Auto.check_lazy_status("MUNDO", **lazy), ["mundo_data"])
        self.assertEqual(Auto.check_lazy_status("OFF", **lazy), ["native_sampler", "native_sigmas"])
        self.assertEqual(Auto.check_lazy_status("BLUR", previs_source="Mundo", **lazy), ["mundo_data"])
        for source in ("Clay", "WorldRender"):
            self.assertEqual(Auto.check_lazy_status("MUNDO", previs_source=source, **lazy),
                             ["native_sampler", "native_sigmas"])

    def test_selected_video_and_cache(self):
        video = {"ref_video_0": None, "ref_video_1": torch.rand(5, 32, 32, 3),
                 "ref_video_2": torch.rand(5, 32, 32, 3)}
        off, clip = self.call(videos=video)
        blurred, clip_blur = self.call("BLUR", videos=video)
        a = off[0][0][1]["minimax_refs"]
        b = blurred[0][0][1]["minimax_refs"]
        self.assertEqual([r["kind"] for r in a], ["video", "video"])
        self.assertTrue(torch.equal(a[1]["latent"], b[1]["latent"]))
        base.assert_value(self, clip.items, clip_blur.items)
        self.assertEqual(self.vae.calls, 2)
        self.assertIn("Video 1 (ref_video_1)", blurred.ui["text"][0])
        smooth, clip_smooth = self.call("SMOOTH", videos=video)
        self.assertEqual(self.vae.calls, 3)
        self.call("SMOOTH", videos=video)
        self.call(videos=video)
        self.assertEqual(self.vae.calls, 3)
        base.assert_value(self, clip.items, clip_smooth.items)
        self.assertIn("cache keyed by filtered pixels", smooth.ui["text"][0])

    def test_errors(self):
        for mode in ("BLUR", "SMOOTH", "NOISE", "SPATIAL_ONLY"):
            with self.assertRaisesRegex(ValueError, "Video 1"):
                self.call(mode, videos={})
            with self.assertRaisesRegex(ValueError, "VAE"):
                self.call(mode, vae=False)
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            self.call("NOISE", 1.01)
        self.call("SPATIAL_ONLY", 0., videos={}, vae=False)

    def test_noise_strength_above_limit(self):
        at_limit, _ = self.call("NOISE", .8)
        for requested in (.9, 1.0):
            with self.assertLogs(level="WARNING") as logs:
                limited, _ = self.call("NOISE", requested)
            self.assertTrue(any("applied: 0.8" in line for line in logs.output))
            self.assertIn(f"requested: {requested:g}; applied: 0.8", limited.ui["text"][0])
            base.assert_value(self, at_limit[0], limited[0])
        self.assertNotIn("requested:", at_limit.ui["text"][0])
        self.assertEqual(self.vae.calls, 1)

    def test_only_first_video_with_audio_and_images(self):
        class SpatialVAE(base.VAE):
            def encode(self, frames):
                self.calls += 1
                x = torch.nn.functional.adaptive_avg_pool2d(frames[:1].permute(0, 3, 1, 2), (2, 2))
                return x[:, :1].unsqueeze(2).expand(1, 24, 2, 2, 2).clone()

        self.vae = SpatialVAE()
        images = {"ref_image_0": torch.rand(1, 32, 32, 3)}
        videos = {"ref_video_0": None, "ref_video_1": torch.rand(5, 32, 32, 3),
                  "ref_video_2": torch.rand(5, 32, 32, 3)}
        sound = {"waveform": torch.ones(1, 1, 50), "sample_rate": 32000}
        def execute(mode):
            clip = base.Clip()
            out = Auto.execute(clip, "hello", 64, 64, 5, "max", self.vae, base.AudioVAE(), images, videos,
                               {"ref_video_audio_1": sound}, {"ref_audio_0": sound}, True, mode, 1.0)
            return out, clip
        off, clip = execute("OFF")
        blurred, blur_clip = execute("BLUR")
        old = off[0][0][1]["minimax_refs"]
        new = blurred[0][0][1]["minimax_refs"]
        self.assertEqual([r["kind"] for r in old], ["image", "video_audio", "video", "audio"])
        self.assertFalse(torch.equal(old[1]["latent"], new[1]["latent"]))
        for i in (0, 2, 3):
            base.assert_value(self, old[i], new[i])
        for key in old[1]:
            if key != "latent":
                base.assert_value(self, old[1][key], new[1][key])
        base.assert_value(self, clip.items, blur_clip.items)
        self.assertEqual(self.vae.calls, 3)


if __name__ == "__main__":
    unittest.main(argv=[__file__])
