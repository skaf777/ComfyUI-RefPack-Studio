"""CPU-only tests with fake VAE and CLIP; no model weights or sampling."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_autocache as base
import torch
from refpack_studio import autocache, previs_control
from refpack_studio.auto_node import MiniMaxH3ReferenceToVideoAutoCache as Auto
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo


class FilterTests(unittest.TestCase):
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
                         ["auto_cache", "previs_mode", "previs_strength", "blur_factor", "smooth_radius", "noise_seed", "model"])
        self.assertEqual([x.id for x in schema.outputs], ["positive", "latent", "model"])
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
        for mode in ("BLUR", "SMOOTH", "NOISE"):
            with self.assertRaisesRegex(ValueError, "Video 1"):
                self.call(mode, videos={})
            with self.assertRaisesRegex(ValueError, "VAE"):
                self.call(mode, vae=False)
        with self.assertRaisesRegex(ValueError, "MODEL"):
            self.call("NOISE")
        with self.assertRaisesRegex(RuntimeError, "unsupported"):
            self.call("NOISE", model=object())
        with self.assertRaisesRegex(ValueError, "0.8"):
            self.call("NOISE", .9, model=object())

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
