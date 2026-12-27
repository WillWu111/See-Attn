"""Check the packed row counts and stereo channels for both H3 durations."""
import unittest

import torch

from see_attn.pipeline import latent_frames, unpack


class DurationTest(unittest.TestCase):
    def test_packed_video_and_stereo(self):
        for frames, t, hops in [(124, 37, 207), (345, 102, 575)]:
            with self.subTest(frames=frames):
                video = torch.zeros(t * 24 * 42, 96, dtype=torch.uint8)
                audio = torch.arange(2 * hops * 32).reshape(2 * hops, 32)
                v, a = unpack(video, audio, frames)
                self.assertEqual(v.shape, (1, 24, t, 48, 84))
                self.assertEqual(a.shape, (2, 32, hops))
                self.assertEqual(latent_frames(v, a), frames)
                torch.testing.assert_close(a[1, :, 0], audio[hops])
                with self.assertRaises(ValueError):
                    latent_frames(v, a[..., :-1])
