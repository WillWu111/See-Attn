"""Small CPU oracles for the released attention and adapter paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from safetensors.torch import save_file
from torch import nn

from see_attn.attention import head_indices, hybrid, shifted_cells
from see_attn.weights import StudentLinear, fold, load_pairs


class InferenceTest(unittest.TestCase):
    def test_head_index_cache(self):
        head_indices.cache_clear()
        self.addCleanup(head_indices.cache_clear)
        groups = ((2, 0), (1,))
        cpu = torch.device('cpu')
        first = [head_indices(layer, groups, cpu) for layer in range(50)]
        for _ in range(3):
            for layer, pair in enumerate(first):
                self.assertIs(head_indices(layer, groups, cpu), pair)
        self.assertEqual(head_indices.cache_info().misses, 50)
        self.assertEqual(head_indices.cache_info().hits, 150)
        self.assertEqual(first[0][0].tolist(), [2, 0])
        self.assertEqual(first[0][1].tolist(), [1])
        changed = head_indices(0, ((), (0, 1, 2)), cpu)
        self.assertEqual(changed[0].numel(), 0)
        self.assertEqual(changed[0].dtype, torch.long)
        self.assertTrue(head_indices(0, groups, torch.device('meta'))[0].is_meta)

    def test_shift_schedule(self):
        grid = torch.arange(24 * 42).reshape(24, 42)
        for layer, shift in [(0, (0, 0)), (1, (4, 7)), (2, (1, 1)), (49, (4, 3))]:
            rolled = grid.roll(tuple(-s for s in shift), dims=(0, 1))
            windows = rolled.view(3, 8, 3, 14).transpose(1, 2).reshape(9, -1)
            self.assertEqual(shifted_cells(24, 42, layer), tuple(map(tuple, windows.tolist())))

    def test_hybrid_against_explicit_masks(self):
        # Two text rows, one audio row, then 17 video frames with 3 x 6 tokens.
        frames, start, size = 17, 3, 18
        n = start + frames * size
        layout = SimpleNamespace(num_frames=frames, frame_size=(3, 6), seq_len=n,
                                 video_start=start, video_end=n, text_range=(0, 2),
                                 tokens_per_frame=size)
        rng = torch.Generator().manual_seed(12)
        q, k, v = torch.randint(-2, 3, (3, n, 2, 4), generator=rng).float()
        q[..., 0] = k[..., 0] = 1
        # Use different softmax projections to catch accidental reuse in the linear path.
        layer = SimpleNamespace(
            layout=layout, layer_id=1, groups=((1,), (0,)),
            _qkv=lambda x, emb: (-q, k * 0.5, v, (q, k, v)),
            softmax_gate=lambda x: x.new_ones(()),
            orig=SimpleNamespace(to_out=(nn.Identity(),) * 2),
            linear_attention=SimpleNamespace(head_dim=4, norm=nn.Identity(),
                                             output_gate=lambda x: torch.ones_like(v[start:])),
            to_out_linear=nn.Identity(),
        )
        actual = hybrid(layer, torch.zeros(n, 8), None).view(n, 2, 4)
        hits = head_indices.cache_info().hits
        replay = hybrid(layer, torch.zeros(n, 8), None).view_as(actual)
        self.assertEqual(head_indices.cache_info().hits, hits + 1)
        torch.testing.assert_close(replay, actual, atol=0, rtol=0)

        rows = torch.arange(n)
        frame = (rows - start) // size
        anchor = (frame == 0) | (frame == frames - 1)
        video = rows >= start
        spatial = (frame[:, None] // 5 - frame // 5).abs() <= 1
        spatial |= anchor[:, None] | anchor
        # The x-shift wraps the last column into a cell with the first.
        cell = ((rows - start) % size // 6) * 3 + ((rows - start - 1) % 6) // 2
        temporal = cell[:, None] == cell

        for head, near in enumerate((spatial, temporal)):
            local = near | ~video[:, None] | ~video
            logits = -q[:, head] @ k[:, head].T / 4
            soft = logits.masked_fill(~local, -torch.inf).softmax(-1) @ v[:, head]
            # Exclude the softmax video region. Only text is added back to far keys.
            far = ~local | (video[:, None] & (rows < 2))
            if head == 0:
                far[anchor] = False
            scores = q[:, head].relu().square() @ k[:, head].relu().square().T
            scores = scores.masked_fill(~far, 0)
            linear = (scores @ v[:, head]) / scores.sum(-1, keepdim=True).clamp_min(1e-15)
            torch.testing.assert_close(actual[:, head], soft + linear)

    def test_turbo_then_merged_or_live_student(self):
        # Cross the 512-row fold boundary. Exercise the same loader as the real model.
        rng = torch.Generator().manual_seed(5)
        w = torch.randn(513, 8, generator=rng).bfloat16()
        a, b = torch.randn(3, 8, generator=rng), torch.randn(513, 3, generator=rng)
        u, v = torch.randn(64, 8, generator=rng), torch.randn(513, 64, generator=rng)
        x = torch.randn(2, 8, generator=rng).bfloat16()
        turbo_w = (w.float() + b @ a).bfloat16()
        merged_w = (turbo_w.float() + v.bfloat16().float() @ u.bfloat16().float()).bfloat16()
        with TemporaryDirectory() as d:
            turbo, student = Path(d)/'turbo.safetensors', Path(d)/'student.safetensors'
            save_file({'0.0.lora_A.turbo.weight': a, '0.0.lora_B.turbo.weight': b}, turbo)
            save_file({'0.0.lora_A.default.weight': u, '0.0.lora_B.default.weight': v}, student)
            for merge in (True, False):
                base = nn.Linear(8, 513, bias=False, dtype=torch.bfloat16)
                base.weight.requires_grad_(False).copy_(w)
                model = nn.Sequential(nn.Sequential(base))
                load_pairs(model, turbo, 'turbo', 1)
                torch.testing.assert_close(base.weight, turbo_w, atol=0, rtol=0)
                if merge:
                    load_pairs(model, student, 'default', 1)
                    self.assertIs(model[0][0], base)
                    torch.testing.assert_close(base.weight, merged_w, atol=0, rtol=0)
                    reference = x @ merged_w.T
                else:
                    load_pairs(model, student, 'default', 1, merge_student=False)
                    self.assertIsInstance(model[0][0], StudentLinear)
                    reference = x @ turbo_w.T + (x @ u.bfloat16().T) @ v.bfloat16().T
                torch.testing.assert_close(model(x), reference, atol=0, rtol=0)

    def test_reject_nonfinite_merge(self):
        base = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        with self.assertRaises(FloatingPointError):
            fold(base, torch.ones(1, 2), torch.full((2, 1), float('inf')))
