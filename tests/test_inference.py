"""Small CPU oracles for the released attention and adapter paths."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from see_attn.attention import hybrid, shifted_cells
from see_attn.weights import StudentLinear, fold


class InferenceTest(unittest.TestCase):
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

    def test_turbo_fold_then_live_student(self):
        # Cross the 512-row fold boundary and check the separate student update.
        rng = torch.Generator().manual_seed(5)
        base = nn.Linear(8, 513, bias=False, dtype=torch.bfloat16)
        base.weight.requires_grad_(False).normal_(generator=rng)
        a, b = torch.randn(3, 8, generator=rng), torch.randn(513, 3, generator=rng)
        expected = (base.weight.float() + b @ a).bfloat16()
        fold(base, a, b)
        torch.testing.assert_close(base.weight, expected)
        u, v = torch.randn(64, 8, generator=rng), torch.randn(513, 64, generator=rng)
        x = torch.randn(2, 8, generator=rng).bfloat16()
        result = StudentLinear(base, u, v)(x)
        reference = x @ expected.T + (x @ u.bfloat16().T) @ v.bfloat16().T
        torch.testing.assert_close(result, reference)
