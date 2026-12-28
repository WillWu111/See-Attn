"""Masked ReLU² and shifted head routing used by the student.

Packed rows are [text, stereo audio, video]. Sparse softmax uses QK-norm
and RoPE. The complementary linear path consumes the raw projections.
"""
from dataclasses import dataclass
from functools import lru_cache
from collections import OrderedDict
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SANA_EPS = 1e-15
_GRID = (3, 3)


def head_groups(path):
    data = json.loads(Path(path).read_text())
    if data['source_model'] != 'original_dense_h3_no_adapter':
        raise ValueError('Expected the per-layer head split measured on dense H3')
    result = {}
    for row in data['layers']:
        i = row['layer']
        t, s = tuple(row['temporal_heads']), tuple(row['spatial_heads'])
        if i in result or sorted(t+s) != list(range(56)):
            raise ValueError(f'Invalid head partition in layer {i}')
        result[i] = (t, s)
    if set(result) != set(range(50)):
        raise ValueError('Missing layer in head partition')
    return result


def layer_shift(layer, window):
    if type(layer) is not int or layer < 0:
        raise ValueError('Layer index must be a nonnegative integer')
    if type(window) is not int or window < 1:
        raise ValueError('Window side must be a positive integer')
    return (layer // 2 + (layer % 2) * (window // 2)) % window


def shifted_cells(height, width, layer, grid=_GRID):
    """Original spatial indices in roll(-shift) window order.

    A rolled coordinate (y,x) contains original coordinate (y+dh,x+dw),
    modulo the full image dimensions.  Writing each result to these original
    indices is exactly the inverse roll, without moving positional embeddings.
    """
    if tuple(grid) != _GRID:
        raise ValueError('This experiment retains exactly three-by-three windows')
    if min(height, width) < 3 or height % 3 or width % 3:
        raise ValueError('The retained nine windows require H and W divisible by three')
    wh, ww = height // 3, width // 3
    dh, dw = layer_shift(layer, wh), layer_shift(layer, ww)
    return tuple(tuple(((y + dh) % height) * width + (x + dw) % width
        for y in range(iy * wh, (iy + 1) * wh)
        for x in range(ix * ww, (ix + 1) * ww))
        for iy in range(3) for ix in range(3))


@dataclass(frozen=True)
class Geometry:
    frames: int
    height: int
    width: int
    video_start: int
    seq_len: int

    @property
    def spatial(self):
        return self.height * self.width

    @property
    def video_end(self):
        return self.video_start + self.frames * self.spatial

    @property
    def globals(self):
        return tuple(range(self.video_start)) + tuple(range(self.video_end, self.seq_len))

    def video_rows(self, frames, cell=None):
        cell = range(self.spatial) if cell is None else cell
        return tuple(self.video_start+t*self.spatial+s for t in frames for s in cell)


def geometry(layout):
    height, width = layout.frame_size
    g = Geometry(layout.num_frames, height, width, layout.video_start, layout.seq_len)
    if g.spatial != layout.tokens_per_frame or g.video_end != layout.video_end:
        raise ValueError('Packed layout differs from its declared video geometry')
    return g


def bounds_for_chunk(frames):
    return tuple((max(0, (t//5-1)*5), min(frames-1, (t//5+2)*5-1))
                 for t in range(frames))


def _indices(rows, device):
    return torch.tensor(rows, device=device, dtype=torch.long)


@lru_cache(maxsize=128)
def head_indices(layer, groups, device):
    """Cache both head lists per layer on the input device, after meta initialization.

    Include the immutable partition in the key so loading another head map
    in the same process cannot reuse stale indices.
    """
    return tuple(_indices(ids, device) for ids in groups)


@lru_cache(maxsize=50)
def temporal_plan(g, layer, device):
    cells, subsets = [], []
    if g.globals:
        subsets.append((g.globals, tuple(range(g.seq_len))))
    for cell in shifted_cells(g.height, g.width, layer):
        rows = g.video_rows(range(g.frames), cell)
        subsets.append((rows, g.globals + rows))
        cells.append(_indices(cell, device))
    return tuple(cells), tuple((_indices(q, device), _indices(k, device)) for q, k in subsets)


@lru_cache(maxsize=4)
def spatial_plan(g, device):
    anchors = sorted({0, g.frames-1})
    subsets = [(g.globals+g.video_rows(anchors), tuple(range(g.seq_len)))]
    spans = OrderedDict()
    for t, span in enumerate(bounds_for_chunk(g.frames)):
        if t not in anchors:
            spans.setdefault(span, []).append(t)
    for (lo, hi), frames in spans.items():
        kept = sorted(set(range(lo, hi+1)) | set(anchors))
        subsets.append((g.video_rows(frames), g.globals + g.video_rows(kept)))
    return tuple((_indices(q, device), _indices(k, device)) for q, k in subsets)


def rows_attention(q, k, v, chunk=1024, *, fused=True):
    """Chunk queries only. Each query still sees its complete set of keys."""
    scale = q.shape[-1] ** -0.5
    if fused and q.device.type == 'npu':
        import torch_npu
        kk, vv = k[None].contiguous(), v[None].contiguous()
        return torch.cat([
            torch_npu.npu_fusion_attention(
                x[None].contiguous(), kk, vv, q.shape[1], 'BSND',
                scale=scale, keep_prob=1., sparse_mode=0,
            )[0][0] for x in q.split(chunk)
        ])
    kk, vv = k.transpose(0, 1)[None], v.transpose(0, 1)[None]
    return torch.cat([
        F.scaled_dot_product_attention(
            x.transpose(0, 1)[None], kk, vv, dropout_p=0., scale=scale
        )[0].transpose(0, 1) for x in q.split(chunk)
    ])


def grouped_softmax(q, k, v, rectangles):
    out = torch.empty_like(q)
    for queries, keys in rectangles:
        part = rows_attention(q.index_select(0, queries), k.index_select(0, keys),
                              v.index_select(0, keys))
        out.index_copy_(0, queries, part)
    return out


def _epilogue(branch, readout, gate):
    frames, heads, spatial, dim = readout.shape
    x = readout.permute(0, 2, 1, 3).reshape(frames*spatial, heads, dim)
    return (branch.norm(x)*gate).reshape(frames*spatial, heads*dim)


def sana_statistics(key, value):
    """Accumulate Vᵀφ(K) and the sum of φ(K) in FP32."""
    with torch.autocast(device_type=key.device.type, enabled=False):
        key = torch.relu(key).float().square().contiguous()
        value = value.float().contiguous()
        state = torch.matmul(value.transpose(-1, -2), key)
        normalizer = key.sum(dim=-2)
    return state, normalizer


def gather_additive_far_state(frame_state, frame_normalizer, bounds,
                              text_state=None, text_normalizer=None):
    """Original additive prefix-minus-window gather, including one text state."""
    if frame_state.ndim != 4 or frame_normalizer.ndim != 3:
        raise ValueError('expected [F,H,V,K] and [F,H,K]')
    num_frames = frame_state.shape[0]
    if len(bounds) != num_frames:
        raise ValueError('bounds length mismatch')
    state, normalizer = frame_state.float(), frame_normalizer.float()
    prefix_state, prefix_normalizer = state.cumsum(0), normalizer.cumsum(0)
    lo = torch.tensor([max(0, min(num_frames, int(a))) for a, _ in bounds],
                      device=state.device, dtype=torch.long)
    hi = torch.tensor([max(-1, min(num_frames-1, int(b))) for _, b in bounds],
                      device=state.device, dtype=torch.long)
    valid = lo <= hi
    hi_safe, lo_prev = hi.clamp(0, num_frames-1), (lo-1).clamp(0, num_frames-1)
    local_state, local_norm = prefix_state[hi_safe], prefix_normalizer[hi_safe]
    local_state = local_state-torch.where((lo > 0)[:, None, None, None],
        prefix_state[lo_prev], torch.zeros_like(local_state))
    local_norm = local_norm-torch.where((lo > 0)[:, None, None],
        prefix_normalizer[lo_prev], torch.zeros_like(local_norm))
    local_state = torch.where(valid[:, None, None, None], local_state,
                              torch.zeros_like(local_state))
    local_norm = torch.where(valid[:, None, None], local_norm,
                             torch.zeros_like(local_norm))
    far_state = prefix_state[-1][None]-local_state
    far_norm = prefix_normalizer[-1][None]-local_norm
    if (text_state is None) != (text_normalizer is None):
        raise ValueError('text numerator and normalizer must be paired')
    if text_state is not None:
        far_state = far_state+text_state.float()[None]
        far_norm = far_norm+text_normalizer.float()[None]
    return far_state, far_norm


def _selected_text(text, indices):
    if text is None:
        return None, None
    return text[0].index_select(0, indices), text[1].index_select(0, indices)


def _normalized_readout(query, state, normalizer):
    """query [...,H,S,D], statistics [...,H,D,D]/[...,H,D]."""
    with torch.autocast(device_type=query.device.type, enabled=False):
        q = torch.relu(query).float().square()
        numerator = q@state.transpose(-1, -2)
        denominator = (q*normalizer.unsqueeze(-2)).sum(-1, keepdim=True)
        return numerator/denominator.clamp_min(SANA_EPS)


def temporal_sana(branch, xv, raw, layout, indices, gate, text, cells):
    f, s, n, d = layout.num_frames, layout.tokens_per_frame, len(indices), branch.head_dim
    q, k, v = (x.index_select(1, indices).reshape(f, s, n, d) for x in raw)
    # Each video K/V row contributes once. Summing the disjoint compact cell
    # statistics gives the clip total without a redundant full-video GEMM.
    states, norms = [], []
    for cell in cells:
        kk = k.index_select(1, cell).reshape(-1, n, d).permute(1, 0, 2)
        vv = v.index_select(1, cell).reshape(-1, n, d).permute(1, 0, 2)
        state, norm = sana_statistics(kk, vv)
        states.append(state)
        norms.append(norm)
    states, norms = torch.stack(states), torch.stack(norms)
    total_state, total_norm = states.sum(0), norms.sum(0)
    text_state, text_norm = _selected_text(text, indices)
    if text_state is not None:
        total_state = total_state+text_state
        total_norm = total_norm+text_norm
    output = xv.new_empty((f, s, n, d))
    selected_gate = gate.index_select(1, indices).reshape(f, s, n, d)
    for i, cell in enumerate(cells):
        state, norm = total_state-states[i], total_norm-norms[i]
        query = q.index_select(1, cell).permute(0, 2, 1, 3)
        readout = _normalized_readout(query, state, norm).to(xv.dtype)
        gg = selected_gate.index_select(1, cell).reshape(f*len(cell), n, d)
        output[:, cell] = _epilogue(branch, readout, gg).reshape(f, len(cell), n, d)
    return output.reshape(f*s, n*d)


def spatial_sana(branch, xv, raw, layout, bounds, indices, gate, text=None):
    f, s, n, d = layout.num_frames, layout.tokens_per_frame, len(indices), branch.head_dim
    output = xv.new_zeros((f*s, n*d))
    if f <= 2:
        return output
    inner = slice(s, (f-1)*s)
    q, k, v = (x[inner].index_select(1, indices).reshape(f-2, s, n, d)
               for x in raw)
    state, norm = sana_statistics(k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3))
    text_state, text_norm = _selected_text(text, indices)
    state, norm = gather_additive_far_state(state, norm,
        [(lo-1, hi-1) for lo, hi in bounds[1:-1]], text_state, text_norm)
    readout = _normalized_readout(q.permute(0, 2, 1, 3), state, norm).to(xv.dtype)
    output[inner] = _epilogue(branch, readout, gate[inner].index_select(1, indices))
    return output


def hybrid(self, x, rotary_emb):
    layout = self.layout
    g = geometry(layout)
    cells, temporal = temporal_plan(g, self.layer_id, x.device)
    spatial = spatial_plan(g, x.device)
    groups = head_indices(self.layer_id, self.groups, x.device)
    q, k, v, raw = self._qkv(x, rotary_emb)
    soft = torch.zeros_like(q)
    for ids, plan in zip(groups, (temporal, spatial)):
        if ids.numel():
            part = grouped_softmax(*(t.index_select(1, ids) for t in (q, k, v)), plan)
            soft.index_copy_(1, ids, part)
    soft = soft * self.softmax_gate(x).to(soft.dtype)
    out = self.orig.to_out[1](self.orig.to_out[0](soft.flatten(1).type_as(x)))

    # Text contributes once to the linear statistics. Audio stays on the softmax side.
    start, end = layout.text_range
    text = sana_statistics(*(t[start:end].transpose(0, 1) for t in raw[1:]))
    a, b = g.video_start, g.video_end
    video = tuple(t[a:b] for t in raw)
    branch = self.linear_attention
    gate = branch.output_gate(x[a:b])
    linear = torch.zeros_like(video[0])
    time_ids, space_ids = groups
    if space_ids.numel():
        z = spatial_sana(branch, x[a:b], video, layout, bounds_for_chunk(g.frames),
                         space_ids, gate, text)
        linear.index_copy_(1, space_ids, z.view(b-a, len(space_ids), -1))
    if time_ids.numel():
        # Reuse the identical shifted cells for both the mask and its complement.
        z = temporal_sana(branch, x[a:b], video, layout, time_ids, gate, text, cells)
        linear.index_copy_(1, time_ids, z.view(b-a, len(time_ids), -1))
    extra = self.to_out_linear(linear.flatten(1).type_as(x))
    return torch.cat((out[:a], out[a:b]+extra, out[b:]))


class SeeAttention(nn.Module):
    """A replacement for a single H3 video transformer block's attention."""
    def __init__(self, orig, layer_id, groups):
        super().__init__()
        from src.models.attention_gates import OutputGate
        from src.models.ops.rms_norm import RMSNorm

        self.orig, self.layer_id, self.groups = orig, layer_id, groups
        self.layout = None
        heads, dim = orig.heads, orig.head_dim
        hidden = orig.to_q.in_features
        self.softmax_gate = OutputGate(hidden, heads)
        branch = self.linear_attention = nn.Module()
        branch.head_dim = dim
        branch.output_gate = OutputGate(hidden, heads, dim, bottleneck=dim, init='random')
        branch.norm = RMSNorm(dim)
        self.to_out_linear = nn.Linear(heads*dim, hidden, bias=False)

    def _qkv(self, x, rotary_emb):
        return project(self.orig, x, rotary_emb)

    def forward(self, hidden_states, rotary_emb=None, attention_mask=None):
        if self.layout is None or hidden_states.shape[0] != 1 or attention_mask is not None:
            raise ValueError('Expected one packed H3 prompt with an explicit sequence layout')
        return hybrid(self, hidden_states[0], rotary_emb).unsqueeze(0)


def project(attn, x, rotary_emb):
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
    raw = tuple(p(x).unflatten(-1, (attn.heads, -1))
                for p in (attn.to_q, attn.to_k, attn.to_v))
    q, k = attn.norm_q(raw[0]), attn.norm_k(raw[1])
    if rotary_emb is not None:
        q = _apply_rotary_emb(q[None], *rotary_emb)[0]
        k = _apply_rotary_emb(k[None], *rotary_emb)[0]
    return q, k, raw[2], raw


class RefinerProcessor:
    """The two text-only blocks keep dense attention."""
    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        if hidden_states.shape[0] != 1 or attention_mask is not None:
            raise ValueError('Expected a single packed prompt')
        q, k, v, _ = project(attn, hidden_states[0], rotary_emb)
        y = rows_attention(q, k, v, chunk=2048, fused=False)
        return attn.to_out[1](attn.to_out[0](y.reshape(1, len(y), -1).type_as(q)))
