"""Assemble H3 with Turbo first, then the merged or live SEE-Attn adapter."""
import hashlib
import json
from contextlib import ExitStack
from functools import wraps
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import safe_open

from .attention import SeeAttention, RefinerProcessor, head_groups

TURBO_PATH = 'stage-dmd-step-250/adapters/turbo/adapter_model.safetensors'
TURBO_SHA = '24fc93c82fe84dc45d0627f4e72c637bc387d282ba18f60ed3b7f8c81089392c'
MANIFEST_SHA = '098e04c39d6cd78059415b3b7b7cc895f4fc476a58de4c453d1647ca422b325d'


def check(path, expected):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f'Unexpected SHA-256 for {path}. Check the checkpoint and revision.')


def check_release(root):
    root = Path(root)
    check(root/'SHA256SUMS', MANIFEST_SHA)
    sums = (root/'SHA256SUMS').read_text().splitlines()
    for line in sums:
        expected, name = line.split()
        check(root/name, expected)
    return head_groups(root/'h3_head_groups.json')


def branch_index(root):
    index = json.loads((root/'linear_branch.safetensors.index.json').read_text())
    return index['weight_map']


class StudentLinear(nn.Module):
    """Keep the rank-64 update separate, as in the original BF16 forward."""
    def __init__(self, base, a, b):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(a.to(base.weight), requires_grad=False)
        self.b = nn.Parameter(b.to(base.weight), requires_grad=False)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b)


@torch.no_grad()
def fold(base, a, b):
    # Both released adapters have alpha == rank. Round once per merge.
    if (a.shape[1], b.shape[0], a.shape[0]) != (base.in_features, base.out_features, b.shape[1]):
        raise ValueError('LoRA projection shape mismatch')
    a = a.float()
    for start in range(0, b.shape[0], 512):
        w = base.weight[start:start+512]
        merged = (w.float() + b[start:start+len(w)].float() @ a).to(w.dtype)
        if not torch.isfinite(merged).all():
            raise FloatingPointError('Nonfinite weight after LoRA merge')
        w.copy_(merged)


def load_pairs(model, path, name, expected, *, merge_student=True):
    with safe_open(str(path), framework='pt', device='cpu') as f:
        key_a, key_b = (f'.lora_{side}.{name}.weight' for side in 'AB')
        names = [key[:-len(key_a)] for key in f.keys() if key.endswith(key_a)]
        if len(names) != expected or set(f.keys()) != {p+k for p in names for k in (key_a, key_b)}:
            raise ValueError(f'Expected {expected} complete {name} LoRA pairs')
        for target in names:
            base = model.get_submodule(target)
            a, b = f.get_tensor(target+key_a), f.get_tensor(target+key_b)
            if not isinstance(base, nn.Linear) or b.shape != (base.out_features, a.shape[0]) or a.shape[1] != base.in_features:
                raise ValueError(f'Unexpected target geometry at {target}')
            if name == 'turbo':
                fold(base, a, b)
            elif name == 'default' and a.shape[0] == 64:
                if merge_student:
                    # Match the live adapter's factor precision before the FP32 merge.
                    fold(base, a.to(base.weight), b.to(base.weight))
                else:
                    parent, leaf = target.rsplit('.', 1)
                    setattr(model.get_submodule(parent), leaf, StudentLinear(base, a, b))
            else:
                raise ValueError(f'Unexpected student rank or adapter at {target}')


def chunk_ff(fn):
    @wraps(fn)
    def apply(x):
        return torch.cat([fn(part) for part in x.split(2048, dim=-2)], dim=-2)
    return apply


def block_inputs(fn):
    from torch.utils._pytree import tree_map

    def cast(v):
        return v.bfloat16() if torch.is_tensor(v) and v.is_floating_point() else v

    @wraps(fn)
    def apply(*args, **kwargs):
        return fn(*tree_map(cast, args), **tree_map(cast, kwargs))
    return apply


@torch.no_grad()
def load_model(vdn, weights, *, merge_student=True):
    from diffusers import MiniMaxH3Transformer3DModel

    vdn, weights = Path(vdn), Path(weights)
    groups = check_release(weights)
    check(vdn/TURBO_PATH, TURBO_SHA)
    print('Loading H3 and applying OpenVDN Turbo on CPU', flush=True)
    model, report = MiniMaxH3Transformer3DModel.from_pretrained(
        str(vdn/'h3-base'/'transformer'), torch_dtype=torch.bfloat16,
        local_files_only=True, output_loading_info=True,
    )
    for field in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
        if report.get(field):
            raise ValueError(f'Base model {field}: {report[field][:3]}')
    if len(model.transformer_blocks) != 50 or model.config.num_attention_heads != 56:
        raise ValueError('SEE-Attn requires the full 50-block, 56-head H3 backbone')
    model.eval().requires_grad_(False)
    model.disable_gradient_checkpointing()
    index = branch_index(weights)
    with ExitStack() as stack:
        files = {name: stack.enter_context(safe_open(str(weights/name), framework='pt', device='cpu'))
                 for name in set(index.values())}
        loaded = set()
        for i, block in enumerate(model.transformer_blocks):
            # Avoid allocating another FP32 copy of each projection.
            with torch.device('meta'):
                attn = SeeAttention(block.attn, i, groups[i])
            prefix = f'transformer_blocks.{i}.attn.'
            keys = [k for k, _ in attn.named_parameters() if not k.startswith('orig.')]
            if len(keys) != 7:
                raise ValueError('Incorrect branch structure')
            for key in keys:
                tensor = files[index[prefix+key]].get_tensor(prefix+key)
                target, leaf = key.rsplit('.', 1)
                module = attn.get_submodule(target)
                if getattr(module, leaf).shape != tensor.shape:
                    raise ValueError(f'Incorrect parameter shape at {prefix+key}')
                setattr(module, leaf, nn.Parameter(tensor.bfloat16(), requires_grad=False))
                loaded.add(prefix+key)
            block.attn = attn
            block.ff.forward = chunk_ff(block.ff.forward)
            block.forward = block_inputs(block.forward)
        if loaded != set(index) or sum(len(f.keys()) for f in files.values()) != len(loaded):
            raise ValueError('Unexpected unused branch tensors')
    # The student was trained on the already rounded Turbo backbone.
    load_pairs(model, vdn/TURBO_PATH, 'turbo', 363)
    print('Merging student LoRA on CPU' if merge_student else 'Using live student LoRA', flush=True)
    load_pairs(model, weights/'student_lora.safetensors', 'default', 208,
               merge_student=merge_student)
    for block in model.token_refiner.refiner_blocks:
        block.attn.set_processor(RefinerProcessor())
    return model.eval().requires_grad_(False)


def place_model(model, device, world):
    if world > 1:
        # One rank per accelerator. Only the block stack is sharded. The input,
        # timestep and output projections retain the checkpoint's FP32 policy.
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        mesh = init_device_mesh(device.type, (world,))
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
        blocks = (*model.transformer_blocks, *model.token_refiner.refiner_blocks)
        replicated = set(model.parameters()).difference(
            p for block in blocks for p in block.parameters()
        )
        for block in blocks:
            fully_shard(block, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
        # PyTorch 2.7 retains the root's full parameters after forward. Make
        # the parent the root, so each child releases its gathered weights.
        fully_shard(model, mesh=mesh, ignored_params=replicated)
    return model.to(device)
