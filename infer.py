"""Run the released SEE-Attn four-step text-to-video and audio model."""
import argparse
from datetime import timedelta
import gc
import os
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from see_attn.pipeline import PROFILES, generate, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vdn', required=True, type=Path, help='OpenVDN snapshot root')
    parser.add_argument('--weights', type=Path, help='SEE-Attn snapshot root')
    parser.add_argument('--merge-student', action=argparse.BooleanOptionalAction, default=True,
                        help='Merge the student LoRA on CPU before sampling (default: enabled)')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--prompt-cache', type=Path, help='OpenVDN Qwen3-VL prompt .pt')
    source.add_argument('--decode-only', type=Path, help='Previously saved latent .safetensors')
    parser.add_argument('--device', choices=['npu', 'cuda'], default='npu')
    parser.add_argument('--frames', type=int, choices=sorted(PROFILES),
                        help='Native H3 output length. Sampling defaults to 124. Decode infers the length.')
    parser.add_argument('--seed', type=int, default=723)
    parser.add_argument('--out', type=Path, default=Path('outputs/see-attn.mp4'))
    parser.add_argument('--save-latents', type=Path)
    args = parser.parse_args()
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if args.prompt_cache and not args.weights:
        parser.error('--weights is required for sampling')
    if args.decode_only and (args.save_latents or args.frames is not None or world > 1):
        parser.error('--decode-only requires one process. Omit --frames and --save-latents')
    if args.out.suffix.lower() != '.mp4':
        parser.error('Specify an .mp4 output path')
    if args.save_latents and args.save_latents.suffix != '.safetensors':
        parser.error('Use .safetensors for --save-latents')
    if args.device == 'npu':
        os.environ.setdefault('CLOSE_MATMUL_K_SHIFT', '1')
        import torch_npu  # noqa: F401
    device = torch.device(args.device, local_rank)
    accelerator = getattr(torch, args.device)
    accelerator.set_device(local_rank)
    torch.manual_seed(42)
    if args.device == 'npu':
        for name in ('matmul', 'conv'):
            option = getattr(accelerator, name, None)
            if hasattr(option, 'allow_hf32'):
                option.allow_hf32 = False
    if world > 1:
        dist.init_process_group('hccl' if args.device == 'npu' else 'nccl',
                                timeout=timedelta(minutes=45))
    try:
        if args.decode_only:
            data = load_file(str(args.decode_only))
            v, a = data['video_latents'], data['audio_latents']
        else:
            if args.device == 'npu':
                torch.use_deterministic_algorithms(True)
            v, a = generate(args.vdn, args.weights, args.prompt_cache, device, world,
                            args.seed, args.frames or 124, merge_student=args.merge_student)
            if args.device == 'npu':
                torch.use_deterministic_algorithms(False)
        if world > 1:
            dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    if rank == 0:
        if args.save_latents:
            args.save_latents.parent.mkdir(parents=True, exist_ok=True)
            save_file(dict(video_latents=v, audio_latents=a), str(args.save_latents))
        gc.collect()
        accelerator.empty_cache()
        decode(args.vdn, v, a, device, args.out)
        print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
