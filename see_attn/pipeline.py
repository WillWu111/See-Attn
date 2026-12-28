"""Packed, batch-one MiniMax H3 inference. Supports both native clip lengths."""
from pathlib import Path

import torch

from .weights import load_model, place_model

# Native video latents (C, T, H, W) and audio tokens per stereo channel.
PROFILES = {
    124: ((24, 37, 48, 84), 207),
    345: ((24, 102, 48, 84), 575),
}
STEPS = 4
VIDEO_SHIFT = 12.
AUDIO_SHIFT = 3.


def latent_frames(video, audio):
    """Recover the requested output length from a matching latent pair."""
    for frames, (shape, hops) in PROFILES.items():
        if video.shape == (1, *shape) and audio.shape == (2, 32, hops):
            return frames
    raise ValueError(f'Expected matched H3 video and audio latents, got {video.shape}, {audio.shape}')


def unpack(video, audio, frames):
    (c, t, h, w), hops = PROFILES[frames]
    v = video.reshape(t, h//2, w//2, c, 1, 2, 2).permute(3, 0, 4, 1, 5, 2, 6)
    return (v.reshape(1, c, t, h, w).cpu().contiguous(),
            audio.reshape(2, hops, 32).permute(0, 2, 1).cpu().contiguous())


def load_prompt(path, device, frames):
    from src.training.t2va_batch import PackedPrompt

    packet = torch.load(path, map_location='cpu', weights_only=True)
    embeds, tags = packet['prompt_embeds'], packet['text_token_tags']
    if embeds.ndim == 3 and embeds.shape[0] == 1:
        embeds = embeds[0]
    if (embeds.ndim != 2 or embeds.shape[1] != 5120 or not len(embeds)
            or tags.shape != embeds.shape[:1] or not torch.isfinite(embeds).all()
            or not (tags == 1).all()):
        raise ValueError('Expected an OpenVDN text cache with [L,5120] features and [L] text tags')
    return PackedPrompt(embeds, tags.long(), *PROFILES[frames], device)


@torch.no_grad()
def generate(vdn, weights, prompt, device, world, seed, frames, *, merge_student=True):
    from src.training.t2va_batch import (
        initial_noise, few_step_sigmas, few_step_timesteps, euler_blend,
    )

    model = load_model(vdn, weights, merge_student=merge_student)
    model = place_model(model, device, world)
    packed = load_prompt(prompt, device, frames)
    for block in model.transformer_blocks:
        block.attn.layout = packed.layout
    generator = torch.Generator(device=device).manual_seed(seed)
    video, audio = initial_noise(*PROFILES[frames], generator, device)
    if world > 1:
        # Every rank evaluates the same document with sharded weights.
        torch.distributed.broadcast(video, 0)
        torch.distributed.broadcast(audio, 0)
    tv, ta = few_step_timesteps(STEPS, VIDEO_SHIFT, AUDIO_SHIFT)
    sv, sa = few_step_sigmas(STEPS, VIDEO_SHIFT, AUDIO_SHIFT)
    for i in range(STEPS):
        vp, ap = model(**packed.inputs(video, audio, float(tv[i]), float(ta[i])))
        video = euler_blend(video, vp[0].float(), tv[i], sv[i], sv[i+1])
        audio = euler_blend(audio, ap[0].float(), ta[i], sa[i], sa[i+1])
        if not (torch.isfinite(video).all() and torch.isfinite(audio).all()):
            raise FloatingPointError(f'Nonfinite prediction at step {i+1}')
        print(f'Denoised {i+1}/{STEPS}', flush=True)
    return unpack(video, audio, frames)


def _vae(cls, path, device, video=False):
    model = cls.from_pretrained(str(path), torch_dtype=torch.bfloat16, local_files_only=True)
    model.eval().requires_grad_(False)
    if video:
        del model.encoder, model.quant_conv
        model.enable_tiling(tile_sample_min_height=256, tile_sample_min_width=256,
                            tile_sample_min_overlap_height=64, tile_sample_min_overlap_width=64)
        model.disable_slicing()
    # Preserve the FP32 RoPE grids when converting the learned parameters.
    rope = {k: v.clone() for k, v in model.named_buffers()
            if 'inv_freq' in k and v.dtype == torch.float32}
    model.to(device=device, dtype=torch.bfloat16)
    for key, value in rope.items():
        parent, _, name = key.rpartition('.')
        setattr(model.get_submodule(parent), name, value.to(device))
    return model


def _denormalize(model, z, device):
    shape = (1, z.shape[1]) + (1,)*(z.ndim-2)
    mean = torch.tensor(model.config.latents_mean, device=device).reshape(shape)
    std = torch.tensor(model.config.latents_std, device=device).reshape(shape)
    return z.to(device)*std + mean


@torch.no_grad()
def decode(vdn, video, audio, device, output):
    from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
    from diffusers.utils.export_utils import encode_video

    frames = latent_frames(video, audio)
    _, hops = PROFILES[frames]
    base = Path(vdn)/'h3-base'
    audio_vae = _vae(AutoencoderKLMiniMaxH3Audio, base/'audio_vae', device)
    rate = int(audio_vae.config.sampling_rate)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        wav = audio_vae.decode(_denormalize(audio_vae, audio, device), return_dict=False)[0]
    if wav.shape != (2, 1, hops*800) or rate != 32000 or not torch.isfinite(wav).all():
        raise ValueError('Unexpected H3 stereo waveform')
    wav = wav[:, 0].float().cpu().contiguous()
    del audio_vae
    vae = _vae(AutoencoderKLMiniMaxH3, base/'vae', device, video=True)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        y = vae.decode(_denormalize(vae, video, device), return_dict=False)[0]
    if y.shape != (1, 3, frames, 768, 1344):
        raise ValueError(f'Unexpected H3 decode shape {y.shape}')
    mean = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1, 1)
    chunks = []
    for chunk in y.split(17, dim=2):
        if not torch.isfinite(chunk).all():
            raise FloatingPointError('Nonfinite decoder output')
        rgb = (chunk.float()*std + mean).clamp_(0, 1)
        chunks.append((rgb[0].permute(1, 2, 3, 0)*255).round().byte().cpu())
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    pending = output.with_suffix('.partial.mp4')
    encode_video(iter(chunks), fps=24, output_path=str(pending), audio=wav,
                 audio_sample_rate=rate, video_chunks_number=len(chunks))
    pending.replace(output)
