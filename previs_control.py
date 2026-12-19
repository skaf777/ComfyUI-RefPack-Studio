"""Per-frame filters for the first native video reference."""
import math

import torch
import torch.nn.functional as F


def validate(mode, strength, factor, radius, seed):
    if mode not in ("OFF", "BLUR", "NOISE", "SMOOTH", "SPATIAL_ONLY"):
        raise ValueError(f"Unknown previs_mode: {mode}")
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("previs_strength must be between 0 and 1")
    if mode == "NOISE" and strength > 0.8:
        raise ValueError("NOISE previs_strength must be between 0 and 0.8")
    if mode == "BLUR" and not 2 <= factor <= 8:
        raise ValueError("blur_factor must be between 2 and 8")
    if mode == "SMOOTH" and not 1 <= radius <= 4:
        raise ValueError("smooth_radius must be between 1 and 4")
    if mode == "NOISE" and not 0 <= seed <= 2**63 - 1:
        raise ValueError("noise_seed must be between 0 and 2^63-1")


def blur_video_latent(z, strength, factor):
    if strength == 0:
        return z
    if not isinstance(z, torch.Tensor) or z.ndim != 5 or z.shape[:2] != (1, 24) or not z.is_floating_point() or min(z.shape[2:]) < 1:
        raise ValueError("BLUR expects a floating point H3 video latent [1,24,T,H,W]")
    if not torch.isfinite(z).all():
        raise ValueError("BLUR video latent must be finite")
    _, _, t, h, w = z.shape
    x = z.float()
    flat = x.transpose(1, 2).reshape(t, 24, h, w)
    coarse = F.adaptive_avg_pool2d(flat, (max(1, h // factor), max(1, w // factor)))
    low = F.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)
    low = low.reshape(1, t, 24, h, w).transpose(1, 2)
    return torch.lerp(x, low, strength).to(z.dtype)


def noise_video_latent(z, strength, seed):
    if not math.isfinite(strength) or not 0 <= strength <= 0.8:
        raise ValueError("NOISE previs_strength must be between 0 and 0.8")
    if not isinstance(seed, int) or not 0 <= seed <= 2**63 - 1:
        raise ValueError("noise_seed must be between 0 and 2^63-1")
    if not isinstance(z, torch.Tensor) or z.ndim != 5 or z.shape[:2] != (1, 24) or not z.is_floating_point() or min(z.shape[2:]) < 1:
        raise ValueError("NOISE expects a floating point H3 video latent [1,24,T,H,W]")
    if not torch.isfinite(z).all():
        raise ValueError("NOISE video latent must be finite")
    if strength == 0:
        return z
    x = z.float()
    mean = x.mean(dim=(2, 3, 4), keepdim=True)
    std = x.std(dim=(2, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-6)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(x.shape, generator=generator, dtype=torch.float32, device="cpu").to(x.device)
    result = (mean + math.sqrt(1.0 - strength) * (x - mean) + math.sqrt(strength) * std * noise).to(z.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("NOISE produced non-finite video latent values")
    return result


def smooth_video_rgb(frames, strength, radius, chunk=8):
    if strength == 0:
        return frames
    if not isinstance(frames, torch.Tensor) or frames.ndim != 4 or frames.shape[-1] != 3 or not frames.is_floating_point() or min(frames.shape[:3]) < 1:
        raise ValueError("SMOOTH expects floating point RGB frames [F,H,W,3]")
    out = torch.empty_like(frames)
    sigma_space = max(radius / 1.5, 0.5)
    for start in range(0, frames.shape[0], chunk):
        rgb = frames[start:start + chunk].permute(0, 3, 1, 2).float()
        if not torch.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError("SMOOTH RGB frames must be finite and in [0,1]")
        h, w = rgb.shape[-2:]
        padded = F.pad(rgb, (radius,) * 4, mode="replicate")
        acc = torch.zeros_like(rgb)
        denom = torch.zeros_like(rgb[:, :1])
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                q = padded[..., radius + dy:radius + dy + h, radius + dx:radius + dx + w]
                distance = (q - rgb).square().mean(dim=1, keepdim=True)
                weight = torch.exp(-distance / (2 * 0.08**2) - (dx*dx + dy*dy) / (2 * sigma_space**2))
                acc += q * weight
                denom += weight
        out[start:start + rgb.shape[0]] = torch.lerp(rgb, acc / denom, strength).permute(0, 2, 3, 1).to(frames.dtype)
    return out
