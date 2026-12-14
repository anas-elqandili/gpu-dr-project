"""GPU (PyTorch/CUDA) preprocessing: batched tensor ops, no CPU round-trips.

Assignment A4. Every function works on a whole batch (N,3,H,W) at once and must
match the CPU reference in src/preprocess_cpu.py within the tolerances checked
by tests/test_cpu_gpu_equivalence.py. Do not loop over images in Python.
"""
import numpy as np
import torch
import torch.nn.functional as F


def circular_crop_gpu(t):
    """Zero everything outside the fundus circle.

    t: (N,3,H,W) float tensor.
    """
    _, _, h, w = t.shape

    # Same centre and radius as the CPU implementation
    center_y = h // 2
    center_x = w // 2
    radius = max(min(h, w) // 2 - 2, 1)

    # Create coordinates directly on the GPU
    y = torch.arange(h, device=t.device)
    x = torch.arange(w, device=t.device)

    yy, xx = torch.meshgrid(y, x, indexing="ij")

    # Create circular mask
    mask = (
        (yy - center_y) ** 2 +
        (xx - center_x) ** 2
    ) <= radius ** 2

    # Shape: (1, 1, H, W), broadcast over batch and channels
    mask = mask.unsqueeze(0).unsqueeze(0)

    return t * mask.to(dtype=t.dtype)


def normalize_gpu(t):
    """Apply ImageNet normalization to a GPU batch."""

    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        device=t.device,
        dtype=t.dtype
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225],
        device=t.device,
        dtype=t.dtype
    ).view(1, 3, 1, 1)

    return (t - mean) / std


def clahe_gpu(t, clip=2.0, grid=8):
    """Batched CLAHE-like luminance equalization using PyTorch."""

    n, c, h, w = t.shape
    tile_h = h // grid
    tile_w = w // grid

    # Preserve the image if tiles cannot be formed
    if tile_h == 0 or tile_w == 0:
        return t

    # Only process the area covered by complete tiles
    usable_h = tile_h * grid
    usable_w = tile_w * grid

    region = t[:, :, :usable_h, :usable_w]
    luminance = region.mean(dim=1, keepdim=True)

    # Convert luminance to integer histogram bins
    pixels = (luminance[:, 0] * 255).long().clamp(0, 255)

    # Extract all tiles at once: (N, grid*grid, tile_pixels)
    tiles = pixels.unfold(1, tile_h, tile_h).unfold(2, tile_w, tile_w)
    tiles = tiles.contiguous().view(n, grid * grid, tile_h * tile_w)

    # One histogram per tile
    hist = torch.zeros(
        n, grid * grid, 256,
        device=t.device,
        dtype=torch.float32
    )

    hist.scatter_add_(
        2,
        tiles,
        torch.ones_like(tiles, dtype=torch.float32)
    )

    # Clip histogram
    tile_pixels = tile_h * tile_w
    clip_limit = max(int(clip * tile_pixels / 256), 1)

    excess = (hist - clip_limit).clamp(min=0).sum(dim=2, keepdim=True)
    hist = hist.clamp(max=clip_limit)

    # Redistribute excess uniformly
    hist = hist + excess / 256.0

    # Cumulative distribution -> mapping table
    cdf = hist.cumsum(dim=2)
    cdf_min = cdf[:, :, :1]
    denominator = (cdf[:, :, -1:] - cdf_min).clamp(min=1)

    lut = ((cdf - cdf_min) / denominator * 255).clamp(0, 255)

    # Reshape LUTs into a grid of tiles
    lut = lut.view(n, grid, grid, 256)
    lut = lut.permute(0, 3, 1, 2)

    # Interpolate LUTs spatially
    lut = F.interpolate(
        lut,
        size=(usable_h, usable_w),
        mode="bilinear",
        align_corners=False
    )

    # Restore LUT layout
    lut = lut.permute(0, 2, 3, 1)

    # Look up each original pixel's equalized luminance
    indices = pixels.unsqueeze(-1)
    equalized = torch.gather(lut, 3, indices).squeeze(-1) / 255.0

    # Scale RGB channels according to luminance change
    ratio = (equalized + 1e-6) / (luminance[:, 0] + 1e-6)
    enhanced = region * ratio.unsqueeze(1)
    enhanced = enhanced.clamp(0, 1)

    # Keep leftover pixels unchanged
    output = t.clone()
    output[:, :, :usable_h, :usable_w] = enhanced

    return output


def augment_gpu(t):
    """Batched random horizontal flip and rotation on GPU."""

    n, c, h, w = t.shape
    device = t.device
    dtype = t.dtype

    # One random flip decision per image
    flip = torch.rand(n, device=device) < 0.5
    x = torch.where(
        flip.view(n, 1, 1, 1),
        torch.flip(t, dims=[3]),
        t
    )

    # One random rotation angle per image, in [-10, 10] degrees
    angles = (torch.rand(n, device=device) * 20.0 - 10.0)
    angles = angles * (torch.pi / 180.0)

    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    theta = torch.zeros(n, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a

    # Generate sampling grid and rotate
    grid = F.affine_grid(theta, x.size(), align_corners=False)

    return F.grid_sample(
        x,
        grid,
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False
    )


def to_float_bchw(x, device):
    """Convert input batch to float32 BCHW on the target device."""

    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)

        # NumPy input is NHWC
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)

    # Transfer to GPU before conversion/scaling
    x = x.to(device=device, non_blocking=True)

    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    else:
        x = x.float()

    return x.contiguous()


def preprocess_batch_gpu(images, cfg, augment=False, device="cuda"):
    """Apply the complete preprocessing pipeline on GPU."""

    p = cfg["preprocess"]

    # Transfer and convert the batch
    x = to_float_bchw(images, device)

    # Data augmentation (training only)
    if augment:
        x = augment_gpu(x)

    # Gamma correction
    gamma = p.get("gamma", 1.0)
    if abs(gamma - 1.0) > 1e-6:
        x = x.clamp(0, 1).pow(gamma)

    # CLAHE
    if p.get("clahe", False):
        x = clahe_gpu(x)

    # Circular crop
    if p.get("circular_crop", False):
        x = circular_crop_gpu(x)

    # ImageNet normalization
    if p.get("normalize", False):
        x = normalize_gpu(x)

    return x
