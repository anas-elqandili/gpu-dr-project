"""GPU (torch) equivalents of the reference filters in src/filters_cpu.py (assignment A4).

All functions take a (N,3,H,W) float tensor on the GPU and process the whole
batch at once. Tolerances are defined in tests/test_cpu_gpu_equivalence.py.
"""
import torch
import torch.nn.functional as F



def gaussian_blur_gpu(t, ksize=5, sigma=1.0):
    """Apply Gaussian blur to a BCHW batch using grouped convolution."""

    # OpenCV convention: kernel size must be odd
    k = ksize if ksize % 2 == 1 else ksize + 1

    if k < 1:
        raise ValueError("ksize must be positive")

    if sigma <= 0:
        raise ValueError("sigma must be positive")

    # Build the 1D Gaussian kernel directly on the GPU
    coords = torch.arange(
        k, device=t.device, dtype=t.dtype
    ) - (k - 1) / 2

    kernel_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()

    # Build the 2D Gaussian kernel
    kernel_2d = torch.outer(kernel_1d, kernel_1d)

    # One kernel per channel: (C, 1, k, k)
    channels = t.shape[1]
    weight = kernel_2d.view(1, 1, k, k).expand(
        channels, 1, k, k
    ).contiguous()

    # OpenCV BORDER_REFLECT_101 corresponds to PyTorch reflect
    pad = k // 2
    x = F.pad(t, (pad, pad, pad, pad), mode="reflect")

    # Process all channels independently
    return F.conv2d(x, weight, groups=channels)




def median_filter_gpu(t, ksize=5):
    """Apply median filtering to a BCHW batch using GPU operations."""

    # OpenCV convention: kernel size must be odd
    k = ksize if ksize % 2 == 1 else ksize + 1

    if k < 1:
        raise ValueError("ksize must be positive")

    n, c, h, w = t.shape
    pad = k // 2

    # OpenCV medianBlur uses replicated borders
    x = F.pad(t, (pad, pad, pad, pad), mode="replicate")

    # Extract all local neighborhoods
    patches = F.unfold(x, kernel_size=k)

    # Reshape: (N, C, k*k, H, W)
    patches = patches.view(n, c, k * k, h, w)

    # Median over each neighborhood
    result = patches.median(dim=2).values

    return result



# TODO(A4.11): pick ONE of the filters above and implement a second GPU version with a
# different tool (CuPy cupyx.scipy.ndimage, a Numba CUDA kernel, or separable convolutions).
# Put it in this file under a clear name and compare both versions against the CPU
# reference in speed and in maximum absolute difference. Which would you ship, and why?


def green_channel_gpu(t):
    """TODO(A4.9): the green channel as a (N,1,H,W) tensor (a view, no copy)."""
    raise NotImplementedError("TODO(A4.9): green_channel_gpu")



def contrast_stretch_gpu(t):
    """Per-image contrast stretching using the 1st and 99th percentiles."""

    n = t.shape[0]

    # Flatten each image independently
    flat = t.reshape(n, -1)

    # Compute the 1st and 99th percentiles
    lo = torch.quantile(flat, 0.01, dim=1).view(n, 1, 1, 1)
    hi = torch.quantile(flat, 0.99, dim=1).view(n, 1, 1, 1)

    # Normalize and clamp to [0, 1]
    stretched = (t - lo) / (hi - lo).clamp(min=1e-6)

    return stretched.clamp(0, 1)
