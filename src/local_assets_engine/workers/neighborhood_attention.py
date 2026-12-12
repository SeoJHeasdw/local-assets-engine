"""2D neighborhood attention in plain PyTorch, with NATTEN's ``na2d`` semantics.

NAF (Pixal3D's feature upsampler) calls NATTEN's CUDA kernel. This replaces it on MPS
and CPU. It runs in the Pixal3D environment and must not import ``local_assets_engine``.

Semantics (NATTEN ``na2d``, no causal mask, stride 1):
- Tokens split into dilation groups by ``(row % dh, col % dw)``. Each group is attended
  separately on its own subsampled grid.
- In a group of length ``L``, the query at position ``p`` attends to the ``K`` consecutive
  positions starting at ``clamp(p - K // 2, 0, L - K)``. Near the edges the window shifts
  inward instead of shrinking, so every query sees exactly ``K`` neighbors per axis.
- Scores are scaled by ``scale`` (default ``head_dim ** -0.5``) and softmaxed over the
  ``Kh * Kw`` neighbors.

Layout is NATTEN's: ``q, k: [B, H, W, heads, D]``, ``v: [B, H, W, heads, Dv]``.
"""

from __future__ import annotations

import torch


def window_starts(length: int, kernel: int, device) -> torch.Tensor:
    """First neighbor index for every position of an axis of ``length`` tokens."""
    if length < kernel:
        raise ValueError(f"neighborhood {kernel} is larger than the axis ({length})")
    positions = torch.arange(length, device=device)
    return (positions - kernel // 2).clamp(0, length - kernel)


def _group(q, k, v, kernel, scale, budget):
    """Neighborhood attention on one dilation group (no dilation left)."""
    batch, height, width, heads, depth = q.shape
    kh, kw = kernel
    rows = window_starts(height, kh, q.device)[:, None] + torch.arange(kh, device=q.device)  # [H, Kh]
    cols = window_starts(width, kw, q.device)[:, None] + torch.arange(kw, device=q.device)   # [W, Kw]
    out = torch.empty(batch, height, width, heads, v.shape[-1], device=q.device, dtype=v.dtype)
    # Rows per pass so the gathered neighbors stay under ``budget`` elements.
    step = max(1, budget // (width * kh * kw * heads * (depth + v.shape[-1])))
    for top in range(0, height, step):
        r = rows[top:top + step]                                  # [h, Kh]
        # Gather each query's Kh x Kw neighbors: [B, h, W, Kh, Kw, heads, C]
        index_r = r[:, None, :, None].expand(-1, width, -1, kw)   # [h, W, Kh, Kw]
        index_c = cols[None, :, None, :].expand(r.shape[0], -1, kh, -1)
        keys = k[:, index_r, index_c]                             # [B, h, W, Kh, Kw, heads, D]
        values = v[:, index_r, index_c]
        query = q[:, top:top + step]                              # [B, h, W, heads, D]
        scores = torch.einsum("bhwnd,bhwijnd->bhwnij", query.float(), keys.float()) * scale
        weights = scores.flatten(-2).softmax(dim=-1).view_as(scores)
        out[:, top:top + step] = torch.einsum("bhwnij,bhwijnd->bhwnd", weights, values.float()).to(v.dtype)
    return out


def na2d(q, k, v, kernel_size, dilation=1, scale=None, budget=1 << 28):
    """NATTEN-compatible ``na2d(q, k, v, kernel_size, dilation)`` for any device."""
    kernel = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
    dil = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
    if any(size % 2 == 0 for size in kernel):
        raise ValueError("NATTEN neighborhoods have odd kernel sizes")
    if q.shape[:4] != k.shape[:4] or k.shape[:4] != v.shape[:4]:
        raise ValueError("q, k and v must share [B, H, W, heads]")
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    height, width = q.shape[1:3]
    if height < kernel[0] * dil[0] or width < kernel[1] * dil[1]:
        raise ValueError("input is smaller than kernel_size * dilation")
    out = torch.empty(*q.shape[:4], v.shape[-1], device=q.device, dtype=v.dtype)
    for row in range(dil[0]):
        for col in range(dil[1]):
            part = (slice(None), slice(row, None, dil[0]), slice(col, None, dil[1]))
            out[part] = _group(q[part], k[part], v[part], kernel, scale, budget)
    return out


def natten_stub():
    """A ``natten`` module whose ``na2d`` is :func:`na2d`, for code that imports NATTEN.

    NAF tries the legacy ``natten.functional`` first and falls back to ``from natten import
    na2d``. The stub has no ``functional``, so NAF takes the modern path, which calls
    ``na2d(q, k, v, kernel_size=..., dilation=..., stride=1, backend=...)``.
    """
    import types

    def na2d_compat(q, k, v, kernel_size, dilation=1, stride=1, backend=None, scale=None, **unused):
        if stride not in (1, (1, 1)):
            raise ValueError("only stride 1 is supported")
        if unused.get("is_causal"):
            raise ValueError("causal neighborhoods are not supported")
        return na2d(q, k, v, kernel_size, dilation, scale)

    module = types.ModuleType("natten")
    module.na2d = na2d_compat
    module.__local_assets_stub__ = True
    return module
