"""The plain-PyTorch neighborhood attention matches NATTEN's definition."""

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

WORKER = Path(__file__).resolve().parents[1] / "src/local_assets_engine/workers/neighborhood_attention.py"
spec = importlib.util.spec_from_file_location("neighborhood_attention", WORKER)
na = importlib.util.module_from_spec(spec)
spec.loader.exec_module(na)


def brute_force(q, k, v, kernel, dilation, scale):
    """Per-query loops straight from the NATTEN definition."""
    batch, height, width, heads, _ = q.shape
    out = torch.zeros(*q.shape[:4], v.shape[-1], dtype=torch.float64)
    for i in range(height):
        for j in range(width):
            axes = []
            for p, length, kern, dil in ((i, height, kernel[0], dilation[0]), (j, width, kernel[1], dilation[1])):
                group = len(range(p % dil, length, dil))
                start = min(max(p // dil - kern // 2, 0), group - kern)
                axes.append([(start + t) * dil + p % dil for t in range(kern)])
            keys = torch.stack([k[:, r, c] for r in axes[0] for c in axes[1]], dim=2).double()    # [B, heads, N, D]
            values = torch.stack([v[:, r, c] for r in axes[0] for c in axes[1]], dim=2).double()
            scores = torch.einsum("bnd,bnkd->bnk", q[:, i, j].double(), keys) * scale
            out[:, i, j] = torch.einsum("bnk,bnkd->bnd", scores.softmax(-1), values)
    return out


@pytest.mark.parametrize("size,kernel,dilation", [
    ((11, 13), (3, 5), (1, 1)),     # edges shift the window
    ((20, 18), (3, 3), (2, 3)),     # dilation groups of unequal length
    ((32, 32), (9, 9), (2, 2)),     # NAF's kernel
])
def test_matches_the_natten_definition(size, kernel, dilation):
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(2, *size, 3, 4, generator=generator)
    k = torch.randn(2, *size, 3, 4, generator=generator)
    v = torch.randn(2, *size, 3, 6, generator=generator)
    got = na.na2d(q, k, v, kernel, dilation, budget=4096)  # small budget: several row passes
    want = brute_force(q, k, v, kernel, dilation, 4 ** -0.5)
    assert torch.allclose(got.double(), want, atol=1e-5)


def test_the_stub_serves_nafs_modern_call_and_rejects_what_it_cannot_do():
    stub = na.natten_stub()
    q = torch.randn(1, 18, 18, 2, 4)
    out = stub.na2d(q, q, q, kernel_size=(9, 9), dilation=(2, 2), stride=1, backend="cutlass-fna")
    assert out.shape == q.shape
    with pytest.raises(ValueError):
        stub.na2d(q, q, q, kernel_size=(9, 9), dilation=(2, 2), stride=2)
    with pytest.raises(ValueError):
        na.na2d(q, q, q, (9, 9), (3, 3))   # smaller than kernel * dilation
    assert not hasattr(stub, "functional")
    assert "natten" not in sys.modules or not getattr(sys.modules["natten"], "__local_assets_stub__", False)
