"""Texel stage of the creature kit: colour, gloss and normals worked out at every texel of the game mesh.

The old bake carried colours on the vertices of a clay mesh, so nothing finer than a few millimetres survived and every
coat looked like plastic. Here each texel finds its own point on the signed-distance surface and evaluates paint, coat
and seams there. Coats are combed: noise is smeared along a flow over the skin, in 3D, so strands run on across UV
seams. Plain numpy and scipy; ``creature_build`` supplies the mesh and keeps the ambient-occlusion bake.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterator

import numpy as np

from .creature_shapes import DETAIL_KINDS, Array, Noise, Spec, raycast_front, relief, sdf_normal, smoothstep, surface

CELL = 0.05            # edge of the cells that share one short list of primitives (m)
REACH = 0.02           # points further than this from the surface may get an approximate distance


# ---------------------------------------------------------------- local evaluation

def by_cells(spec: Spec, p: Array, reach: float = REACH) -> Iterator[tuple[Array, Spec]]:
    """(rows of p, the spec with only the primitives that matter to them). Points lie within ``reach`` of the surface."""
    cell = np.floor(p / CELL).astype(np.int64)
    key = (cell[:, 0] + 512) + 1024 * (cell[:, 1] + 512) + 1024 * 1024 * (cell[:, 2] + 512)
    order = np.argsort(key, kind="stable")
    cuts = np.flatnonzero(np.diff(key[order])) + 1
    groups = np.split(order, cuts)
    centers = np.array([(cell[g[0]] + 0.5) * CELL for g in groups])
    far = np.stack([prim.sdf(centers) for prim in spec.prims], axis=1)
    half = CELL * math.sqrt(3) / 2
    # Ellipsoid distances are estimates, hence the wide margin; a blend reaches k past the surface.
    blend = np.array([prim.k for prim in spec.prims])
    keep = far < 1.6 * half + blend + reach + 8 * spec.own_soft
    keep |= np.array([prim.op != "union" for prim in spec.prims])
    unions = np.array([prim.op == "union" for prim in spec.prims])
    for g, row, near in zip(groups, keep, far):
        if not (row & unions).any():
            row = row.copy()
            row[np.where(unions, near, np.inf).argmin()] = True
        yield g, replace(spec, prims=[prim for prim, use in zip(spec.prims, row) if use])


def sparse_grid(spec: Spec, voxel: float, block: int = 8) -> tuple[Array, Array, float]:
    """``creature_shapes.sample_grid`` that only samples finely next to the surface: (field[x, y, z], origin, voxel)."""
    lo, hi = spec.bounds()
    count = np.ceil((hi - lo) / voxel / block).astype(int)
    index = np.stack(np.meshgrid(*(np.arange(c) for c in count), indexing="ij"), axis=-1).reshape(-1, 3)
    middle = np.concatenate([spec.sdf(part) for part in np.array_split(lo + (index * block + (block - 1) / 2) * voxel, 40)])
    half = block * voxel * math.sqrt(3) / 2
    field = np.repeat(np.repeat(np.repeat(middle.reshape(count).astype(np.float32), block, 0), block, 1), block, 2)
    near = index[np.abs(middle) < 1.7 * half + 0.004]
    step = np.stack(np.meshgrid(*(np.arange(block),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    at = (near[:, None] * block + step).reshape(-1, 3)
    points = lo + at * voxel
    values = np.empty(len(points), dtype=np.float32)
    for rows, local in by_cells(spec, points, 2 * half):
        values[rows] = local.sdf(points[rows])
    field[tuple(at.T)] = values
    return field, lo, voxel


def near_sdf(spec: Spec, p: Array) -> Array:
    out = np.empty(len(p))
    for rows, local in by_cells(spec, p):
        out[rows] = local.sdf(p[rows])
    return out


def on_surface(spec: Spec, p: Array, limit: float) -> tuple[Array, Array]:
    """The surface point next to each p (moved ``limit`` at most) and the outward normal there."""
    points, normals = p.copy(), np.empty_like(p)
    for rows, local in by_cells(spec, p, max(REACH, limit)):
        q = p[rows]
        for _ in range(3):
            n = sdf_normal(local, q)
            q = q - n * np.clip(local.sdf(q), -limit, limit)[:, None]
        moved = q - p[rows]
        reach = np.linalg.norm(moved, axis=1, keepdims=True)
        points[rows] = p[rows] + moved * np.minimum(1, limit / np.maximum(reach, 1e-9))
        normals[rows] = sdf_normal(local, points[rows])
    return points, normals


def local_surface(spec: Spec, p: Array, n: Array, seed: int) -> dict[str, Array]:
    out: dict[str, Array] = {}
    for rows, local in by_cells(spec, p):
        part = surface(local, p[rows], n[rows], seed)
        for key, data in part.items():
            if key not in out:
                out[key] = np.zeros((len(p), *data.shape[1:]))
            out[key][rows] = data
    return out


# ---------------------------------------------------------------- texels of the game mesh

@dataclass
class Texels:
    size: int
    at: Array       # (m, 2) row, column; row 0 is the top of the map
    p: Array        # (m, 3) on the game mesh
    n: Array        # (m, 3) interpolated vertex normal, tangent and bitangent, as a shader sees them
    t: Array
    b: Array
    face: Array     # (m,) triangle
    metres: Array   # (m, 2) metres per texel along U and V


def texels(uv: Array, corners: dict[str, Array], size: int) -> Texels:
    """Rasterise the triangles' UVs (V up): every texel whose centre a triangle covers, first triangle wins."""
    owner = np.full((size, size), -1, dtype=np.int32)
    weight = np.zeros((size, size, 3), dtype=np.float32)
    px = np.stack([uv[..., 0] * size - 0.5, (1 - uv[..., 1]) * size - 0.5], axis=-1)
    lo = np.clip(np.ceil(px.min(axis=1) - 1e-6).astype(int), 0, size - 1)
    hi = np.clip(np.floor(px.max(axis=1) + 1e-6).astype(int), 0, size - 1)
    a, e1, e2 = px[:, 0], px[:, 1] - px[:, 0], px[:, 2] - px[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    for f in np.flatnonzero((np.abs(area) > 1e-9) & (hi >= lo).all(axis=1)):
        x, y = np.meshgrid(np.arange(lo[f, 0], hi[f, 0] + 1), np.arange(lo[f, 1], hi[f, 1] + 1))
        dx, dy = x - a[f, 0], y - a[f, 1]
        v = (dx * e2[f, 1] - dy * e2[f, 0]) / area[f]
        w = (dy * e1[f, 0] - dx * e1[f, 1]) / area[f]
        inside = (v >= -1e-5) & (w >= -1e-5) & (v + w <= 1 + 1e-5)
        yy, xx = y[inside], x[inside]
        free = owner[yy, xx] < 0
        yy, xx = yy[free], xx[free]
        owner[yy, xx] = f
        weight[yy, xx] = np.stack([1 - v - w, v, w], axis=-1)[inside][free]
    at = np.argwhere(owner >= 0)
    face = owner[at[:, 0], at[:, 1]]
    bary = weight[at[:, 0], at[:, 1]].astype(float)
    blend = lambda key: np.einsum("mk,mkd->md", bary, corners[key][face])
    p3 = corners["p"]
    d1, d2 = p3[:, 1] - p3[:, 0], p3[:, 2] - p3[:, 0]
    safe = np.where(np.abs(area) > 1e-9, area, 1.0)
    # dP per texel along +column and along -row (V up).
    along_u = (d1 * e2[:, 1:2] - d2 * e1[:, 1:2]) / safe[:, None]
    along_v = -(d2 * e1[:, 0:1] - d1 * e2[:, 0:1]) / safe[:, None]
    metres = np.stack([np.linalg.norm(along_u, axis=1), np.linalg.norm(along_v, axis=1)], axis=1)
    return Texels(size, at, blend("p"), blend("n"), blend("t"), blend("b"), face, np.maximum(metres[face], 1e-7))


def slopes(tx: Texels, height: Array) -> tuple[Array, Array]:
    """dH/dU and dH/dV in metres per metre; one-sided at island edges."""
    size = tx.size
    grid = np.full((size + 2, size + 2), np.nan)
    r, c = tx.at[:, 0] + 1, tx.at[:, 1] + 1
    grid[r, c] = height

    def along(dr, dc):
        ahead, behind = grid[r + dr, c + dc] - height, height - grid[r - dr, c - dc]
        steps = np.isfinite(ahead).astype(float) + np.isfinite(behind)
        return (np.nan_to_num(ahead) + np.nan_to_num(behind)) / np.maximum(steps, 1)
    # A step this steep is two islands that touch, not relief.
    limit = lambda s: np.clip(s, -1.6, 1.6)
    return limit(along(0, 1) / tx.metres[:, 0]), limit(along(-1, 0) / tx.metres[:, 1])


def tangent_normal(tx: Texels, n: Array, height: Array) -> Array:
    """World normal ``n`` tilted by the slopes of ``height``, encoded for the game's interpolated tangent frame."""
    du, dv = slopes(tx, height)
    u_dir = tx.t - n * np.einsum("ij,ij->i", tx.t, n)[:, None]
    v_dir = tx.b - n * np.einsum("ij,ij->i", tx.b, n)[:, None]
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    world = unit(n - unit(u_dir) * du[:, None] - unit(v_dir) * dv[:, None])
    # Inverse of the matrix a shader multiplies with (T, B, N as columns).
    cross_bn, cross_nt, cross_tb = np.cross(tx.b, tx.n), np.cross(tx.n, tx.t), np.cross(tx.t, tx.b)
    det = np.einsum("ij,ij->i", tx.t, cross_bn)
    det = np.where(np.abs(det) < 1e-6, 1e-6, det)[:, None]
    local = np.stack([np.einsum("ij,ij->i", world, c) for c in (cross_bn, cross_nt, cross_tb)], axis=1) / det
    return unit(local)


# ---------------------------------------------------------------- combed coats

class Volume:
    """Smooth tileable 3D noise with fast lookups; one unit is one feature."""

    def __init__(self, seed: int, cells: int = 48):
        from scipy.ndimage import gaussian_filter
        rng = np.random.default_rng(seed)
        data = gaussian_filter(rng.standard_normal((cells * 2,) * 3), 0.9, mode="wrap")
        self.data = np.pad((data / data.std()).astype(np.float32), ((0, 1),) * 3, mode="wrap")
        self.span = cells * 2

    def __call__(self, q: Array) -> Array:
        from scipy.ndimage import map_coordinates
        return map_coordinates(self.data, np.mod(q * 2, self.span).T, order=1, mode="nearest")


def tangent_flow(p: Array, n: Array, toward: Array, noise: Noise, sway: float) -> Array:
    """Comb direction: ``toward`` laid on the skin and turned to and fro by up to ``sway`` radians."""
    f = toward - n * np.einsum("ij,ij->i", toward, n)[:, None]
    length = np.linalg.norm(f, axis=1, keepdims=True)
    f = np.where(length > 1e-6, f / np.maximum(length, 1e-6), np.cross(n, [1.0, 0.0, 0.0]))
    turn = sway * noise(p * 7.0 + 31.0) + 0.5 * sway * noise(p * 19.0 + 5.0)
    return f * np.cos(turn)[:, None] + np.cross(n, f) * np.sin(turn)[:, None]


def combed(volume: Volume, p: Array, flow: Array, width: float, length: float, steps: int = 13, offset: float = 0.0) -> Array:
    """Noise smeared along the flow: strands ``width`` wide and about ``length`` long; mean 0, spread 1."""
    total = np.zeros(len(p), dtype=np.float32)
    s = np.linspace(-0.5, 0.5, steps)
    fade = np.cos(np.pi * s * 0.9)
    for step, w in zip(s, fade):
        total += w * volume((p + flow * (step * length)) / width + offset)
    return total / max(float(total.std()), 1e-6)


def _feathers(p: Array, axis: Array, center: Array, size: float) -> tuple[Array, Array, Array]:
    """Overlapping round-tipped feathers in rows round ``axis`` (it points where they grow from).

    Returns (tip: 0 at the root .. 1 at the tip of the visible feather, across: -1..1, one random value per feather).
    """
    d = p - center
    radius = np.linalg.norm(d, axis=1)
    side = np.cross(axis, [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    third = np.cross(axis, side)
    polar = np.arccos(np.clip(d @ axis / np.maximum(radius, 1e-9), -1, 1))
    around = np.arctan2(d @ third, d @ side)
    typical = float(np.median(radius))
    row_step = size * 0.62 / typical
    best = [np.full(len(p), -1.0), np.zeros(len(p)), np.zeros(len(p))]
    base = np.floor(polar / row_step)
    # Rows nearer the head lie on top: drawn last.
    for back in (0, 1, 2):
        row = base - back
        ring = np.maximum(np.round(2 * np.pi * np.sin(np.clip((row + 1) * row_step, 0.05, np.pi - 0.05)) * typical / size), 4)
        phase = around / (2 * np.pi) * ring + 0.5 * (row % 2)
        column = np.floor(phase)
        across = (phase - column - 0.5) * 2
        along = (polar - row * row_step) / (row_step * 2.1)
        tip = 1 - 0.42 * across ** 2  # rounded end
        covers = (row >= 0) & (along <= tip)
        value = np.clip(along / tip, 0, 1)
        shade = np.mod(np.sin(row * 127.1 + np.mod(column, ring) * 311.7) * 43758.5453, 1.0)
        for store, new in zip(best, (value, across, shade)):
            store[covers] = new[covers]
    return np.maximum(best[0], 0), best[1], best[2]


@dataclass
class Coat:
    """Height (m), a colour factor and a gloss change per texel."""
    height: Array
    tone: Array      # (m, 3)
    gloss: Array


def coat(spec: Spec, p: Array, n: Array, detail: Array, seed: int) -> Coat:
    """Everything finer than the clay: strands, feathers, moss, stone grain, smoke, cloth, leather and skin."""
    nose = muzzle(spec)
    noise, fine, coarse = Noise(seed + 211), Volume(seed + 1), Volume(seed + 2)
    kinds = {name: detail[:, i] for i, name in enumerate(DETAIL_KINDS)}
    height, gloss = np.zeros(len(p)), np.zeros(len(p))
    tone = np.ones((len(p), 3))

    def add(name, make):
        nonlocal tone
        rows = np.flatnonzero(kinds[name] > 0.02)
        if not len(rows):
            return
        w = kinds[name][rows]
        h, factor, shine = make(p[rows], n[rows])
        height[rows] += w * h
        gloss[rows] += w * shine
        factor = np.asarray(factor)
        factor = factor[:, None] if factor.ndim == 1 else factor
        tone[rows] *= 1 + w[:, None] * (factor - 1)

    def fur(q, m):
        flow = tangent_flow(q, m, spec.flow(q, m) if spec.flow else default_flow(nose, q), noise, 0.55)
        size = spec.coat
        strand = combed(fine, q, flow, 0.0042 * size, 0.034 * size)
        lock = combed(coarse, q, flow, 0.013 * size, 0.055 * size, offset=9.0)
        patch = noise.fbm(q * 5.0 + 2.0, 2)
        depth = 0.62 * strand + 0.78 * lock
        lit = np.clip(1 + 0.085 * strand + 0.10 * lock + 0.05 * patch, 0.6, 1.45)
        # Tips are bleached and a little warmer, roots deeper.
        warm = 1 + np.clip(depth, -1.5, 1.5)[:, None] * np.array([0.012, 0.0, -0.022])
        return (0.00045 * strand + 0.0011 * lock) * size, lit[:, None] * warm, 0.05 * np.clip(strand, -1, 1)

    def feather(q, m):
        axis = np.array([0.0, -0.55, 0.83])
        tip, across, shade = _feathers(q, axis, spec.center, 0.034 * spec.coat)
        shaft = np.exp(-(across / 0.09) ** 2)
        barbs = np.sin((tip * 9 + np.abs(across) * 5) * 2 * np.pi) * smoothstep(0.1, 0.4, tip)
        rim = smoothstep(0.78, 0.97, tip)
        lift = smoothstep(0.0, 0.9, tip)
        factor = 0.84 + 0.2 * lift + 0.13 * rim + 0.06 * (shade - 0.5) + 0.045 * barbs * (1 - rim) + 0.05 * shaft
        return 0.0016 * lift + 0.0003 * shaft + 0.00012 * barbs, factor, 0.06 * lift

    def moss(q, m):
        leaf = np.maximum(fine(q / 0.0065), -0.6) + 0.6 * np.maximum(fine(q / 0.0034 + 7.0), -0.8)
        clump = noise.fbm(q * 26.0 + 5.0, 2)
        k = np.clip(0.5 + 0.28 * leaf + 0.55 * clump, 0, 1.4)[:, None]
        green = (1 - k) * np.array([0.52, 0.60, 0.5]) + k * np.array([1.34, 1.24, 1.0])
        return 0.0013 * leaf + 0.0016 * clump, green, -0.02 * leaf

    def stone(q, m):
        cracks = 1 - smoothstep(0.0, 0.045, np.abs(noise.fbm(q * 13.0 + 3.0, 3)))
        grain = fine(q / 0.004)
        broad = noise.fbm(q * 22.0, 3)
        lichen = smoothstep(0.32, 0.45, noise.fbm(q * 30.0 + 40.0, 3)) * smoothstep(0.0, 0.5, m[:, 2] + 0.4)
        factor = (1 + 0.09 * grain + 0.28 * broad - 0.34 * cracks)[:, None] * (1 + lichen[:, None] * np.array([0.16, 0.2, -0.12]))
        return 0.0003 * grain + 0.0022 * broad - 0.0022 * cracks, factor, -0.05 * grain

    def smoke(q, m):
        # Rising and curling, brighter along the crests of the wisps.
        up = np.stack([0.55 * noise(q * 2.3 + 1.0), 0.55 * noise(q * 2.3 + 17.0), np.ones(len(q))], axis=1)
        flow = tangent_flow(q, m, up, noise, 0.9)
        wisp = combed(coarse, q, flow, 0.034 * spec.coat, 0.26 * spec.coat, 15)
        thread = combed(fine, q, flow, 0.010 * spec.coat, 0.14 * spec.coat, 15, 4.0)
        crest = smoothstep(0.75, 2.1, wisp + 0.35 * thread)
        rim = smoothstep(-0.2, 1.0, -wisp)
        factor = (1 + 0.14 * thread - 0.45 * rim)[:, None] + crest[:, None] * np.array([1.7, 1.35, 2.9])
        return 0.004 * wisp + 0.0009 * thread, factor, 0.08 * crest

    def cloth(q, m):
        # Twill: threads run at a slant round the limb or trunk the point lies on.
        across, along = limb_coordinates(q)
        twill = np.sin((along + 0.55 * across) * 2 * np.pi / 0.0036)
        slub = combed(fine, q, np.tile([0.0, 0.0, 1.0], (len(q), 1)) - m * m[:, 2:3], 0.0026, 0.02, 9)
        worn = noise.fbm(q * 14.0 + 8.0, 3)
        factor = 1 + 0.045 * twill + 0.035 * slub + 0.10 * worn
        return 0.00013 * twill + 0.0001 * slub, factor, 0.02 * worn

    def leather(q, m):
        pores = np.minimum(fine(q / 0.0032), 0.3)
        crease = 1 - smoothstep(0.0, 0.06, np.abs(noise.fbm(q * 26.0 + 11.0, 3)))
        scuff = smoothstep(0.1, 0.5, noise.fbm(q * 18.0 + 60.0, 3))
        factor = (1 + 0.05 * pores - 0.16 * crease + 0.18 * scuff)
        return 0.00025 * pores - 0.0005 * crease, factor, 0.07 * pores - 0.12 * scuff

    def skin(q, m):
        pores = fine(q / 0.0028)
        red = noise.fbm(q * 16.0 + 21.0, 3)
        factor = (1 + 0.012 * pores)[:, None] * (1 + red[:, None] * np.array([0.03, -0.03, -0.035]))
        return 0.00005 * pores, factor, -0.03 * pores

    def vine(q, m):
        ridge = combed(fine, q, tangent_flow(q, m, np.tile([0.2, 1.0, 0.3], (len(q), 1)), noise, 0.8), 0.004, 0.04)
        return 0.0005 * ridge, 1 + 0.09 * ridge, 0.03 * ridge

    def smooth(q, m):
        grain = fine(q / 0.005)
        return 0.00006 * grain, 1 + 0.03 * grain + 0.05 * noise.fbm(q * 20.0, 2), 0.02 * grain

    for name, make in (("fur", fur), ("feather", feather), ("moss", moss), ("stone", stone), ("smoke", smoke), ("cloth", cloth),
                       ("leather", leather), ("skin", skin), ("vine", vine), ("smooth", smooth)):
        add(name, make)
    return Coat(height, tone, gloss)


def muzzle(spec: Spec) -> Array:
    """The point between and just under the eyes, on the skin."""
    if not spec.eyes:
        return np.array([0.0, spec.bounds()[0][1], spec.height * 0.6])
    return raycast_front(spec, 0.0, float(np.mean([eye.z for eye in spec.eyes])) - 0.05 * spec.height)[0]


def default_flow(nose: Array, p: Array) -> Array:
    """Hair grows away from the nose, back over the body and down."""
    d = p - nose
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    return d + np.array([0.0, 0.35, -0.55])


def limb_coordinates(p: Array) -> tuple[Array, Array]:
    """(round, along) in metres for the T-posed player: arms run along X, legs and trunk along Z."""
    x, y, z = p.T
    arm = np.abs(x) > 0.2 + 0.4 * np.clip(1.3 - z, 0, 1)
    leg = ~arm & (z < 0.9)
    round_arm = np.arctan2(y, z - 1.4) * 0.058
    round_leg = np.arctan2(x - np.sign(x) * 0.098, -y) * 0.085
    round_trunk = np.arctan2(x, -y) * 0.17
    return np.where(arm, round_arm, np.where(leg, round_leg, round_trunk)), np.where(arm, x, z)


# ---------------------------------------------------------------- the maps

def paint_maps(spec: Spec, tx: Texels, seed: int, fixed: Array, ao: Array) -> dict[str, Array]:
    """Maps of the body (top row first): ``color`` sRGB-ready linear, ``gloss``, ``metal``, ``normal`` 0..1, ``outfit``.

    ``fixed``: texels of parts that are not on the surface (catchlights): plain white and glossy.
    ``ao``: baked occlusion per texel, 0..1.
    """
    body = ~fixed
    color, gloss, metal = np.ones((len(tx.p), 3)), np.full(len(tx.p), 0.85), np.zeros(len(tx.p))
    normal, outfit = np.tile([0.0, 0.0, 1.0], (len(tx.p), 1)), np.zeros(len(tx.p))
    p, n = on_surface(spec, tx.p[body], 0.03 * spec.height)
    part = local_surface(spec, p, n, seed)
    fur = coat(spec, p, n, part["detail"], seed)
    height = np.zeros(len(tx.p))
    height[body] = relief(spec, p, part["detail"], seed, n) + fur.height
    marks = spec.marks(p, n, part) if spec.marks else None
    if marks:
        height[body] += marks["height"]
    sub = replace_texels(tx, body)
    normal[body] = tangent_normal(sub, n, height[body])
    tone = mingled(spec, p, n, part, seed) * fur.tone
    # Lit from above and paler underneath, the way animals and faded clothes are.
    tone *= (1 + 0.05 * n[:, 2])[:, None]
    shine = part["gloss"] + fur.gloss
    if marks:
        k = marks["weight"][:, None]
        tone = tone * marks["shade"][:, None] * (1 - k) + marks["color"] * k
        shine = shine + marks["gloss"]
        part["outfit"] = part["outfit"] * (1 - marks["weight"])
    color[body] = np.clip(tone, 0, 1)
    gloss[body], metal[body] = np.clip(shine, 0.02, 0.95), part["metal"]
    outfit[body] = part["outfit"]
    maps = {"color": color, "gloss": gloss[:, None], "metal": metal[:, None], "normal": normal * 0.5 + 0.5, "outfit": outfit[:, None], "ao": ao[:, None]}
    return {key: spread(tx, data) for key, data in maps.items()}


def mingled(spec: Spec, p: Array, n: Array, part: dict[str, Array], seed: int) -> Array:
    """Colour of the skin; where two coats meet, strands of one lie over the other instead of fading into it."""
    kinds = [DETAIL_KINDS.index("fur"), DETAIL_KINDS.index("moss")]
    own = part["detail"][:, kinds].sum(axis=1)
    rows = np.flatnonzero(own > 0.98)
    if not len(rows):
        return part["color"]
    noise, nose = Noise(seed + 211), muzzle(spec)
    q, m = p[rows], n[rows]
    flow = tangent_flow(q, m, spec.flow(q, m) if spec.flow else default_flow(nose, q), noise, 0.55)
    strand = combed(Volume(seed + 1), q, flow, 0.0042 * spec.coat, 0.034 * spec.coat)
    there = local_surface(spec, q + flow * (0.011 * spec.coat * np.clip(strand, -2, 2))[:, None], m, seed)
    k = np.clip((there["detail"][:, kinds].sum(axis=1) - 0.9) * 10, 0, 1)[:, None]
    color = part["color"].copy()
    color[rows] = color[rows] * (1 - k) + there["color"] * k
    return color


def replace_texels(tx: Texels, rows: Array) -> Texels:
    return Texels(tx.size, tx.at[rows], tx.p[rows], tx.n[rows], tx.t[rows], tx.b[rows], tx.face[rows], tx.metres[rows])


def spread(tx: Texels, data: Array) -> Array:
    """The whole map; texels outside the islands repeat the nearest one."""
    from scipy.ndimage import distance_transform_edt
    if not hasattr(tx, "near"):
        used = np.zeros((tx.size, tx.size), dtype=bool)
        used[tx.at[:, 0], tx.at[:, 1]] = True
        index = np.zeros((tx.size, tx.size), dtype=np.int64)
        index[tx.at[:, 0], tx.at[:, 1]] = np.arange(len(tx.at))
        r, c = distance_transform_edt(~used, return_distances=False, return_indices=True)
        tx.near = index[r, c]
    return data[tx.near]
