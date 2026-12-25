"""The camp kit's dry-stone wall: a height field of fitted stones becomes both the texture and the mesh.

The front, the end and the top are each one flat field of stones. The normal map holds the whole relief measured from
the flat face, and the mesh keeps the flat face's normals, so a few hundred triangles of real relief and the map never
shade the same slope twice. Plain numpy; ``camp_build`` thins the grids.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camp_maps import Maps, rgb
from .kit_atlas import load_material, rotate_normals

LENGTH, HEIGHT, THICK = 4.25, 3.0, 0.45
DEEP = 0.085          # how far the joints sit behind the stones' faces
ROUND = DEEP * 1.12   # reach of the rounded corners; the core of the wall lies this far inside its box
EDGE = 0.075          # height of the surface along a corner, where two faces have to meet
OVER = 0.13
SIZE = 2048           # atlas pixels; LENGTH metres across
PAD = 24              # pixels between the fields
# Walls stand 4 m apart, so the last 0.25 m of one lie in the first 0.25 m of the next. In whole pixels, and in metres.
REPEAT = round(4.0 / LENGTH * SIZE)
CELL = REPEAT * LENGTH / SIZE


@dataclass
class Field:
    """One face: ``height`` (m above the joints, top row first) and where it lies in the atlas (row, column of its top left)."""
    height: np.ndarray
    maps: Maps
    occlusion: np.ndarray
    at: tuple[int, int]
    size: tuple[float, float]  # metres across, metres tall
    turned: bool = False       # lies in the atlas a quarter turn counter-clockwise
    looks: list | None = None  # (tone, warmth) of the first and last stone of every row


def _smooth_noise(rng, shape, cells, period=None):
    """Gaussian noise about ``cells`` features across the longer side; ``period``: repeats after that many columns."""
    from scipy.ndimage import gaussian_filter
    sigma = max(shape) / cells / 2.5
    field = gaussian_filter(rng.standard_normal((shape[0], period or shape[1])), sigma, mode=("reflect", "wrap" if period else "reflect"))
    return (field / field.std())[:, np.arange(shape[1]) % field.shape[1]]


def _courses(rng, height, low, high):
    """Rows of stones: (bottom, top, joints along x) from the ground up; big stones below, small ones above.

    Stones at the foot run on into the ground. The stone at either end is one and the same, a ``CELL`` apart: neighbours in
    a row of walls show it whole, and at a free end it goes round the corner.
    """
    rows, z = [], 0.0
    while z < height - 0.05:
        share = z / height
        step = rng.uniform(low, high) * (1.25 - 0.45 * share)
        left = height - z
        if left - step < low * 0.8:
            step = left if left < high * 0.95 else left / 2
        widths = step * rng.uniform(0.9, 2.1, round(CELL / step / 1.5))
        rows.append((z if rows else -OVER, z + step, _joints(rng, widths)))
        z += step
    return rows


def _joints(rng, widths):
    """Joints along one repeat of ``CELL`` metres. The widest stone lies over the lap of two walls and comes back at the far end."""
    lap = LENGTH - CELL
    widths = np.roll(widths, -int(np.argmax(widths))) * CELL / np.sum(widths)
    start = (lap - widths[0]) / 2 + rng.uniform(-0.5, 0.5) * max(widths[0] - lap - 0.2, 0)
    return start + np.array([0, *np.cumsum(widths), CELL + widths[0]])


def field(rng, width: float, height: float, scan: Maps, scan_height: np.ndarray, at, plan, looks=None, damp=0.0,
          repeats=False) -> Field:
    """Lay the stones of ``plan`` into ``width`` x ``height`` metres and colour them from the rock scan.

    ``looks`` fixes (tone, warmth) of the first and last stone of a row, for stones that show on two faces.
    ``repeats``: the field goes on after ``CELL`` metres as it began, and its first and last stones are the same one.
    """
    from scipy.ndimage import gaussian_filter
    px = LENGTH / SIZE
    rows_px, cols_px = round(height / px), round(width / px)
    z, x = np.meshgrid((np.arange(rows_px)[::-1] + 0.5) * px, (np.arange(cols_px) + 0.5) * px, indexing="ij")
    across, period = max(width, height), REPEAT if repeats else None
    noise = lambda cells: _smooth_noise(rng, z.shape, cells * across, period)
    warp = lambda cells, reach: reach * noise(cells)
    wx, wz = x + warp(3.2, 0.017) + warp(11, 0.0045), z + warp(3.2, 0.014) + warp(11, 0.004)
    depth, tone, warmth = (np.zeros_like(z) for _ in range(3))
    shift_u, shift_v = np.zeros_like(z), np.zeros(z.shape, dtype=np.int64)
    side = scan.base.shape[0]  # the scan covers 1.5 m
    shown = []
    for k, (z0, z1, cuts) in enumerate(plan):
        band = (wz >= z0 if k else np.ones_like(wz, dtype=bool)) & (wz < z1 if k < len(plan) - 1 else True)
        seeds = rng.integers(2 ** 32, size=len(cuts) - 1)
        if repeats:
            seeds[-1] = seeds[0]
        for j, (x0, x1) in enumerate(zip(cuts, cuts[1:])):
            dice = np.random.default_rng(seeds[j])
            inside = band & ((wx >= x0) if j else True) & ((wx < x1) if j < len(cuts) - 2 else True)
            half = np.array([x1 - x0, z1 - z0]) / 2
            q = np.stack([wx[inside] - (x0 + x1) / 2, wz[inside] - (z0 + z1) / 2], axis=1)
            corner = min(half) * dice.uniform(0.35, 0.75)
            # Skewed ends, so joints are never plumb.
            q[:, 0] += q[:, 1] * dice.normal(0, 0.12)
            d = np.abs(q) - (half - corner)
            edge = corner - np.linalg.norm(np.maximum(d, 0), axis=1) - np.minimum(d.max(axis=1), 0)
            reach = dice.uniform(0.045, 0.085)
            rise = np.clip((edge - 0.006) / reach, 0, 1)
            face = dice.uniform(0.72, 1.0) + (q / half) @ dice.normal(0, 0.09, 2)
            depth[inside] = np.sqrt(1 - (1 - rise) ** 2) * np.clip(face, 0.5, 1.08)
            look = dice.uniform(0.78, 1.16), float(np.clip(dice.normal(0, 1), -1.4, 1.6))
            if looks and j in (0, len(cuts) - 2):
                look = looks[k][0 if j == 0 else 1]
            if j == 0:
                shown.append([look, look])
            shown[k][1] = look
            tone[inside], warmth[inside] = look
            shift_u[inside], shift_v[inside] = dice.integers(0, side), dice.integers(0, side)
            if repeats and j == len(cuts) - 2:
                shift_u[inside] -= CELL / 1.5 * side
    # Stone surface from the scan, one offset per stone.
    u = np.round(x / 1.5 * side + shift_u).astype(np.int64) % side
    v = (np.round(z / 1.5 * side).astype(np.int64) + shift_v) % side
    stone = np.clip(depth * 3, 0, 1)
    rough_relief = scan_height[v, u] - 0.5
    h = DEEP * depth * 0.93 + stone * (0.03 * rough_relief + 0.0035 * noise(30))
    h = np.clip(h, 0, DEEP * 1.12)
    # Joints: packed earth and moss that creeps over the sills of the stones.
    sill = np.roll(h, 2, axis=0) - np.roll(h, -2, axis=0)  # positive where the surface looks up
    sill = np.clip(gaussian_filter(sill, 3) / (4 * px) * -1, 0, 1.5)
    patches = noise(3.0) + 0.45 * noise(16)
    damp = damp + 0.55 - 0.35 * z / height
    moss = np.clip((patches + 1.5 * sill + (1 - stone) * 0.9 - 2.35 + damp) / 0.55, 0, 1)
    tuft = noise(85)
    h = h + moss * (0.006 + 0.0025 * tuft)
    cavity = sum(np.clip((gaussian_filter(h, s, mode="nearest") - h) / (s * px), 0, 1) * w for s, w in ((6, 0.7), (18, 1.1), (44, 1.2)))
    occlusion = np.clip(1 - cavity, 0.12, 1)
    base = scan.base[v, u] * tone[..., None] * (1 + warmth[..., None] * np.array([0.022, 0.0, -0.028]))
    earth = rgb("453a2d") * (1 + 0.16 * noise(70))[..., None]
    base = earth * (1 - stone[..., None]) + base * stone[..., None]
    green = rgb("59682f") * (1 + 0.2 * tuft + 0.12 * patches)[..., None]
    base = (base * (1 - moss[..., None]) + green * moss[..., None]) * (0.45 + 0.55 * occlusion[..., None])
    du = np.gradient(h, px, axis=1)
    dv = -np.gradient(h, px, axis=0)
    normal = np.stack([-du, -dv, np.ones_like(h)], axis=-1)
    normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True) * 0.5 + 0.5
    rough = scan.rough[v, u] * stone + 0.95 * (1 - stone)
    rough = rough * (1 - moss) + 0.94 * moss
    return Field(h, Maps(np.clip(base, 0, 1), normal, rough, 0 * rough), occlusion, at, (width, height), looks=shown)


def fields(scan: Maps, scan_height: np.ndarray, seed: int) -> dict[str, Field]:
    rng = np.random.default_rng(seed)
    plan = _courses(rng, HEIGHT, 0.22, 0.4)
    front = field(rng, LENGTH, HEIGHT, scan, scan_height, (0, 0), plan, repeats=True)
    row = front.height.shape[0] + PAD
    # Coping: one row of flat stones as deep as the wall.
    joints = _joints(rng, rng.uniform(0.34, 0.72, 8))
    top = field(rng, LENGTH, THICK, scan, scan_height, (row, 0), [(-OVER, THICK + OVER, joints)], damp=0.45, repeats=True)
    # The ends show the same corner stones as the long sides: their first stone is the front's last and the other way round.
    quoins = [(z0, z1, np.array([-OVER, THICK * rng.uniform(0.36, 0.64), THICK + OVER])) for z0, z1, _ in plan]
    end = field(rng, THICK, HEIGHT, scan, scan_height, (row + top.height.shape[0] + PAD, 0), quoins, [(b, a) for a, b in front.looks])
    end.turned = True
    return {"front": front, "top": top, "end": end}


def atlas(parts: dict[str, Field]) -> dict[str, np.ndarray]:
    """basecolor, normal and metallicsmoothness (G occlusion, A smoothness); gaps repeat the nearest edge."""
    from scipy.ndimage import distance_transform_edt
    base, normal = np.zeros((SIZE, SIZE, 3)), np.zeros((SIZE, SIZE, 3))
    rough, ao, used = np.ones((SIZE, SIZE)), np.ones((SIZE, SIZE)), np.zeros((SIZE, SIZE), dtype=bool)
    for f in parts.values():
        layers = [f.maps.base, f.maps.normal, f.maps.rough, f.occlusion]
        if f.turned:
            layers = [rotate_normals(m) if k == 1 else np.rot90(m) for k, m in enumerate(layers)]
        rows, columns = layers[2].shape
        at = (slice(f.at[0], min(f.at[0] + rows, SIZE)), slice(f.at[1], min(f.at[1] + columns, SIZE)))
        cut = (slice(0, at[0].stop - at[0].start), slice(0, at[1].stop - at[1].start))
        base[at], normal[at], rough[at], ao[at], used[at] = (*(m[cut] for m in layers), True)
    nearest = tuple(distance_transform_edt(~used, return_distances=False, return_indices=True))
    pack = np.dstack([0 * ao, ao[nearest], 0 * ao, 1 - rough[nearest]])
    return {"basecolor": base[nearest], "normal": normal[nearest], "metallicsmoothness": pack}


def _ticks(length: float, step: float, start: bool, stop: bool) -> np.ndarray:
    """Even samples of 0..length, with a line where each rounded edge begins and one half way round it."""
    low, high = ROUND if start else 0.0, length - (ROUND if stop else 0.0)
    middle = np.linspace(low, high, round((high - low) / step) + 1)
    return np.concatenate([[0, ROUND / 2] if start else [], middle, [length - ROUND / 2, length] if stop else []])


def grid(f: Field, step: float, foot: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(across, up), height and atlas UVs on a grid; ``foot``: the lower edge stands on the ground instead of rounding off."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    width, height = f.size
    px = LENGTH / SIZE
    ss, tt = np.meshgrid(_ticks(width, step, True, True), _ticks(height, step, not foot, True), indexing="ij")
    rows, columns = f.height.shape
    soft = gaussian_filter(f.height, step / px / 4)
    row, column = np.clip(rows - tt / px - 0.5, 0, rows - 1), np.clip(ss / px - 0.5, 0, columns - 1)
    h = map_coordinates(soft, [row, column], order=1)
    c, r = np.clip(ss / px, 1, columns - 1), np.clip(rows - tt / px, 1, rows - 1)
    if f.turned:
        c, r = r, columns - c
    uv = np.stack([(f.at[1] + c) / SIZE, 1 - (f.at[0] + r) / SIZE], axis=-1)
    return np.stack([ss, tt], axis=-1), h, uv


def scan_relief(folder, size: int) -> np.ndarray:
    """The rock scan's displacement with the broad swell removed, 0..1."""
    from scipy.ndimage import gaussian_filter
    disp = load_material(folder, size)["disp"]
    fine = disp - gaussian_filter(disp, size / 14, mode="wrap")
    return np.clip(0.5 + fine / (6 * fine.std()), 0, 1)


CORE = np.array([LENGTH / 2 - ROUND, THICK / 2 - ROUND, HEIGHT - ROUND])


def _to_core(points: np.ndarray) -> np.ndarray:
    """Offset of every point from the nearest point of the wall's core box; the box has no floor."""
    low = np.array([-CORE[0], -CORE[1], -np.inf])
    return points - np.clip(points, low, CORE)


def sheets(parts: dict[str, Field], step: float = 0.042) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Dense faces of the wall in piece space (+Y front): (grid of points, UVs, facing) for front, back, both ends and the top.

    Near an edge a face bends round it by 45 degrees and settles at ``EDGE``, where the next face arrives the same way.
    """
    out = []
    for key, turns in (("front", (1, -1)), ("end", (1, -1)), ("top", (1,))):
        st, h, uv = grid(parts[key], step, key != "top")
        for turn in turns:
            if key == "front":
                facing = np.array([0.0, turn, 0.0])
                box = np.stack([turn * (LENGTH / 2 - st[..., 0]), np.full_like(h, turn * THICK / 2), st[..., 1]], axis=-1)
            elif key == "end":
                facing = np.array([turn, 0.0, 0.0])
                box = np.stack([np.full_like(h, turn * LENGTH / 2), turn * (st[..., 0] - THICK / 2), st[..., 1]], axis=-1)
            else:
                facing = np.array([0.0, 0.0, 1.0])
                box = np.stack([st[..., 0] - LENGTH / 2, st[..., 1] - THICK / 2, np.full_like(h, HEIGHT)], axis=-1)
            away = _to_core(box) / ROUND  # 1 along the facing; 0..1 along the others inside the rounding
            bend = np.abs(away * (1 - np.abs(facing))).max(axis=-1)
            settle = np.clip((bend - 0.2) / 0.8, 0, 1)
            settle = settle * settle * (3 - 2 * settle)
            rise = np.maximum(h, 0.004) * (1 - settle) + EDGE * settle
            way = away / np.linalg.norm(away, axis=-1, keepdims=True)
            out.append((box - away * ROUND + way * rise[..., None], uv, facing))
    return out


def smooth_normals(points: np.ndarray, facing: np.ndarray) -> np.ndarray:
    """Normals of the smooth box under the stones: flat on the faces, turning round the edges."""
    offset = _to_core(points)
    along = np.maximum(offset @ facing, 1e-3)
    normal = offset - np.outer(offset @ facing, facing) + np.outer(along, facing)
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)
