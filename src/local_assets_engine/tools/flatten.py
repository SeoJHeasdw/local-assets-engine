"""Iron out the dents an image-to-3D model leaves in faces that should be flat.

A plank comes out like a low-poly mesh: a few large facets that lean 5 to 15 mm in and out per metre of object, in another
pattern with every seed. The steps between planks, bolts and rounded parts are right and must stay. So the surface is
read as a height field over every large plane, cut into boards where it steps, and each board loses only what its height
drifts from its own best plane. Everything in between follows its neighbours. Curved surfaces are left alone.

``flatten`` needs numpy and scipy; ``main`` loads the mesh the way ``game_bake`` does and writes the moved vertices.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

Array = np.ndarray
REACH = 0.02        # how far from a plane its dents may lie, share of the longest side
LEAN = 0.92         # cosine of the angle a dented spot may lean from the plane (23 degrees)
CELLS = 280         # height field cells along the longest side
STEP = 0.35         # height change per cell width that ends a board
SMALLEST = 0.004    # boards under this share of the whole surface stay as they are
PLANES = 40
NARROW = 5          # half width in cells a board needs
ROUND = 0.55        # share of the drift a plain arch may explain before the board counts as curved


def _areas(verts: Array, faces: Array) -> tuple[Array, Array]:
    a, b, c = (verts[faces[:, k]] for k in range(3))
    cross = np.cross(b - a, c - a)
    size = np.linalg.norm(cross, axis=1)
    return cross / np.maximum(size, 1e-20)[:, None], size / 2


def vertex_normals(verts: Array, faces: Array) -> Array:
    normal, area = _areas(verts, faces)
    out = np.zeros_like(verts)
    for k in range(3):
        for axis in range(3):
            out[:, axis] += np.bincount(faces[:, k], normal[:, axis] * area, len(verts))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)


def _best_plane(p: Array, n: Array, reach: float, rng) -> tuple[Array, float, Array] | None:
    """(unit normal, offset, inliers) of the plane most sample points lie on."""
    tries = rng.choice(len(p), min(160, len(p)), replace=False)
    near = np.abs(p @ n[tries].T - np.einsum("ij,ij->i", p[tries], n[tries])) < reach
    count = (near & (n @ n[tries].T > LEAN)).sum(axis=0)
    normal = n[tries[count.argmax()]]
    offset = float(p[tries[count.argmax()]] @ normal)
    inside = None
    for _ in range(6):
        inside = (np.abs(p @ normal - offset) < reach) & (n @ normal > LEAN)
        if inside.sum() < 12:
            return None
        q = p[inside]
        middle = q.mean(axis=0)
        axis = np.linalg.svd(q - middle, full_matrices=False)[2][2]
        normal = axis if axis @ normal > 0 else -axis
        offset = float(np.median(q @ normal))
    return normal, offset, inside


def _fit(columns: Array, height: Array) -> Array:
    """Least squares that lets go of outliers (scratches, bolts)."""
    trust = np.ones(len(height))
    for _ in range(6):
        w = np.sqrt(trust)[:, None]
        solved = np.linalg.lstsq(columns * w, height * w[:, 0], rcond=None)[0]
        miss = np.abs(height - columns @ solved)
        trust = 1 / (1 + (miss / max(np.median(miss) * 2, 1e-9)) ** 2)
    return solved


def _drift(x: Array, y: Array, z: Array, labels_from, cell: float, enough: int):
    """Per vertex the height to take away, NaN where it is no part of a flat board, and how many boards there were."""
    from scipy import ndimage

    col, row = ((x - x.min()) / cell).astype(int) + 1, ((y - y.min()) / cell).astype(int) + 1
    shape = (row.max() + 2, col.max() + 2)
    index = row * shape[1] + col
    total = np.bincount(index, minlength=shape[0] * shape[1]).reshape(shape)
    height = (np.bincount(index, z, shape[0] * shape[1]).reshape(shape) / np.maximum(total, 1))
    seen = total > 0
    # Cells a sparse mesh skipped take their neighbours' height so they do not cut a board in two.
    holes = ndimage.binary_closing(seen, iterations=2) & ~seen
    if holes.any():
        r, c = ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True)
        height = np.where(holes, height[r, c], height)
        seen = seen | holes
    edge = np.zeros(shape, dtype=bool)
    for axis in (0, 1):
        jump = np.abs(np.diff(height, axis=axis)) > STEP * cell
        jump &= seen.take(range(shape[axis] - 1), axis) & seen.take(range(1, shape[axis]), axis)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (0, 1)
        edge |= np.pad(jump, pad)
        pad[axis] = (1, 0)
        edge |= np.pad(jump, pad)
    boards, count = ndimage.label(seen & ~edge)
    out, flat = np.full(shape, np.nan), 0
    yy, xx = np.mgrid[:shape[0], :shape[1]] * 1.0
    for k, where in enumerate(ndimage.find_objects(boards), start=1):
        mask = boards[where] == k
        # A strip only a few cells wide shows no dents; round surfaces leave such strips between two planes.
        if labels_from * mask.sum() < enough or ndimage.distance_transform_edt(np.pad(mask, 1)).max() < NARROW:
            continue
        u, v, h = xx[where][mask], yy[where][mask], height[where][mask]
        u, v = (u - u.mean()) / max(np.ptp(u), 1), (v - v.mean()) / max(np.ptp(v), 1)
        plane = np.column_stack([u, v, np.ones(len(u))])
        rest = h - plane @ _fit(plane, h)
        arch = np.column_stack([plane, u * u, u * v, v * v])
        bend = rest - arch @ _fit(arch, rest)
        limit = 3 * np.median(np.abs(rest)) + 1e-9
        kept = np.abs(rest) < limit
        if np.ptp(rest[kept]) > 0.02 * cell and (bend[kept] ** 2).sum() < (1 - ROUND) * (rest[kept] ** 2).sum():
            continue
        # Only the slow part is a dent; grain and scratches stay.
        field, weight = np.zeros(mask.shape), mask.astype(float)
        spread = np.median(np.abs(rest)) * 1.5
        field[mask] = np.clip(rest, -9 * spread, 9 * spread)
        field = np.pad(field, 6)
        weight = np.pad(weight, 6)
        smooth = ndimage.gaussian_filter(field, 2.0) / np.maximum(ndimage.gaussian_filter(weight, 2.0), 1e-3)
        smooth = smooth[6:-6, 6:-6]
        out[where] = np.where(mask, smooth, out[where])
        flat += 1
    # Bilinear between the cells of one board.
    fx, fy = (x - x.min()) / cell + 0.5, (y - y.min()) / cell + 0.5
    known = np.isfinite(out)
    filled = np.where(known, out, 0.0)
    share = ndimage.map_coordinates(known.astype(float), [fy, fx], order=1)
    moved = ndimage.map_coordinates(filled, [fy, fx], order=1) / np.maximum(share, 1e-6)
    return np.where(known[row, col] & (share > 0.2), moved, np.nan), flat


def flatten(verts: Array, faces: Array, seed: int = 0) -> tuple[Array, dict]:
    from scipy.spatial import cKDTree

    # Vertices a UV seam split in two must move as one.
    scale = 1e6 / float(np.ptp(verts, axis=0).max())
    _, first, same = np.unique(np.round(verts * scale).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    same = same.reshape(-1)
    if len(first) < len(verts):
        welded, report = flatten(verts[first], same[faces], seed)
        return verts + (welded - verts[first])[same], report

    rng = np.random.default_rng(seed)
    span = float(np.ptp(verts, axis=0).max())
    normal, area = _areas(verts, faces)
    # No finer than the vertices lie apart.
    reach, cell = REACH * span, max(span / CELLS, 1.4 * float(np.sqrt(area.sum() / len(verts))))
    around = vertex_normals(verts, faces)
    pick = rng.choice(len(faces), 9000, p=area / area.sum())
    points, facing = verts[faces[pick]].mean(axis=1), normal[pick]
    free = np.ones(len(verts), dtype=bool)
    shift, held = np.zeros_like(verts), np.zeros(len(verts), dtype=bool)
    boards = planes = 0
    for _ in range(PLANES):
        found = _best_plane(points, facing, reach, rng) if len(points) >= 60 else None
        if found is None or found[2].sum() < SMALLEST * 9000:
            break
        n, offset, inside = found
        points, facing = points[~inside], facing[~inside]
        planes += 1
        rows = np.flatnonzero(free & (np.abs(verts @ n - offset) < reach) & (around @ n > LEAN))
        if len(rows) < 50:
            continue
        free[rows] = False
        u = np.cross(n, np.eye(3)[np.abs(n).argmin()])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        p = verts[rows]
        drift, flat = _drift(p @ u, p @ v, p @ n - offset, cell * cell, cell, SMALLEST * area.sum())
        good = np.isfinite(drift)
        shift[rows[good]] = -drift[good, None] * n
        held[rows[good]] = True
        boards += flat
    if held.any() and not held.all():
        # Bolts, edges and the gaps between boards go along with the boards beside them, less the farther they are.
        distance, near = cKDTree(verts[held]).query(verts[~held], k=min(12, int(held.sum())))
        distance, near = distance.reshape(len(near), -1), near.reshape(len(near), -1)
        weight = 1 / (distance + 0.2 * cell) ** 2
        follow = (shift[held][near] * weight[..., None]).sum(axis=1) / weight.sum(axis=1, keepdims=True)
        shift[~held] = follow * np.clip(1.5 - distance[:, :1] / (0.03 * span), 0, 1)
    length = np.linalg.norm(shift, axis=1)
    return verts + shift, {"planes": planes, "boards": boards, "flatShare": round(float(held.mean()), 4),
                           "movedP95Meters": round(float(np.percentile(length, 95)), 5), "movedMaxMeters": round(float(length.max()), 5)}


def main(argv: list[str] | None = None) -> int:
    from . import progress_line
    from .game_bake import _load_joined, mesh_arrays

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", required=True, type=Path)
    parser.add_argument("--vertices", required=True, type=Path, help="moved vertices, in the order game_bake loads the master")
    parser.add_argument("--stats", required=True, type=Path)
    args = parser.parse_args(argv)
    print(progress_line(0, 2, "품질본 불러오는 중"), flush=True)
    coords, triangles = mesh_arrays(_load_joined(args.master, "high"))
    print(progress_line(1, 2, "평평해야 할 면 찾아 펴는 중"), flush=True)
    moved, report = flatten(np.asarray(coords, dtype=float), np.asarray(triangles))
    np.save(args.vertices, moved.astype(np.float32))
    args.stats.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    print(progress_line(2, 2, f"판 {report['boards']}개 · 95% {report['movedP95Meters'] * 1000:.1f}mm 이동"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
