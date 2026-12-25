"""Shapes of maxmax's camp kit: furniture, lights and the pieces only creatures build, as plain numpy.

Authored in the game's own piece space: (x, y, z) here is Unity (x, z, y), so +Y is the front and sizes match the
colliders of ``IslandSceneBuilder``. Parts named ``Glow`` hold what a snuffed light hides. ``camp_build`` turns the
finished piece round for Unity's default FBX import.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import camp_leaf, camp_maps
from .craft_shapes import (UP, Part, _unit, ball, blob, board, buried, coil, lathe, merge, prism, ring, rot, sheet, spline,
                           strut, sweep)

PERIOD = camp_maps.PERIOD
# Plank rows of the scan as V ranges; the build passes the measured ones.
ROWS = [(k / 18 + 0.002, (k + 1) / 18 - 0.002) for k in range(18)]
CELL, SPAN = 4.0, 4.25


class Shop:
    """Random source and plank rows of one piece."""

    def __init__(self, seed: int, rows):
        self.rng = np.random.default_rng(seed)
        self.rows = rows

    def plank(self, name, center, size, chamfer=0.006, turn=0.35) -> Part:
        """A sawn board: one scanned plank across its width, grain along its longest side, hand-fitted by ``turn`` degrees."""
        rng, size = self.rng, np.asarray(size, dtype=float)
        part = board(name, "Plank", (0, 0, 0), size, rng, chamfer)
        grain, thin = int(np.argmax(size)), int(np.argmin(size))
        wide = 3 - grain - thin
        low, high = self.rows[rng.integers(len(self.rows))]
        scale = np.clip(size[wide] / ((high - low) * PERIOD), 0.7, 1.7)
        start, flip = rng.random(), rng.choice((-1, 1))
        axis = np.abs(part.normals).argmax(axis=1)
        across = np.where(axis == wide, part.verts[:, thin] / size[wide] * 0.9 + 0.31, part.verts[:, wide] / size[wide])
        along = np.where(axis == grain, part.verts[:, thin] * 0.5, part.verts[:, grain])
        uv = np.stack([start + along / (PERIOD * scale), low + (high - low) * np.clip(0.5 + flip * across * 0.96, 0.02, 0.98)], axis=1)
        part = replace(part, uv=uv)
        if turn:
            part = part.turned(rot("xyz"[thin], rng.normal(0, turn)))
        return part.moved(center)

    def beam(self, name, center, size, role="Timber", chamfer=0.01, turn=0.0) -> Part:
        part = board(name, role, (0, 0, 0), size, self.rng, chamfer)
        if turn:
            part = part.turned(rot("z", self.rng.normal(0, turn)))
        return part.moved(center)

    def brace(self, name, start, end, width, thick, role="Timber") -> Part:
        return strut(name, role, start, end, width, thick, self.rng, 0.006)

    def rock(self, name, center, radii, segments=10, rings=7, cuts=7, role="Rock") -> Part:
        """A boulder: an ellipsoid with ``cuts`` worn flats."""
        rng = self.rng
        faces = _unit(rng.normal(size=(cuts, 3)))
        reach = rng.uniform(0.72, 0.92, cuts)

        def worn(p):
            q = p / np.asarray(radii)
            for n, h in zip(faces, reach):
                q = q - np.maximum(q @ n - h, 0)[..., None] * n * 0.85
            return q * np.asarray(radii)
        part = blob(name, role, (0, 0, 0), radii, segments, rings, (0.85, 0.85), worn)
        shift = rng.random(2)
        return replace(part, uv=part.uv + shift).turned(rot("z", rng.uniform(0, 360))).moved(center)

    def log(self, name, start, end, radius, role="Timber", sides=9, bend=0.015) -> Part:
        """A round log with sawn ends."""
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        middle = (start + end) / 2 + self.rng.normal(0, bend, 3)
        path = spline([start, middle, end], 5)
        along = _unit(path[-1] - path[0])
        frame = np.linalg.svd(along[None])[2][1:]
        a = np.linspace(0, math.tau, sides + 1)
        circle = np.cos(a)[:, None] * frame[0] + np.sin(a)[:, None] * frame[1]
        if np.cross(frame[0], frame[1]) @ along < 0:
            circle = circle[::-1]
        size = radius * self.rng.uniform(0.92, 1.08, len(path))
        rows = np.array([p + circle * r for p, r in zip(path, size)])
        rows[:, -1] = rows[:, 0]
        length = np.linalg.norm(end - start)
        u, v = np.linspace(0, length / PERIOD, len(path)), a / math.tau * max(1, round(math.tau * radius / (PERIOD / 2) * 4)) / 4
        shift = self.rng.random(2)
        uv = np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1) + shift
        side = sheet(name, role, rows, uv, wrap_cols=True)
        caps = []
        for center, rim, out in ((path[0], rows[0], -1), (path[-1], rows[-1], 1)):
            face = np.stack([np.repeat(center[None], sides + 1, axis=0), rim][::-out])
            flat = np.stack([(face - center) @ frame[0], (face - center) @ frame[1]], axis=-1) / (PERIOD * 0.6) + shift
            cap = sheet(name, role, face, flat, wrap_cols=True)
            cap.normals[:] = along * out
            caps.append(cap)
        return merge(name, [side, *caps])

    def straws(self, name, center, radius, count, length=(0.12, 0.3), role="Straw", up=0.5, inner=0.0) -> Part:
        """Loose stalks poking out of a round nest rim."""
        rng, parts = self.rng, []
        for _ in range(count):
            a = rng.random() * math.tau
            out = np.array([math.cos(a), math.sin(a), 0.0])
            side = np.array([-out[1], out[0], 0.0]) * rng.choice((-1, 1))
            root = np.asarray(center) + out * (radius + rng.uniform(-inner, 0.03)) + UP * rng.uniform(-0.05, 0.05)
            way = _unit(side * rng.uniform(0.5, 1.0) + out * rng.uniform(-0.1, 0.6) + UP * rng.uniform(-0.1, up))
            reach = rng.uniform(*length)
            tip = root + way * reach - UP * reach * 0.12
            parts.append(_stalk(name, role, root, (root + tip) / 2 + UP * reach * 0.06, tip, 0.0055))
        return buried(merge(name, parts))

    def rope(self, name, path, radius, closed=False, turns=None) -> Part:
        path = np.asarray(path, dtype=float)
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        return merge(name, coil(name, "Straw", path, radius * 0.48, radius * 0.62, turns or max(2, round(length / radius / 7)), 2, 4, closed))


def _stalk(name, role, root, bend, tip, radius) -> Part:
    """A bent three-sided stalk that ends in a point, open at the root: 9 triangles."""
    along = _unit(tip - root)
    first = _unit(np.cross(along, UP + np.array([0.1, 0.05, 0.0])))
    second = np.cross(along, first)
    a = np.linspace(0, math.tau, 4)
    circle = np.cos(a)[:, None] * first + np.sin(a)[:, None] * second
    rows = np.stack([root + circle * radius, bend + circle * radius * 0.85, np.repeat(tip[None], 4, axis=0)])
    rows[:, -1] = rows[:, 0]
    tu, tv = camp_maps.TILE[role]
    reach = np.linalg.norm(tip - root)
    uv = np.stack(np.meshgrid(np.array([0, 0.5, 1.0]) * reach / tu + root[0], a / math.tau * 0.03 / tv + root[1], indexing="ij"), axis=-1)
    part = sheet(name, role, rows, uv, wrap_cols=True)
    if np.einsum("ij,ij->i", part.normals[:4], circle).sum() < 0:
        part = sheet(name, role, rows[:, ::-1], uv[:, ::-1], wrap_cols=True)
    return buried(part)


def _nails(points, radius=0.011, axis=UP, role="Iron") -> list[Part]:
    """Low six-sided nail heads."""
    out = []
    axis = _unit(np.asarray(axis, dtype=float))
    for p in points:
        head = lathe("Nails", role, [(radius, 0), (radius * 0.72, radius * 0.5), (0, radius * 0.62)], 6)
        turn = np.eye(3) if axis[2] > 0.9 else np.stack([_unit(np.cross(UP, axis)), UP, axis], axis=1)
        if np.linalg.det(turn) < 0:
            turn[:, 0] *= -1
        out.append(buried(head.turned(turn).moved(p)))
    return out


def _strap(name, role, path, width, thick, out) -> Part:
    """A flat band of metal along ``path`` lying on the side ``out`` (one direction, or one per point)."""
    path = np.asarray(path, dtype=float)
    tangent = _unit(np.gradient(path, axis=0))
    out = np.broadcast_to(np.asarray(out, dtype=float), path.shape)
    out = _unit(out - tangent * np.einsum("ij,ij->i", out, tangent)[:, None])
    side = np.cross(tangent, out)
    h = width / 2
    section = [(-h, -0.002), (-h, thick), (h, thick), (h, -0.002)]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    tu, tv = camp_maps.TILE[role]
    parts, across = [], 0.0
    for (s0, o0), (s1, o1) in zip(section, section[1:]):
        grid = np.stack([path + side * s0 + out * o0, path + side * s1 + out * o1], axis=1)
        step = math.dist((s0, o0), (s1, o1))
        uv = np.stack(np.meshgrid(along / tu, [across / tv, (across + step) / tv], indexing="ij"), axis=-1)
        part = sheet(name, role, grid, uv)
        away = out + side * np.sign(s0 + s1) * 3
        if np.einsum("ij,ij->i", part.normals, np.repeat(away, 2, axis=0)).mean() < 0:
            part = sheet(name, role, grid[:, ::-1], uv[:, ::-1])
        parts.append(part)
        across += step
    return buried(merge(name, parts))


def _two_sided(name, role, points, uv) -> Part:
    """A sheet seen from both sides. The sides lie a millimetre apart, so rays and depth tests can tell them apart."""
    front, back = sheet(name, role, points, uv), sheet(name, role, points[:, ::-1], uv[:, ::-1])
    return buried(merge(name, [replace(side, verts=side.verts + side.normals * 0.0005) for side in (front, back)]))


def _blade(name, role, base, tip, width, droop=0.0, fold=0.2, rows=4) -> Part:
    """A leaf or petal of two faces without thickness: 4 (rows - 1) - 2 triangles a side, one repeat of the leaf map."""
    base, tip = np.asarray(base, dtype=float), np.asarray(tip, dtype=float)
    along = tip - base
    side = np.cross(along, UP)
    side = _unit(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0])
    up = _unit(np.cross(side, along))
    t = np.linspace(0, 1, rows)[:, None]
    half = width / 2 * np.sin(np.pi * np.clip(t, 0.0, 1.0) ** 0.8).round(9)
    middle = base + along * t + UP * droop * (4 * t * (1 - t) - 2 * t ** 2)
    points = np.stack([middle - side * half + up * half * fold, middle, middle + side * half + up * half * fold], axis=1)
    uv = np.stack(np.broadcast_arrays(np.clip(t, 0.02, 0.98), np.array([0.04, 0.5, 0.96])), axis=-1)
    return _two_sided(name, role, points, uv)


def _slat(s, name, role, center, size, turn=None) -> Part:
    """A plain box of 12 triangles; its edges are rounded by the bake."""
    part = s.plank(name, (0, 0, 0), size, 0.0008, 0) if role == "Plank" else s.beam(name, (0, 0, 0), size, role, 0.0008)
    # Keep the six faces, push them out to the full size.
    faces = [f for f in part.faces if np.ptp(part.normals[f], axis=0).max() < 1e-9
             and np.abs(np.cross(part.verts[f[1]] - part.verts[f[0]], part.verts[f[2]] - part.verts[f[0]])
                        @ part.normals[f[0]]) > 1e-9 and _flat(part, f)]
    half = np.asarray(size) / 2
    verts = np.sign(part.verts) * half
    part = buried(replace(part, verts=verts, faces=np.array(faces)))
    return (part if turn is None else part.turned(turn)).moved(center)


def _flat(part, f) -> bool:
    cross = np.cross(part.verts[f[1]] - part.verts[f[0]], part.verts[f[2]] - part.verts[f[0]])
    return _unit(cross) @ part.normals[f[0]] > 0.999


def _moss(shop, name, center, radii, seed_turn=0.0) -> Part:
    """A flat cushion of moss."""
    rng = shop.rng
    wave = rng.uniform(0, math.tau, 3)

    def lumpy(p):
        a = np.arctan2(p[..., 1], p[..., 0])
        k = 1 + 0.14 * np.sin(3 * a + wave[0]) + 0.09 * np.sin(5 * a + wave[1])
        return p * np.stack([k, k, np.ones_like(k)], axis=-1)
    return blob(name, "Moss", center, radii, 12, 5, (0.8, 1.0), lumpy).turned(rot("z", seed_turn), center)


# ---------------------------------------------------------------- pieces

def straw_nest(s: Shop) -> list[Part]:
    """A wound straw ring, a soft bed and rope lashings. The rim stays under the 0.3 m step."""
    rng, parts = s.rng, []
    a = np.linspace(0, math.tau, 30, endpoint=False)
    for k, (radius, z, wire) in enumerate(((0.63, 0.085, 0.092), (0.655, 0.18, 0.062))):
        path = np.stack([np.cos(a) * radius, np.sin(a) * radius, np.full_like(a, z)], axis=1)
        path += np.stack([np.cos(a), np.sin(a), 0 * a], axis=1) * (0.012 * np.sin(5 * a + k))[:, None]
        path[:, 2] += 0.008 * np.sin(7 * a + 2 * k)
        parts.append(sweep("Rim", "Straw", path, wire * (1 + 0.07 * np.sin(9 * a + k)), 8, closed=True))
    bed = lathe("Bed", "Straw", [(0.62, 0.05), (0.56, 0.115), (0.4, 0.1), (0.2, 0.088), (0, 0.092)], 26,
                lambda t, k: 1 + 0.025 * np.sin(5 * t + k))
    parts.append(buried(replace(bed, uv=bed.verts[:, :2] / camp_maps.TILE["Straw"])))
    for k in range(6):
        turn = k / 6 * math.tau + 0.2
        t = np.linspace(0, math.tau, 8, endpoint=False) + 0.2
        loop = np.stack([0.64 + 0.112 * np.cos(t), 0 * t, 0.122 + 0.135 * np.sin(t)], axis=1)
        loop[:, 2] = np.maximum(loop[:, 2], 0.008)
        for side in (-0.017, 0.017):
            band = sweep("Lashing", "Straw", loop + (0, side, 0), 0.0145, 4, closed=True)
            parts.append(band.turned(rot("z", math.degrees(turn))))
    parts.append(s.straws("Loose straw", (0, 0, 0.16), 0.66, 58, inner=0.09))
    parts.append(s.straws("Loose straw", (0, 0, 0.11), 0.36, 26, up=0.12, inner=0.3))
    for turn, reach in ((0.7, 0.3), (3.6, 0.38)):
        base = np.array([math.cos(turn) * reach, math.sin(turn) * reach, 0.128])
        parts.append(_blade("Leaf", "Foliage", base, base + (0.12 * math.cos(turn + 1.9), 0.12 * math.sin(turn + 1.9), 0.02), 0.06, 0.02, 0.25, 4))
    return parts


def big_chest(s: Shop) -> list[Part]:
    """An iron-bound storage trunk, 1.7 x 0.95 m, with a low arched lid ending at 1.06 m."""
    parts = []
    w, d, floor, top = 1.66, 0.9, 0.07, 0.84
    count, gap = 4, 0.004
    step = (top - floor) / count
    for k in range(count):
        z = floor + step * (k + 0.5)
        for y in (-d / 2 + 0.02, d / 2 - 0.02):
            parts.append(s.plank("Boards", (0, y, z), (w, 0.04, step - gap), turn=0.12))
        for x in (-w / 2 + 0.02, w / 2 - 0.02):
            parts.append(s.plank("Boards", (x, 0, z), (0.04, d - 0.08, step - gap), turn=0.12))
    for x in (-w / 2 + 0.045, w / 2 - 0.045):
        for y in (-d / 2 + 0.045, d / 2 - 0.045):
            parts.append(s.beam("Corner posts", (x, y, top / 2), (0.11, 0.11, top), "TimberDark"))
    parts.append(s.beam("Skids", (0, d / 2 - 0.09, 0.035), (w - 0.1, 0.1, 0.07), "TimberDark"))
    parts.append(s.beam("Skids", (0, -d / 2 + 0.09, 0.035), (w - 0.1, 0.1, 0.07), "TimberDark"))
    # Lid: five staves on a shallow arch, end caps, an overhanging front rail.
    arch = lambda y: 0.885 + 0.14 * (1 - (y / 0.5) ** 2)
    edges = np.linspace(-0.5, 0.5, 6)
    for y0, y1 in zip(edges, edges[1:]):
        z0, z1 = arch(y0), arch(y1)
        tilt = math.degrees(math.atan2(z1 - z0, y1 - y0))
        stave = s.plank("Lid staves", (0, 0, 0), (1.76, math.dist((y0, z0), (y1, z1)) - 0.004, 0.035), turn=0.1)
        parts.append(stave.turned(rot("x", tilt)).moved((0, (y0 + y1) / 2, (z0 + z1) / 2)))
    outline = np.array([(y, arch(y) - 0.012) for y in np.linspace(0.47, -0.47, 9)] + [(-0.47, 0.845), (0.47, 0.845)])
    for x in (-0.83, 0.83):
        cap = prism("Lid ends", "TimberDark", outline, 0.05, 0.005)
        parts.append(cap.turned(rot("z", 90)).moved((x, 0, 0)))
    for y in (-0.462, 0.462):
        parts.append(s.beam("Lid rails", (0, y, 0.872), (1.72, 0.05, 0.05), "TimberDark", 0.008))
    for x in (-w / 2 - 0.004, w / 2 + 0.004):
        for y in (-d / 2 - 0.004, d / 2 + 0.004):
            sx, sy = math.copysign(1, x), math.copysign(1, y)
            for z in (0.13, 0.72):
                parts.append(_strap("Corner irons", "Iron", [(x - sx * 0.17, y, z), (x - sx * 0.002, y, z)], 0.055, 0.006, (0, sy, 0)))
                parts.append(_strap("Corner irons", "Iron", [(x, y - sy * 0.17, z), (x, y - sy * 0.002, z)], 0.055, 0.006, (sx, 0, 0)))
    # Iron: two full bands, corner shoes, hasps with rings, side handles.
    y = np.linspace(0.505, -0.505, 9)
    for x in (-0.52, 0.52):
        parts.append(_strap("Bands", "Iron", [(x, yy, arch(yy) + 0.017) for yy in y], 0.075, 0.01, (0, 0, 1)))
        for sign in (1, -1):
            parts.append(_strap("Bands", "Iron", [(x, sign * (d / 2 + 0.002), z) for z in (0.02, 0.83)], 0.075, 0.01, (0, sign, 0)))
            parts += _nails([(x, sign * (d / 2 + 0.012), z) for z in (0.16, 0.45, 0.76)], 0.013, (0, sign, 0))
        parts += _nails([(x, yy, arch(yy) + 0.027) for yy in (-0.33, 0.0, 0.33)], 0.013)
    for x in (-0.52, 0.52):
        plate = np.array([(-0.055, -0.1), (0.055, -0.1), (0.055, 0.05), (0.03, 0.085), (-0.03, 0.085), (-0.055, 0.05)])
        parts.append(prism("Hasps", "Bronze", plate, 0.016, 0.004).moved((x, d / 2 + 0.018, 0.79)))
        parts.append(ring("Rings", "Iron", (x, d / 2 + 0.036, 0.735), 0.034, 0.008, 12, 4, (0, 1, 0)))
        parts.append(ball("Hasps", "Bronze", (x, d / 2 + 0.032, 0.775), 0.014, 8, 5))
    for sign in (-1, 1):
        x = sign * (w / 2 + 0.0)
        grip = spline([(x, -0.15, 0.6), (x + sign * 0.045, -0.12, 0.53), (x + sign * 0.055, 0, 0.5), (x + sign * 0.045, 0.12, 0.53), (x, 0.15, 0.6)], 9)
        parts.append(s.rope("Handles", grip, 0.021))
        for y0 in (-0.15, 0.15):
            parts.append(ball("Handle eyes", "Iron", (x + sign * 0.006, y0, 0.61), (0.02, 0.028, 0.028), 8, 5))
    return parts


def _legs(s, xs, ys, height, size, role="Timber") -> list[Part]:
    return [s.beam("Legs", (x, y, height / 2), (size, size, height), role, 0.008) for x in xs for y in ys]


def workbench(s: Shop) -> list[Part]:
    """Bench top at 0.92 m with a shelf, a wooden vise and the tools of the last job."""
    rng, parts = s.rng, []
    edges = np.linspace(-0.45, 0.45, 5)
    for y0, y1 in zip(edges, edges[1:]):
        parts.append(s.plank("Top", (rng.normal(0, 0.006), (y0 + y1) / 2, 0.885), (1.7, y1 - y0 - 0.005, 0.07), 0.008, 0.08))
    parts += _legs(s, (-0.72, 0.72), (-0.34, 0.34), 0.85, 0.115)
    for y in (-0.34, 0.34):
        parts.append(s.beam("Rails", (0, y, 0.795), (1.36, 0.05, 0.1)))
        parts.append(s.beam("Rails", (0, y, 0.2), (1.36, 0.05, 0.08)))
    for x in (-0.72, 0.72):
        parts.append(s.beam("Rails", (x, 0, 0.8), (0.05, 0.6, 0.09)))
        parts.append(s.beam("Rails", (x, 0, 0.2), (0.05, 0.6, 0.08)))
    for sign in (-1, 1):
        parts.append(s.brace("Braces", (sign * 0.67, -0.34, 0.5), (sign * 0.36, -0.34, 0.76), 0.06, 0.035))
    for k, y in enumerate(np.linspace(-0.25, 0.25, 4)):
        parts.append(s.plank("Shelf", (0, y, 0.255), (1.4, 0.155, 0.025), 0.004, 0.4))
    # Offcuts on the shelf.
    for k, (x, y, z, turn) in enumerate(((-0.35, 0.02, 0.297, 4), (-0.3, -0.06, 0.343, -7), (-0.36, 0.03, 0.389, 2))):
        parts.append(s.plank("Offcuts", (0, 0, 0), (0.52, 0.11, 0.045), 0.004, 0).turned(rot("z", turn)).moved((x, y, z)))
    parts.append(s.log("Offcuts", (0.12, -0.12, 0.33), (0.58, -0.05, 0.33), 0.06))
    parts.append(s.log("Offcuts", (0.14, 0.06, 0.325), (0.55, 0.12, 0.325), 0.055))
    # Face vise at the front left.
    parts.append(s.beam("Vise", (-0.5, 0.505, 0.8), (0.3, 0.06, 0.2), "TimberDark", 0.012))
    parts.append(sweep("Vise screw", "Iron", [(-0.5, 0.42, 0.79), (-0.5, 0.6, 0.79)], 0.018, 8))
    parts.append(sweep("Vise handle", "Timber", [(-0.62, 0.595, 0.79), (-0.38, 0.595, 0.79)], 0.011, 7))
    # Whetstone, mallet, saw, chisel and shavings; nothing passes 1.13 m.
    parts.append(s.rock("Whetstone", (-0.45, -0.12, 0.965), (0.17, 0.12, 0.055), 10, 5, 8))
    head = s.beam("Mallet", (0, 0, 0), (0.17, 0.095, 0.1), "TimberDark", 0.014)
    handle = sweep("Mallet", "Timber", [(0, 0.03, 0), (0, -0.13, 0), (0, -0.3, 0)], [0.015, 0.014, 0.018], 7)
    parts += [p.turned(rot("z", -38)).moved((0.42, 0.13, 0.972)) for p in (head, handle)]
    blade = np.array([(-0.24, -0.035), (0.2, -0.055), (0.2, 0.05), (-0.24, 0.018)])
    saw = [prism("Saw", "Iron", blade, 0.005, 0.001), prism("Saw grip", "TimberDark", np.array(
        [(0.17, -0.07), (0.31, -0.06), (0.33, 0.0), (0.29, 0.07), (0.17, 0.06)]), 0.024, 0.006)]
    parts += [p.turned(rot("x", 90)).turned(rot("z", 14)).moved((0.02, -0.24, 0.935)) for p in saw]
    parts.append(sweep("Chisel", "Iron", [(0.1, 0.22, 0.93), (0.2, 0.25, 0.93)], [0.008, 0.007], 5, flat=0.5))
    parts.append(sweep("Chisel", "Timber", [(0.2, 0.25, 0.934), (0.31, 0.283, 0.936)], [0.011, 0.015], 7))
    for _ in range(9):
        x, y, turn = rng.uniform(-0.15, 0.75), rng.uniform(-0.38, 0.38), rng.uniform(0, 360)
        t = np.linspace(0.6, 5.6, 7)
        curl = np.stack([0.014 * t / 4 * np.cos(t), 0 * t, 0.013 + 0.013 * t / 5.6 * np.sin(t)], axis=1)
        grid = np.stack([curl - (0, 0.011, 0), curl + (0, 0.011, 0)], axis=1)
        uv = np.stack(np.meshgrid(np.linspace(0, 0.03, 7), [0.4, 0.412], indexing="ij"), axis=-1)
        both = merge("Shavings", [sheet("Shavings", "Timber", grid, uv), sheet("Shavings", "Timber", grid[:, ::-1], uv[:, ::-1])])
        parts.append(buried(both.turned(rot("z", turn)).moved((x, y, 0.92))))
    return parts


def wood_chair(s: Shop) -> list[Part]:
    """A pegged chair: seat at 0.495 m, slatted back to 1.1 m behind (-Y)."""
    parts = []
    for y0, y1 in zip(np.linspace(-0.275, 0.275, 4), np.linspace(-0.275, 0.275, 4)[1:]):
        parts.append(s.plank("Seat", (0, (y0 + y1) / 2, 0.475), (0.55, y1 - y0 - 0.004, 0.036), 0.007, 0.2))
    for x in (-0.23, 0.23):
        parts.append(s.brace("Legs", (x * 1.04, 0.245, 0.0), (x, 0.22, 0.457), 0.05, 0.05))
        # Back posts lean out above the seat.
        parts.append(s.brace("Legs", (x * 1.04, -0.27, 0.0), (x, -0.235, 0.46), 0.052, 0.05))
        parts.append(s.brace("Back posts", (x, -0.236, 0.44), (x, -0.275, 1.08), 0.05, 0.045))
        parts.append(s.beam("Stretchers", (x, -0.01, 0.2), (0.028, 0.46, 0.035)))
        parts.append(s.beam("Aprons", (x, -0.01, 0.43), (0.028, 0.43, 0.055)))
    parts.append(s.beam("Stretchers", (0, -0.01, 0.2), (0.44, 0.028, 0.035)))
    for y in (0.222, -0.236):
        parts.append(s.beam("Aprons", (0, y, 0.43), (0.42, 0.026, 0.055)))
    crest = np.array([(-0.285, -0.05), (0.285, -0.05), (0.285, 0.02), (0.15, 0.05), (0, 0.06), (-0.15, 0.05), (-0.285, 0.02)])
    parts.append(prism("Crest", "Timber", crest, 0.034, 0.007).turned(rot("x", 3.5)).moved((0, -0.27, 1.045)))
    for x in (-0.12, 0.0, 0.12):
        parts.append(s.plank("Slats", (0, 0, 0), (0.075, 0.018, 0.5), 0.004, 0.3).turned(rot("x", 3.5)).moved((x, -0.255, 0.755)))
    parts += _nails([(x, y, 0.493) for x in (-0.235, 0.235) for y in (-0.19, 0.0, 0.19)], 0.009, UP, "TimberDark")
    return parts


def wood_table(s: Shop) -> list[Part]:
    """A trestle table, 1.5 x 0.95 m, top at 0.8 m."""
    parts = []
    edges = np.linspace(-0.475, 0.475, 6)
    for y0, y1 in zip(edges, edges[1:]):
        parts.append(s.plank("Top", (s.rng.normal(0, 0.005), (y0 + y1) / 2, 0.775), (1.5, y1 - y0 - 0.004, 0.05), 0.008, 0.08))
    for x in (-0.56, 0.56):
        parts.append(s.beam("Battens", (x, 0, 0.722), (0.09, 0.84, 0.056)))
        for sign in (-1, 1):
            parts.append(s.brace("Legs", (x, sign * 0.38, 0.0), (x, sign * 0.24, 0.7), 0.09, 0.085))
        parts.append(s.beam("Cross rails", (x, 0, 0.24), (0.05, 0.66, 0.075)))
        parts += _nails([(x, y, 0.8) for y in (-0.38, -0.19, 0.0, 0.19, 0.38)], 0.011)
    parts.append(s.beam("Stretcher", (0, 0, 0.24), (1.3, 0.05, 0.09)))
    for sign in (-1, 1):
        parts.append(s.beam("Wedges", (sign * 0.625, 0, 0.25), (0.02, 0.03, 0.14), "TimberDark", 0.004))
        parts.append(s.brace("Braces", (sign * 0.22, 0, 0.27), (sign * 0.5, 0, 0.69), 0.055, 0.04))
    return parts


def campfire(s: Shop) -> list[Part]:
    """Nine field stones, a burnt teepee of logs, embers and flames. The flames hide when the fire is snuffed."""
    rng, parts = s.rng, []
    for k in range(9):
        a = k / 9 * math.tau + rng.normal(0, 0.05)
        size = np.array([0.135, 0.115, 0.1]) * rng.uniform(0.86, 1.16)
        parts.append(s.rock("Stones", (math.sin(a) * 0.55, math.cos(a) * 0.55, size[2] * 0.62), size, 9, 6, 7))
    ash = lathe("Ash", "Earth", [(0.5, 0.004), (0.42, 0.03), (0.25, 0.05), (0, 0.06)], 16)
    parts.append(buried(replace(ash, role="Earth")))
    for k in range(5):
        a = k / 5 * math.tau + 0.4 + rng.normal(0, 0.1)
        foot = np.array([math.cos(a) * 0.36, math.sin(a) * 0.36, 0.055])
        top = np.array([-math.cos(a) * 0.05, -math.sin(a) * 0.05, 0.4 + 0.03 * (k % 2)])
        cut = foot + (top - foot) * 0.42
        parts.append(s.log("Logs", foot, cut, 0.052, "Timber", 8, 0.004))
        parts.append(s.log("Burnt ends", cut - (top - foot) * 0.02, top, 0.05, "Char", 8, 0.006))
    parts.append(s.log("Logs", (-0.4, 0.2, 0.06), (0.05, 0.36, 0.065), 0.05, "Timber", 8))
    glow = [blob("Glow", "Ember", (0, 0, 0.055), (0.24, 0.24, 0.05), 12, 5)]
    for x, y, height, width, lean in ((0, 0, 0.66, 0.15, 0.02), (0.1, 0.04, 0.46, 0.105, 0.07), (-0.1, 0.03, 0.5, 0.11, -0.06),
                                      (0.03, -0.11, 0.4, 0.1, 0.05), (-0.04, 0.11, 0.38, 0.09, -0.05)):
        glow.append(_tongue(x, y, 0.07, height, width, lean, rng.uniform(0, math.tau)))
    return parts + glow


def _tongue(x, y, z, height, width, lean, phase) -> Part:
    """One flame: full near the root, hollow-cheeked towards a point that licks sideways."""
    t = np.linspace(0, 1, 12)
    r = width * (np.sin(np.pi * t ** 0.55) ** 1.25 * (1 - 0.35 * t) + 0.02)
    r[0] = r[-1] = 0
    a = np.linspace(0, math.tau, 11)
    sway = np.stack([lean * t ** 1.4 + 0.045 * np.sin(5.2 * t + phase) * t, 0.04 * np.sin(4.4 * t + phase + 1) * t], axis=1)
    rows = np.stack([np.stack([x + s0 + k * np.cos(a + 1.6 * tt), y + s1 + k * 0.78 * np.sin(a + 1.6 * tt), np.full_like(a, z + height * tt)], axis=1)
                     for tt, k, (s0, s1) in zip(t, r, sway)])
    rows[:, -1] = rows[:, 0]
    uv = np.stack(np.meshgrid(np.clip(t, 0.02, 0.98), a / math.tau * 0.6 + 0.2, indexing="ij")[::-1], axis=-1)
    return sheet("Glow", "Flame", rows, uv, wrap_cols=True)


def _hip_roof(s, z, half, rise, role="Timber") -> list[Part]:
    """A small hipped cap of four tapering boards."""
    parts = []
    for k in range(4):
        base = np.array([(-half, half, 0.0), (half, half, 0.0), (0.012, 0.012, rise), (-0.012, 0.012, rise)])
        lift = np.array([0, 0, 0.018])
        rows = [np.stack([base[0], base[1]]), np.stack([base[3], base[2]])]
        top = np.stack([rows[0] + lift, rows[1] + lift])
        tu, tv = camp_maps.TILE[role]
        shift = s.rng.random(2)
        flat = lambda g: np.stack([g[..., 0] / tu, (g[..., 1] + g[..., 2]) / tv], axis=-1) + shift
        outer = sheet("Roof", role, top[:, ::-1], flat(top[:, ::-1]))
        rim = np.stack([rows[0], rows[0] + lift])
        eave = sheet("Roof", role, rim[:, ::-1], flat(rim[:, ::-1] * (1, 1, 1)))
        parts += [buried(p.turned(rot("z", 90 * k)).moved((0, 0, z))) for p in (outer, eave)]
    under = sheet("Roof", role, np.array([[(-half, -half, z), (-half, half, z)], [(half, -half, z), (half, half, z)]]),
                  np.array([[(0, 0), (0, 0.4)], [(0.2, 0), (0.2, 0.4)]]))
    if under.normals[0, 2] > 0:
        under = replace(under, faces=under.faces[:, ::-1], normals=-under.normals)
    return parts + [buried(under)]


def lantern(s: Shop) -> list[Part]:
    """A post lamp: stone foot, braced post, paper panes in a timber cage, light at 1.7 m."""
    parts = [s.rock("Foot", (0, 0, 0.055), (0.225, 0.225, 0.085), 12, 6, 9)]
    parts.append(s.beam("Post", (0, 0, 0.8), (0.085, 0.085, 1.5), "TimberDark", 0.012))
    for turn in (0, 90, 180, 270):
        parts.append(s.brace("Knees", (0.035, 0, 1.33), (0.145, 0, 1.49), 0.034, 0.03, "TimberDark").turned(rot("z", turn)))
        parts.append(s.brace("Foot braces", (0.17, 0, 0.1), (0.04, 0, 0.32), 0.04, 0.034, "TimberDark").turned(rot("z", turn)))
    for z, size, thick in ((1.515, 0.33, 0.034), (1.865, 0.32, 0.03)):
        parts.append(s.beam("Cage", (0, 0, z), (size, size, thick), "TimberDark", 0.008))
    for x in (-0.13, 0.13):
        for y in (-0.13, 0.13):
            parts.append(s.beam("Cage", (x, y, 1.69), (0.028, 0.028, 0.33), "TimberDark", 0.005))
    for turn in range(4):
        spin = rot("z", 90 * turn)
        parts.append(s.beam("Cage", (0, 0.133, 1.69), (0.012, 0.012, 0.32), "TimberDark", 0.003).turned(spin))
        parts.append(s.beam("Cage", (0, 0.133, 1.755), (0.24, 0.012, 0.012), "TimberDark", 0.003).turned(spin))
    parts.append(s.beam("Glow", (0, 0, 1.69), (0.244, 0.244, 0.325), "Pane", 0.004))
    parts += _hip_roof(s, 1.878, 0.215, 0.12, "TimberDark")
    parts.append(ball("Finial", "Iron", (0, 0, 2.02), (0.02, 0.02, 0.026), 8, 6))
    return parts


def clear_lantern(s: Shop) -> list[Part]:
    """The truth lamp: a dressed stone pillar holding a pale crystal in a bronze cradle, light at 1.72 m."""
    parts = [s.beam("Plinth", (0, 0, 0.05), (0.4, 0.4, 0.1), "Rock", 0.016), s.beam("Plinth", (0, 0, 0.14), (0.29, 0.29, 0.08), "Rock", 0.014)]
    pillar = lathe("Pillar", "Rock", [(0.082, 0.17), (0.082, 0.2), (0.066, 0.24), (0.056, 0.85), (0.058, 1.28), (0.085, 1.35), (0.1, 1.37), (0.1, 1.41), (0, 1.41)],
                   8, None)
    parts.append(buried(pillar))
    for z in (0.225, 1.3):
        parts.append(ring("Collars", "Bronze", (0, 0, z), 0.066 if z < 1 else 0.066, 0.011, 16, 5))
    cup = lathe("Cradle", "Bronze", [(0.05, 1.41), (0.075, 1.435), (0.12, 1.5), (0.128, 1.53), (0.118, 1.53), (0.06, 1.46), (0, 1.45)], 16)
    parts.append(buried(cup))
    for k in range(4):
        a = math.radians(45 + 90 * k)
        arc = [(0.122, 1.52), (0.183, 1.62), (0.192, 1.74), (0.15, 1.88), (0.05, 1.955)]
        path = spline([(r * math.cos(a), r * math.sin(a), z) for r, z in arc], 11)
        parts.append(sweep("Ribs", "Bronze", path, 0.0105, 6, hint=(math.cos(a), math.sin(a), 0), flat=0.6))
    parts.append(ring("Ribs", "Bronze", (0, 0, 1.725), 0.186, 0.0075, 28, 5))
    parts.append(lathe("Cap", "Bronze", [(0.0, 1.925), (0.1, 1.925), (0.118, 1.94), (0.085, 1.965), (0.035, 1.985), (0.018, 2.01), (0.024, 2.035), (0, 2.06)], 16))
    # A cut crystal: eight-sided, its facets flat.
    rings_ = [(0.0, 1.53), (0.105, 1.6), (0.155, 1.72), (0.11, 1.85), (0.0, 1.925)]
    parts.append(_faceted("Glow", "Crystal", rings_, 8))
    return parts


def _faceted(name, role, profile, sides) -> Part:
    """A turned shape whose facets keep flat normals; each ring is turned half a step."""
    rows = []
    for k, (r, z) in enumerate(profile):
        a = (np.arange(sides) + 0.5 * (k % 2)) / sides * math.tau
        rows.append(np.stack([r * np.cos(a), r * np.sin(a), np.full(sides, z)], axis=1))
    tris = []
    for k in range(len(rows) - 1):
        low, high = rows[k], rows[k + 1]
        for j in range(sides):
            n = (j + 1) % sides
            if k % 2 == 0:
                tris += [(low[j], low[n], high[j]), (low[n], high[n], high[j])]
            else:
                tris += [(low[j], low[n], high[n]), (low[j], high[n], high[j])]
    tris = np.array(tris)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    keep = np.linalg.norm(cross, axis=1) > 1e-9
    tris, normals = tris[keep], _unit(cross[keep])
    center = tris.mean(axis=1) - np.array([0, 0, np.mean([z for _, z in profile])])
    turned = np.einsum("ij,ij->i", center, normals) < 0
    tris[turned] = tris[turned][:, ::-1]
    normals[turned] *= -1
    verts = tris.reshape(-1, 3)
    tu, tv = camp_maps.TILE[role]
    uv = np.stack([np.arctan2(verts[:, 1], verts[:, 0]) * 0.15 / tu, verts[:, 2] / tv], axis=1)
    return Part(name, role, verts, np.arange(len(verts)).reshape(-1, 3), np.repeat(normals, 3, axis=0), uv)


def glow_lantern(s: Shop) -> list[Part]:
    """What a glimmer grows: three twined stalks holding a glowing seed pod, firefly motes round it. Light at 1.6 m."""
    rng = s.rng
    parts = [s.rock("Foot", (0, 0, 0.075), (0.31, 0.29, 0.1), 12, 6, 8)]
    parts.append(_moss(s, "Moss", (0.02, 0.0, 0.152), (0.22, 0.19, 0.045)))
    for k in range(3):
        a = np.linspace(0, 1, 13)
        turn = k / 3 * math.tau + a * math.tau * 0.85
        reach = np.interp(a, [0, 0.12, 0.5, 0.85, 1.0], [0.17, 0.1, 0.06, 0.075, 0.13])
        path = np.stack([reach * np.cos(turn), reach * np.sin(turn), 0.12 + a * 1.25], axis=1)
        parts.append(sweep("Stalks", "Vine", path, np.interp(a, [0, 0.2, 1], [0.045, 0.032, 0.022]), 7))
        for at, size in ((3, 0.24), (6, 0.21), (9, 0.19)):
            out = _unit(path[at] * (1, 1, 0) + 1e-6)
            tip = path[at] + out * size + UP * size * 0.45
            parts.append(_blade("Leaves", "Foliage", path[at], tip, 0.12, 0.03, 0.22, 5))
    # Five sepals cup the pod.
    for k in range(5):
        a = k / 5 * math.tau + 0.3
        out, side = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
        t = np.linspace(-0.985, 0.12, 6)[:, None]
        reach = 0.28 * np.sqrt(np.clip(1 - np.abs(t) ** 2.3, 0, 1)) * 1.05 + 0.006
        half = 0.105 * np.sin(np.pi * np.clip((t + 1.05) / 1.17, 0, 1) ** 0.75).round(9)
        middle = out * reach + UP * (1.6 + 0.24 * t)
        middle[-1] += out * 0.05
        edge = lambda sign: middle + sign * side * half - out * half * 0.42
        points = np.stack([edge(-1), middle, edge(1)], axis=1)
        uv = np.stack(np.broadcast_arrays(np.linspace(0.04, 0.96, 6)[:, None], np.array([0.04, 0.5, 0.96])), axis=-1)
        parts.append(_two_sided("Sepals", "Foliage", points, uv))
    rib = lambda t, k: 1 + 0.045 * np.cos(6 * t)
    z = np.linspace(-1, 1, 11)
    profile = np.stack([0.28 * np.sqrt(np.clip(1 - np.abs(z) ** 2.3, 0, 1)), 1.6 + 0.235 * z + 0.03 * np.clip(z, 0, 1) ** 4], axis=1)
    pod = lathe("Glow", "Firefly", profile, 24, rib)
    grid = pod.uv.reshape(11, 25, 2)
    grid[..., 0], grid[..., 1] = np.linspace(0, 1, 11)[:, None], np.linspace(0, 2, 25)
    glow = [replace(pod, uv=grid.reshape(-1, 2))]
    parts.append(sweep("Stem", "Vine", spline([(0, 0, 1.845), (0.012, 0.005, 1.9), (0.05, 0.0, 1.94), (0.085, 0.0, 1.915)], 7), [0.022, 0.017, 0.013, 0.011, 0.01, 0.008, 0.006], 6))
    parts.append(_blade("Leaves", "Foliage", (0.01, 0.0, 1.87), (-0.17, 0.05, 1.93), 0.1, 0.03, 0.2, 5))
    for k in range(5):
        a = k * 1.26
        glow.append(ball("Glow", "Firefly", (math.sin(a) * 0.42, math.cos(a) * 0.42, 1.5 + (k % 2) * 0.3), rng.uniform(0.024, 0.034), 7, 5))
    return parts + glow


def alarm_bell(s: Shop) -> list[Part]:
    """A bronze bell under a small shingled gable, posts at x = +-0.45, beam at 2 m."""
    parts = []
    for x in (-0.45, 0.45):
        parts.append(s.beam("Posts", (x, 0, 1.0), (0.12, 0.12, 2.0), "TimberDark", 0.014))
        parts.append(s.rock("Footings", (x, 0, 0.045), (0.14, 0.14, 0.085), 10, 5, 7))
        inward = -math.copysign(1, x)
        parts.append(s.brace("Braces", (x + inward * 0.05, 0, 1.62), (x + inward * 0.2, 0, 1.95), 0.05, 0.05, "TimberDark"))
        for sign in (-1, 1):
            parts.append(s.brace("Braces", (x, sign * 0.26, 0.05), (x, sign * 0.05, 0.55), 0.055, 0.05, "TimberDark"))
    parts.append(s.beam("Beam", (0, 0, 2.0), (1.14, 0.13, 0.12), "TimberDark", 0.014))
    # Gable: rafters, a ridge and two rows of shingles each side.
    for x in (-0.52, 0.52):
        for sign in (-1, 1):
            parts.append(s.brace("Rafters", (x, sign * 0.27, 2.06), (x, 0, 2.245), 0.045, 0.04, "TimberDark"))
    for sign in (-1, 1):
        for row in range(2):
            low, high = np.array([0.315 - 0.15 * row, 2.052 + 0.105 * row]), np.array([0.13 - 0.13 * row, 2.187 + 0.092 * row])
            x = -0.62
            while x < 0.6:
                width = min(s.rng.uniform(0.13, 0.2), 0.62 - x)
                if width < 0.05:
                    break
                sag = s.rng.normal(0, 0.004)
                span = (high - low)
                middle = (sign * (low[0] + high[0]) / 2, (low[1] + high[1]) / 2 + sag)
                board_ = _slat(s, "Shingles", "Timber", (0, 0, 0), (width - 0.006, float(np.hypot(*span)) + 0.02, 0.017))
                slope = math.degrees(math.atan2(-sign * span[1], abs(span[0])))
                parts.append(board_.turned(rot("x", slope)).moved((x + width / 2, *middle)))
                x += width
    parts.append(s.beam("Ridge", (0, 0, 2.29), (1.26, 0.075, 0.035), "TimberDark", 0.008))
    bell = [(0.0, 1.853), (0.06, 1.848), (0.1, 1.82), (0.124, 1.765), (0.137, 1.752), (0.139, 1.735), (0.131, 1.722), (0.143, 1.63), (0.166, 1.53),
            (0.186, 1.482), (0.199, 1.474), (0.2, 1.458), (0.196, 1.446), (0.213, 1.405), (0.212, 1.39), (0.194, 1.39), (0.15, 1.53), (0.12, 1.72), (0.0, 1.8)]
    parts.append(lathe("Bell", "Bronze", bell[::-1], 22))
    yoke = spline([(-0.05, 0, 1.845), (-0.045, 0, 1.91), (0.045, 0, 1.91), (0.05, 0, 1.845)], 9)
    parts.append(sweep("Yoke", "Iron", yoke, 0.013, 6))
    parts.append(sweep("Clapper", "Iron", [(0, 0, 1.78), (0, 0, 1.6), (0.004, 0, 1.43)], 0.009, 6))
    parts.append(ball("Clapper", "Iron", (0.004, 0, 1.4), (0.036, 0.036, 0.04), 10, 7))
    pull = spline([(0.004, 0, 1.37), (0.01, 0.006, 1.2), (0.0, 0.0, 1.0)], 9)
    parts.append(s.rope("Rope", pull, 0.0125))
    parts.append(ball("Rope", "Straw", (0.0, 0.0, 0.985), (0.026, 0.026, 0.034), 8, 6))
    return parts


def thorn_fence(s: Shop) -> list[Part]:
    """A bramble hedge woven through stakes, 4.25 m long and about 1.1 m high."""
    rng, parts = s.rng, []
    for k in range(5):
        x = -CELL / 2 + k * CELL / 4
        parts.append(s.log("Stakes", (x, 0, 0.0), (x + rng.normal(0, 0.03), rng.normal(0, 0.025), 1.08 + rng.uniform(-0.06, 0.05)), 0.058, "TimberDark", 6, 0.01))
    vines = []
    for k in range(8):
        z, swing, lift = 0.14 + 0.112 * k + rng.normal(0, 0.012), rng.uniform(0.1, 0.17), rng.uniform(0.05, 0.12)
        phase, wave = k * math.pi + rng.normal(0, 0.35), rng.uniform(0.9, 1.7)
        x = np.linspace(-SPAN / 2, SPAN / 2, 16)
        turn = (x + CELL / 2) * math.pi + phase
        path = np.stack([x, swing * np.sin(turn), z + lift * np.sin(turn * wave * 0.5 + phase * 2.3)], axis=1)
        vines.append(path)
        parts.append(sweep("Vines", "Vine", path, 0.031 - 0.0015 * k, 4))
    for k in range(44):
        path = vines[k % len(vines)]
        at = rng.integers(0, len(path) - 1)
        root = path[at] + (path[at + 1] - path[at]) * rng.random()
        way = _unit(np.array([rng.normal(0, 0.55), rng.choice((-1, 1)) * rng.uniform(0.6, 1.2), rng.uniform(-0.3, 0.9)]))
        parts.append(_spike("Thorns", root, root + way * rng.uniform(0.09, 0.17), 0.019))
    for k in range(128):
        path = vines[(k * 4 + 1) % len(vines)]
        at = rng.integers(0, len(path) - 1)
        root = path[at] + (path[at + 1] - path[at]) * rng.random()
        hand = 1 if k % 2 else -1
        way = np.array([rng.normal(0, 0.9), hand * rng.uniform(0.25, 0.8), rng.uniform(0.0, 1.0)])
        middle = np.array([root[0], -hand * 0.35, root[2] - 0.35])
        parts.append(camp_leaf.card("bramble", rng, root, way, rng.uniform(0.3, 0.45), middle))
    return parts


def _spike(name, root, tip, radius) -> Part:
    """A four-sided thorn, open where it leaves the vine: 4 triangles."""
    along = _unit(tip - root)
    first = _unit(np.cross(along, UP + np.array([0.1, 0.0, 0.0])))
    second = np.cross(along, first)
    a = np.linspace(0, math.tau, 5)
    circle = np.cos(a)[:, None] * first + np.sin(a)[:, None] * second
    rows = np.stack([root + circle * radius, np.repeat(tip[None], 5, axis=0)])
    rows[0, -1] = rows[0, 0]
    uv = np.stack(np.meshgrid([0.0, 0.5], a / math.tau * 0.5, indexing="ij"), axis=-1) + root[:2]
    part = sheet(name, "Vine", rows, uv, wrap_cols=True)
    if np.einsum("ij,ij->i", part.normals[:5], circle).sum() < 0:
        part = sheet(name, "Vine", rows[:, ::-1], uv[:, ::-1], wrap_cols=True)
    return buried(part)


def flower_pot(s: Shop) -> list[Part]:
    """A terracotta pot of yellow flowers, 0.55 m wide at the rim."""
    rng = s.rng
    pot = [(0.0, 0.0), (0.175, 0.0), (0.19, 0.012), (0.232, 0.17), (0.25, 0.3), (0.25, 0.3), (0.272, 0.305), (0.277, 0.32), (0.277, 0.385), (0.268, 0.4),
           (0.248, 0.4), (0.24, 0.385), (0.236, 0.345)]
    parts = [buried(lathe("Pot", "Terracotta", pot, 24)), ring("Pot", "Terracotta", (0, 0, 0.2), 0.2375, 0.0065, 24, 4)]
    soil = lathe("Soil", "Earth", [(0.242, 0.36), (0.16, 0.378), (0, 0.392)], 16)
    parts.append(buried(replace(soil, uv=soil.verts[:, :2] / camp_maps.TILE["Earth"])))
    for k in range(15):
        a, lean = k * 2.4, rng.uniform(0.35, 1.0)
        root = np.array([math.cos(a) * 0.07, math.sin(a) * 0.07, 0.38])
        tip = np.array([math.cos(a) * (0.1 + 0.24 * lean), math.sin(a) * (0.1 + 0.24 * lean), 0.56 + 0.2 * (1 - lean) + rng.uniform(0, 0.05)])
        parts.append(_blade("Leaves", "Foliage", root, tip, 0.082, 0.05 * lean, 0.25, 6))
    for k, (x, y, z) in enumerate(((0.0, 0.03, 0.9), (0.13, 0.08, 0.82), (-0.13, 0.05, 0.84), (0.05, -0.12, 0.79), (-0.09, -0.1, 0.76))):
        stem = spline([(x * 0.25, y * 0.25, 0.38), (x * 0.5, y * 0.5, 0.6), (x, y, z)], 6)
        parts.append(sweep("Stems", "Vine", stem, 0.0065, 5))
        face = _unit(np.array([x * 1.6, y * 1.6 + 0.2, 0.8]))
        side = _unit(np.cross(face, UP + (0.01, 0, 0)))
        up = np.cross(side, face)
        for j in range(8):
            t = j / 8 * math.tau + k
            way = side * math.cos(t) + up * math.sin(t)
            parts.append(_blade("Petals", "Petal", stem[-1] + way * 0.012, stem[-1] + way * 0.074 + face * 0.014, 0.046, 0.0, 0.18, 3))
        parts.append(ball("Hearts", "Earth", stem[-1] + face * 0.006, 0.0185, 7, 4))
    return parts


def fiber_rug(s: Shop) -> list[Part]:
    """A braided rug, 1.8 x 1.3 m with short fringes, 2.6 cm at most so nobody trips."""
    rng = s.rng
    x, y = np.linspace(-0.84, 0.84, 11), np.linspace(-0.65, 0.65, 8)
    gy, gx = np.meshgrid(y, x, indexing="ij")
    edge = np.minimum(0.84 - np.abs(gx), 0.65 - np.abs(gy))
    z = 0.017 + 0.005 * np.sin(gx * 5.1 + 0.4) * np.sin(gy * 4.3) + 0.0
    z = np.where(edge < 1e-6, 0.012, z)
    top = sheet("Rug", "Rug", np.stack([gx, gy, z], axis=-1), np.stack([(gx + 0.84) / 1.68, (gy + 0.65) / 1.3], axis=-1))
    parts = [buried(top)]
    border = np.array([(-0.84, -0.65), (0.84, -0.65), (0.84, 0.65), (-0.84, 0.65)])
    for a, b in zip(border, np.roll(border, -1, axis=0)):
        t = np.linspace(0, 1, 8)[:, None]
        line = np.column_stack([a + (b - a) * t, np.full(8, 0.012)])
        parts.append(sweep("Binding", "Straw", line, 0.0115, 5))
    for side in (-1, 1):
        for yy in np.linspace(-0.62, 0.62, 34):
            way = np.array([side * rng.uniform(0.05, 0.062), rng.normal(0, 0.006), -0.007])
            root = np.array([side * 0.838, yy, 0.012])
            parts.append(_stalk("Fringe", "Straw", root, root + way * 0.5, root + way, 0.0085))
    return parts


def signpost(s: Shop) -> list[Part]:
    """The beacon site's sign: post to 1.5 m, a two-board plate 1.1 x 0.6 m centred at 1.35 m.

    ContinentSceneBuilder hangs the plate on the -Y side of the post."""
    parts = [s.beam("Post", (0, -0.0, 0.8), (0.13, 0.13, 1.6), "TimberDark", 0.016)]
    parts.append(s.rock("Footing", (0.02, 0.0, 0.03), (0.2, 0.18, 0.09), 10, 5, 7))
    parts.append(s.rock("Footing", (-0.17, 0.1, 0.03), (0.11, 0.1, 0.07), 8, 5, 6))
    for z in (1.205, 1.495):
        parts.append(s.plank("Board", (0, -0.09, z), (1.1, 0.045, 0.285), 0.009, 0.5))
    for x in (-0.42, 0.42):
        parts.append(s.beam("Battens", (x, -0.055, 1.35), (0.07, 0.03, 0.52)))
        parts += _nails([(x, -0.112, z) for z in (1.14, 1.27, 1.43, 1.56)], 0.011, (0, -1, 0))
    parts += _hip_roof(s, 1.6, 0.12, 0.07, "TimberDark")
    return parts


def berry_bush(s: Shop) -> list[Part]:
    """A leafy bush, 0.9 m high, over the two mounds the game used; ``Berries`` hide once picked."""
    rng, parts = s.rng, []
    mounds = [(np.array([0.0, 0.0, 0.4]), np.array([0.55, 0.55, 0.44])), (np.array([0.45, 0.2, 0.3]), np.array([0.36, 0.36, 0.33]))]
    for center, radii in mounds:
        # A dark inside keeps the ground from showing between the cards.
        parts.append(blob("Shade", "Shade", center - (0, 0, 0.05), radii * 0.66, 10, 6))
    golden, spots = math.pi * (3 - math.sqrt(5)), []
    for (center, radii), other, count in ((mounds[0], mounds[1], 58), (mounds[1], mounds[0], 30)):
        for k in range(count):
            z = 1 - (k + 0.5) / count * 1.55
            way = np.array([math.cos(golden * k) * math.sqrt(1 - z * z), math.sin(golden * k) * math.sqrt(1 - z * z), z])
            skin = center + way * radii
            if np.linalg.norm((skin - other[0]) / other[1]) < 0.85 or skin[2] < 0.05:
                continue
            spots.append((skin, way))
            grow = _unit(way * 0.8 + UP * 0.45 + rng.normal(0, 0.42, 3))
            size = rng.uniform(0.3, 0.42)
            parts.append(camp_leaf.card("bush", rng, center + way * radii * 0.93 - grow * size * 0.62, grow, size, center - (0, 0, 0.12)))
    for k in range(4):
        a = k * 1.7
        parts.append(sweep("Stems", "Vine", [(0.05 * math.cos(a), 0.05 * math.sin(a), 0), (0.2 * math.cos(a), 0.2 * math.sin(a), 0.2)], 0.016, 4))
    for k in rng.permutation(len(spots) - 6)[:12]:
        root, way = spots[k]
        for _ in range(3):
            parts.append(ball("Berries", "Berry", root + way * 0.05 + rng.normal(0, 0.026, 3), rng.uniform(0.027, 0.036), 6, 4))
    return parts


HOLD = 0.11   # where a worker holds a tool, above the foot of its handle


def door_leaf(s: Shop) -> list[Part]:
    """The leaf of the wooden wall's door, 1.54 x 2.36 m: boards on two ledges, hung at x = 0 and reaching to -X (Unity +X)."""
    parts = []
    edges = np.linspace(-0.03, -1.57, 5)
    for k, (x0, x1) in enumerate(zip(edges, edges[1:])):
        parts.append(s.plank("Boards", ((x0 + x1) / 2, 0, 1.2 + s.rng.normal(0, 0.003)), (x0 - x1 - 0.005, 0.044, 2.35), 0.007, 0.1))
    for z in (0.36, 2.04):
        parts.append(s.beam("Ledges", (-0.8, 0.034, z), (1.4, 0.026, 0.15), "TimberDark", 0.006))
        parts.append(_strap("Hinges", "Iron", [(-0.034, -0.0225, z), (-0.92, -0.0225, z)], 0.062, 0.007, (0, -1, 0)))
    parts.append(s.brace("Ledges", (-0.2, 0.033, 0.43), (-1.4, 0.033, 1.97), 0.13, 0.024, "TimberDark"))
    for sign, y in ((-1, -0.024), (1, 0.024)):
        a = np.linspace(0, math.tau, 8)[:-1]
        loop = np.stack([-1.38 + 0.05 * np.cos(a), np.full(7, y + sign * 0.014), 1.05 + 0.05 * np.sin(a)], axis=1)
        parts.append(sweep("Handle", "Iron", loop, 0.0085, 3, closed=True))
        parts.append(_strap("Handle", "Iron", [(-1.38, y, 1.08), (-1.38, y, 1.14)], 0.036, 0.02, (0, sign, 0)))
    return parts


def _handle(length: float, radius: float) -> list[Part]:
    """A peeled branch standing on z = 0, thicker at its foot, with a cord grip round ``HOLD`` where it is held."""
    z = np.linspace(0.011, length, 6)  # its rounded foot reaches down to zero
    path = np.stack([0.006 * np.sin(z * 9 + 0.6), 0.005 * np.sin(z * 7), z], axis=1)
    wood = sweep("Handle", "Timber", path, np.interp(z, [0, 0.05, length], [radius * 1.3, radius, radius * 0.94]), 7)
    turns = np.linspace(0, 1, 19)
    cord = np.stack([(radius + 0.004) * np.cos(turns * 3 * math.tau), (radius + 0.004) * np.sin(turns * 3 * math.tau), HOLD - 0.035 + turns * 0.07], axis=1)
    return [wood, sweep("Grip", "Straw", cord, 0.007, 4)]


def _lashing(z: float, reach: tuple[float, float], radius: float) -> list[Part]:
    """Two crossed cords that tie a head to its handle."""
    parts = []
    for sign in (-1, 1):
        a = np.linspace(0, math.tau, 13)[:-1]
        loop = np.stack([reach[0] * np.cos(a), reach[1] * np.sin(a), z + sign * 0.03 * np.sin(a)], axis=1)
        parts.append(sweep("Lashing", "Straw", loop, radius, 5, closed=True))
    return parts


def work_axe(s: Shop) -> list[Part]:
    """The stone axe a small worker fells with: edge to the front, held at ``HOLD``."""
    outline = np.array([(-0.05, -0.034), (0.03, -0.03), (0.092, -0.084), (0.112, -0.05), (0.12, -0.01), (0.116, 0.03), (0.098, 0.066),
                        (0.03, 0.032), (-0.05, 0.038), (-0.066, 0.012)])
    # Knapped: thick at the handle, thin at the edge.
    head = prism("Head", "Rock", outline, 0.05, 0.012)
    verts = head.verts.copy()
    out = int(np.argmin(np.ptp(verts, axis=0)))
    across = [k for k in range(3) if k != out]
    thin = np.interp(verts[:, across[0]], [-0.066, 0.0, 0.12], [0.8, 1.0, 0.14])
    shaped = np.stack([verts[:, out] * thin, verts[:, across[0]], verts[:, across[1]]], axis=1)
    normal = np.stack([head.normals[:, out], head.normals[:, across[0]], head.normals[:, across[1]]], axis=1)
    normal[:, 1] += 0.21 * np.abs(normal[:, 0])
    # Reading the axes in another order may mirror the shape: then the triangles turn round.
    order = np.eye(3)[[out, *across]]
    faces = head.faces if np.linalg.det(order) > 0 else head.faces[:, ::-1]
    head = replace(head, verts=shaped + [0, 0.008, 0.31], normals=_unit(normal), faces=faces)
    return [*_handle(0.365, 0.0165), head, *_lashing(0.31, (0.034, 0.04), 0.0085)]


def work_pick(s: Shop) -> list[Part]:
    """The pick a small worker digs with: a bowed stone beak tied across the handle, points to front and back."""
    y = np.linspace(-1, 1, 9)
    path = np.stack([np.zeros(9), 0.145 * y + 0.01, 0.342 - 0.06 * y ** 2], axis=1)
    beak = sweep("Head", "Rock", path, 0.031 * (1 - 0.82 * np.abs(y) ** 1.6), 6)
    return [*_handle(0.372, 0.0165), beak, *_lashing(0.336, (0.034, 0.03), 0.0085)]


def work_hammer(s: Shop) -> list[Part]:
    """The mallet a small worker builds with: a short log across the handle, its ends bound with cord."""
    head = s.log("Head", (0, -0.082, 0.315), (0, 0.082, 0.315), 0.055, "TimberDark", 10, 0.0)
    bands = [ring("Bands", "Straw", (0, y, 0.315), 0.057, 0.0085, 11, 4, np.array([0.0, 1.0, 0.0])) for y in (-0.052, 0.052)]
    return [*_handle(0.382, 0.0165), head, *bands]


def carry_log(s: Shop) -> list[Part]:
    """What a worker carries on its head: a mossy log along X with a stub of a branch, lying on z = 0."""
    log = s.log("Log", (-0.28, 0, 0.08), (0.28, 0, 0.08), 0.08, "TimberDark", 10, 0.006)
    stub = s.log("Stub", (0.1, 0.03, 0.12), (0.15, 0.075, 0.2), 0.024, "TimberDark", 6, 0.0)
    return [log, stub, _moss(s, "Moss", (-0.09, 0.0, 0.148), (0.11, 0.055, 0.022)), _blade("Leaves", "Foliage", (0.148, 0.073, 0.195), (0.2, 0.1, 0.27), 0.06, 0.02, 0.2, 4)]


PIECES = {name: globals()[name] for name in ("straw_nest", "big_chest", "campfire", "workbench", "wood_chair", "wood_table", "lantern",
                                             "clear_lantern", "glow_lantern", "alarm_bell", "thorn_fence", "flower_pot", "fiber_rug",
                                             "signpost", "berry_bush", "work_axe", "work_pick", "work_hammer", "carry_log", "door_leaf")}


def build(name: str, seed: int = 1225, rows=None) -> list[Part]:
    return PIECES[name](Shop(seed + list(PIECES).index(name), rows or ROWS))
