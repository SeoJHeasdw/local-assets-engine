"""Shape builders for the market kit: parts with explicit normals and UVs, as plain numpy.

Blender axes in metres. UVs are laid out in ``craft_maps.TILE`` metres, so a game can share one material per role.
Nothing here needs Blender; ``market_build`` turns the parts into objects.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .craft_maps import THREADS, TILE

UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Part:
    name: str
    role: str
    verts: np.ndarray    # (n, 3)
    faces: np.ndarray    # (m, 3) counter-clockwise seen from outside
    normals: np.ndarray  # (n, 3)
    uv: np.ndarray       # (n, 2) in repeats of the role's maps
    open: bool = False   # has an edge that ends inside another part
    pivot: tuple | None = None   # a node of its own that turns about this point; None: merged with its namesakes
    parent: tuple | None = None  # (name, pivot) of the node this one follows

    def moved(self, offset) -> "Part":
        return replace(self, verts=self.verts + np.asarray(offset))

    def turned(self, matrix, about=(0.0, 0.0, 0.0)) -> "Part":
        m, c = np.asarray(matrix, dtype=float), np.asarray(about, dtype=float)
        return replace(self, verts=(self.verts - c) @ m.T + c, normals=self.normals @ m.T)


def merge(name: str, parts: list[Part]) -> Part:
    """One part from several of the same role."""
    offsets = np.cumsum([0] + [len(p.verts) for p in parts[:-1]])
    return Part(name, parts[0].role, np.concatenate([p.verts for p in parts]),
                np.concatenate([p.faces + o for p, o in zip(parts, offsets)]),
                np.concatenate([p.normals for p in parts]), np.concatenate([p.uv for p in parts]), any(p.open for p in parts),
                parts[0].pivot, parts[0].parent)


def buried(part: Part) -> Part:
    """Mark a part whose open edge ends inside another part."""
    return replace(part, open=True)


def jointed(part: Part, pivot, parent: tuple | None = None) -> Part:
    """Give the part its own node, for the pieces a game animates."""
    return replace(part, pivot=tuple(float(v) for v in pivot), parent=parent)


def rot(axis: str, degrees: float) -> np.ndarray:
    """Right-handed turn about a Blender axis."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def spline(points, count: int) -> np.ndarray:
    """``count`` points along a centripetal-free Catmull-Rom curve through ``points``, evenly spaced by length."""
    p = np.asarray(points, dtype=float)
    p = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    t = np.linspace(0, 1, 24, endpoint=False)[:, None]
    dense = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
             for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    dense = np.concatenate([*dense, p[-2:-1]])
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    want = np.linspace(0, along[-1], count)
    return np.stack([np.interp(want, along, dense[:, k]) for k in range(dense.shape[1])], axis=1)


def sheet(name, role, points, uv, wrap_cols=False, wrap_rows=False) -> Part:
    """A rows × columns grid. Its outside is (next column) × (next row)."""
    points = np.asarray(points, dtype=float)
    rows, cols = points.shape[:2]
    verts = points.reshape(-1, 3)
    index = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    faces = np.stack([np.stack([a, b, d], -1), np.stack([a, d, c], -1)], axis=2).reshape(-1, 3)
    cross = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    solid = np.linalg.norm(cross, axis=1) > 1e-10
    faces, cross = faces[solid], cross[solid]
    normals = np.zeros_like(verts)
    for k in range(3):
        np.add.at(normals, faces[:, k], cross)
    grid = normals.reshape(rows, cols, 3)
    if wrap_cols:
        grid[:, 0] = grid[:, -1] = grid[:, 0] + grid[:, -1]
    if wrap_rows:
        grid[0] = grid[-1] = grid[0] + grid[-1]
    # A row pulled together into one point (a pole, a rounded tube end) has one normal.
    for r in range(rows):
        if np.ptp(points[r], axis=0).max() < 1e-9:
            grid[r] = grid[r].sum(axis=0)
    return Part(name, role, verts, faces, _unit(grid.reshape(-1, 3)), np.asarray(uv, dtype=float).reshape(-1, 2))


def _around(length: float, tile: float) -> int:
    return max(1, round(length / tile))


def _wind(theta, girth: float, tile: float) -> np.ndarray:
    """U round a closed turn: whole repeats, or there and back again where the girth is shorter than one repeat."""
    if girth >= tile:
        return theta / math.tau * _around(girth, tile)
    return (1 - np.abs(theta / math.pi - 1)) * girth / tile / 2


def lathe(name, role, profile, segments: int, radius=None, planar=False) -> Part:
    """Turn a (radius, z) profile, bottom to top outside. A repeated point makes a crease.

    ``radius(theta, k)`` may scale row ``k`` around the turn (gathers, pillows between ribs). ``planar`` projects the
    maps straight down, for coins and other discs.
    """
    profile = np.asarray(profile, dtype=float)
    theta = np.linspace(0, math.tau, segments + 1)
    r = np.repeat(profile[:, :1], segments + 1, axis=1)
    if radius is not None:
        r = r * np.stack([radius(theta, k) for k in range(len(profile))])
    points = np.stack([r * np.cos(theta), r * np.sin(theta), np.repeat(profile[:, 1:], segments + 1, axis=1)], axis=-1)
    points[:, -1] = points[:, 0]
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))])
    tu, tv = TILE[role]
    around = _wind(theta, math.tau * profile[:, 0].max(), tu)
    uv = points[..., :2] / (tu, tv) if planar else np.stack(np.broadcast_arrays(around, (length / tv)[:, None]), axis=-1)
    return sheet(name, role, points, uv, wrap_cols=True)


def sweep(name, role, path, radius, sides: int = 6, closed=False, hint=UP, flat=1.0, twist=False) -> Part:
    """A round (or flattened: ``flat`` scales it along the frame normal) tube along ``path`` with rounded ends.

    ``hint`` is the frame normal at the start, or one normal per point for a strap that has to lie on a surface.
    ``twist`` winds the threads of a woven role round the tube, in whole weave repeats so the seam stays closed.
    """
    path = np.asarray(path, dtype=float)
    radius = np.broadcast_to(np.asarray(radius, dtype=float), len(path)).copy()
    if closed:
        path, radius = np.concatenate([path, path[:1]]), np.append(radius, radius[0])
        tangent = _unit(np.roll(path[:-1], -1, axis=0) - np.roll(path[:-1], 1, axis=0))
        tangent = np.concatenate([tangent, tangent[:1]])
    else:
        tangent = _unit(np.gradient(path, axis=0))
    normal = np.empty_like(path)
    hint = np.asarray(hint, dtype=float)
    n = hint
    for k, t in enumerate(tangent):
        n = hint[k] if hint.ndim == 2 else n
        n = n - t * (n @ t)
        if np.linalg.norm(n) < 1e-6:
            n = np.cross(t, [1.0, 0.0, 0.0] if abs(t[0]) < 0.9 else [0.0, 1.0, 0.0])
        normal[k] = n = _unit(n)
    if closed:
        # A bent loop comes back with its frame turned; spread that turn over the loop so the seam meets.
        gap = math.atan2(np.cross(normal[-1], normal[0]) @ tangent[0], normal[-1] @ normal[0])
        turn = gap * np.linspace(0, 1, len(path))[:, None]
        normal = normal * np.cos(turn) + np.cross(tangent, normal) * np.sin(turn)
    side = np.cross(tangent, normal)
    a = np.linspace(0, math.tau, sides + 1)
    ring = (np.cos(a)[None, :, None] * normal[:, None] * flat + np.sin(a)[None, :, None] * side[:, None])
    points = path[:, None] + ring * radius[:, None, None]
    points[:, -1] = points[:, 0]
    if closed:
        points[-1] = points[0]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    if not closed:
        ends = [np.repeat((path[k] + s * tangent[k] * radius[k] * 0.5)[None], sides + 1, axis=0) for k, s in ((0, -1), (-1, 1))]
        points = np.concatenate([ends[0][None], points, ends[1][None]])
        along = np.concatenate([[along[0] - radius[0]], along, [along[-1] + radius[-1]]])
    tu, tv = TILE[role]
    u = along / tu if not closed else along / along[-1] * _around(along[-1], tu)
    girth = max(math.tau * radius.max() / tv, 0.05)
    u = np.repeat(u[:, None], sides + 1, axis=1)
    if twist:
        repeat = 2 / THREADS
        girth = max(round(girth / repeat), 1) * repeat
        u = u + a / math.tau * round(girth * 0.5 / repeat) * repeat
    uv = np.stack(np.broadcast_arrays(u, a / math.tau * girth), axis=-1)
    return sheet(name, role, points, uv, wrap_cols=True, wrap_rows=closed)


def ring(name, role, center, radius, wire, segments=28, sides=5, axis=UP) -> Part:
    axis = np.asarray(axis, dtype=float)
    first = _unit(np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[1]) < 0.9 else [1.0, 0.0, 0.0]))
    second = np.cross(axis, first)
    a = np.arange(segments) / segments * math.tau
    path = np.asarray(center) + radius * (np.cos(a)[:, None] * first + np.sin(a)[:, None] * second)
    return sweep(name, role, path, wire, sides, closed=True, hint=axis)


def ball(name, role, center, radii, segments=12, rings=7) -> Part:
    a = np.linspace(-math.pi / 2, math.pi / 2, rings)
    part = lathe(name, role, np.stack([np.cos(a).round(12), np.sin(a)], axis=1), segments)
    radii = np.broadcast_to(np.asarray(radii, dtype=float), 3)
    tu, tv = TILE[role]
    around = _wind(np.linspace(0, math.tau, segments + 1), math.pi * (radii[0] + radii[1]), tu)
    uv = np.stack(np.broadcast_arrays(around, ((a + math.pi / 2) * radii.mean() / tv)[:, None]), axis=-1).reshape(-1, 2)
    return replace(part, uv=uv, verts=part.verts * radii + np.asarray(center), normals=_unit(part.normals / radii))


def board(name, role, center, size, rng, chamfer=0.012, grain=None) -> Part:
    """A squared timber: 44 triangles, chamfers shaded as rounded edges, grain along its longest side."""
    size = np.asarray(size, dtype=float)
    half = size / 2
    chamfer = min(chamfer, size.min() * 0.3)
    grain = int(np.argmax(size)) if grain is None else grain
    tu, tv = TILE[role]
    shift = rng.random(2)
    verts, normals, uvs, faces = [], [], [], []

    def project(p, axis):
        """Flat projection of points on the face across ``axis``; U follows the grain where the face has it."""
        others = [k for k in range(3) if k != axis]
        u, v = (grain, next(k for k in others if k != grain)) if axis != grain else others
        # Each side of the timber shows another strip of the log.
        return np.stack([p[:, u] / tu + shift[0], p[:, v] / tv + shift[1] + axis * 0.37], axis=1)

    def corner(axis, signs):
        """The corner of the face across ``axis`` next to the box corner ``signs``."""
        p = signs * (half - chamfer)
        p[axis] = signs[axis] * half[axis]
        return p

    def add(points, owners, signs, axis):
        points, outward = np.array(points), np.mean([np.eye(3)[o] * signs[o] for o in owners], axis=0)
        n = np.array([np.eye(3)[o] * signs[o] for o in owners])
        if np.cross(points[1] - points[0], points[2] - points[0]) @ outward < 0:
            points, n = points[::-1], n[::-1]
        base = sum(map(len, verts))
        verts.append(points), normals.append(n), uvs.append(project(points, axis))
        faces.extend([base, base + k, base + k + 1] for k in range(1, len(points) - 1))

    for axis in range(3):
        p, q = [k for k in range(3) if k != axis]
        for s in (-1.0, 1.0):
            quad = []
            for sp, sq in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                signs = np.empty(3)
                signs[[axis, p, q]] = s, sp, sq
                quad.append(corner(axis, signs))
            add(quad, [axis] * 4, signs, axis)
    for along in range(3):
        p, q = [k for k in range(3) if k != along]
        for sp in (-1.0, 1.0):
            for sq in (-1.0, 1.0):
                signs = np.empty((2, 3))
                signs[:, [p, q]] = sp, sq
                signs[:, along] = -1, 1
                add([corner(p, signs[0].copy()), corner(p, signs[1].copy()), corner(q, signs[1].copy()), corner(q, signs[0].copy())],
                    [p, p, q, q], signs[0], p)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                signs = np.array([sx, sy, sz])
                add([corner(k, signs.copy()) for k in range(3)], [0, 1, 2], signs, 0)
    return Part(name, role, np.concatenate(verts) + np.asarray(center), np.array(faces),
                np.concatenate(normals), np.concatenate(uvs))


def strut(name, role, start, end, width, thick, rng, chamfer=0.01) -> Part:
    """A board from ``start`` to ``end`` in the plane of the two points and the vertical."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    along = _unit(end - start)
    across = _unit(np.cross(UP, along))
    frame = np.stack([along, across, np.cross(along, across)], axis=1)
    part = board(name, role, (0, 0, 0), (np.linalg.norm(end - start), thick, width), rng, chamfer, grain=0)
    return part.turned(frame).moved((start + end) / 2)


def cloth(name, role, points, uv, thickness=0.008) -> Part:
    """A grid of cloth with both faces and a closed hem."""
    points, uv = np.asarray(points, dtype=float), np.asarray(uv, dtype=float)
    front = sheet(name, role, points, uv)
    offset = front.normals.reshape(points.shape) * thickness / 2
    top, under = points + offset, points - offset
    parts = [sheet(name, role, top, uv), sheet(name, role, under[:, ::-1], uv[:, ::-1])]
    border = [(slice(None), 0), (-1, slice(None)), (slice(None, None, -1), -1), (0, slice(None, None, -1))]
    for at in border:
        parts.append(sheet(name, role, np.stack([top[at], under[at]], axis=0), np.stack([uv[at], uv[at]], axis=0)))
    return merge(name, parts)


def crescent(name, role, radius, height, surface, samples=13, sides=6) -> Part:
    """A raised crescent lying on ``surface(x, z) -> y``; its tips point to +X and its outside to +Y."""
    t = np.linspace(0, 1, samples)
    a = math.radians(48) + t * math.radians(264)
    x, z = 0.76 * radius * np.cos(a), 0.76 * radius * np.sin(a)
    path = np.stack([x, surface(x, z), z], axis=1)
    width = radius * 0.24 * np.sin(np.pi * np.clip(t, 0.04, 0.96)) ** 0.7
    return sweep(name, role, path, width, sides, hint=(0.0, 1.0, 0.0), flat=height / width.max())


def blob(name, role, center, radii, segments=20, rings=12, power=(1.0, 1.0), shape=None) -> Part:
    """A closed rounded body: an ellipsoid, boxier as ``power`` (upright, around) drops below 1, then bent by ``shape``.

    ``shape`` maps points relative to the centre and must depend on the position alone, so the seam stays shut.
    """
    bend = lambda v, p: np.sign(v) * np.abs(v) ** p
    phi, theta = np.linspace(-math.pi / 2, math.pi / 2, rings), np.linspace(0, math.tau, segments + 1)
    around = bend(np.cos(phi).round(12), power[0])[:, None]
    unit = np.stack(np.broadcast_arrays(around * bend(np.cos(theta).round(12), power[1]), around * bend(np.sin(theta).round(12), power[1]),
                                        bend(np.sin(phi).round(12), power[0])[:, None]), axis=-1)
    points = unit * np.broadcast_to(np.asarray(radii, dtype=float), 3)
    if shape is not None:
        points = shape(points)
    points[:, -1] = points[:, 0]
    girth = np.linalg.norm(np.diff(points[rings // 2], axis=0), axis=1).sum()
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points[:, 0], axis=0), axis=1))])
    tu, tv = TILE[role]
    uv = np.stack(np.broadcast_arrays(_wind(theta, girth, tu), (along / tv)[:, None]), axis=-1)
    return sheet(name, role, points + np.asarray(center), uv, wrap_cols=True)


def patch(name, role, center, radii, surface, dome=0.0, sink=0.004, rings=4, around=20, outline=None) -> Part:
    """A soft raised spot lying on ``surface(x, z) -> y`` and facing +Y.

    It stays level and drops steeply into the surface at its rim, so the line where the two meet stays clean.
    """
    theta, r = np.linspace(0, math.tau, around + 1), (1 - np.linspace(1, 0, rings + 1) ** 2)[:, None]
    reach = np.ones_like(theta) if outline is None else outline(theta)
    x = center[0] + radii[0] * r * reach * np.cos(theta)
    z = center[1] + radii[1] * r * reach * np.sin(theta)
    points = np.stack([x, surface(x, z) - sink + (dome + sink) * (1 - r ** 6), z], axis=-1)
    points[:, -1] = points[:, 0]
    tu, tv = TILE[role]
    return buried(sheet(name, role, points, np.stack([x / tu, z / tv], axis=-1), wrap_cols=True))


def relief(name, role, width, height, lift, rng, chamfer=0.012, grain="z", steps=1) -> Part:
    """The visible face of a board or stone set in a wall: X × Z about the origin, standing ``lift`` out to +Y.

    The face is shaded flat up to its chamfer, so few triangles still read as a squared edge.
    """
    chamfer = min(chamfer, min(width, height) * 0.3)
    line = lambda size: np.concatenate([[-size / 2], np.linspace(-size / 2 + chamfer, size / 2 - chamfer, steps + 1), [size / 2]])
    x, z = np.meshgrid(line(width), line(height), indexing="ij")
    y = np.full_like(x, lift)
    y[[0, -1]] = y[:, [0, -1]] = 0.0
    tu, tv = TILE[role]
    uv = np.stack([z / tu, x / tv] if grain == "z" else [x / tu, z / tv], axis=-1) + rng.random(2)
    part = sheet(name, role, np.stack([x, y, z], axis=-1), uv)
    part.normals[(y > 0).ravel()] = (0.0, 1.0, 0.0)
    return buried(part)


def prism(name, role, outline, depth, chamfer=0.004) -> Part:
    """A plate cut to a star-shaped (x, z) ``outline`` (counter-clockwise), ``depth`` thick about y = 0."""
    p = np.asarray(outline, dtype=float)
    core = (p.max(axis=0) + p.min(axis=0)) / 2
    # A corner sharper than 35 degrees is a crease: its point is doubled, and the seam moves to the middle of an edge.
    ahead = _unit(np.roll(p, -1, axis=0) - p)
    sharp = np.einsum("ij,ij->i", ahead, np.roll(ahead, 1, axis=0)) < math.cos(math.radians(35))
    p = np.repeat(np.roll(p, -1, axis=0), np.where(np.roll(sharp, -1), 2, 1), axis=0)
    p = np.concatenate([(p[:1] + p[-1:]) / 2, p, (p[:1] + p[-1:]) / 2])
    inner = core + (p - core) * (1 - chamfer / np.maximum(np.linalg.norm(p - core, axis=1, keepdims=True), chamfer * 2))
    at = lambda q, y: np.column_stack([q[:, 0], np.full(len(q), y), q[:, 1]])
    d = depth / 2
    middle = np.repeat(core[None], len(p), axis=0)
    rows = [at(middle, d), at(inner, d), at(inner, d), at(p, d - chamfer), at(p, chamfer - d), at(inner, -d), at(inner, -d), at(middle, -d)]
    tu, tv = TILE[role]
    edge = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    flat = lambda q: np.column_stack([q[:, 0] / tu, q[:, 1] / tv])
    side = lambda v: np.column_stack([edge / tu, np.full(len(p), v / tv)])
    uv = [flat(middle), flat(inner), side(0), side(chamfer), side(depth), side(depth + chamfer), flat(inner), flat(middle)]
    return sheet(name, role, np.array(rows), np.array(uv), wrap_cols=True)


def drape(name, role, half, corner, z, fall, count=96, bulge=None, ripples=20, rings=4) -> Part:
    """Cloth laid over a box of half size ``half``: its top swells by ``bulge(x, y)`` and its hem hangs ``fall`` in ripples."""
    half = np.asarray(half, dtype=float)
    outline = []
    for cx, cy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for a in np.radians(np.linspace(start, start + 90, 5)):
            outline.append((np.array([cx, cy]) * (half - corner), np.array([math.cos(a), math.sin(a)])))
    path = np.array([c + corner * n for c, n in outline] + [outline[0][0] + corner * outline[0][1]])
    normals = np.array([n for _, n in outline] + [outline[0][1]])
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    at = np.unique(np.concatenate([np.linspace(0, length[-1], count + 1), length]).round(6))
    edge = np.stack([np.interp(at, length, path[:, k]) for k in range(2)], axis=1)
    normal = _unit(np.stack([np.interp(at, length, normals[:, k]) for k in range(2)], axis=1))
    wave = np.sin(at / length[-1] * math.tau * ripples)[:, None]
    tu, tv = TILE[role]
    rows, uv = [], []
    for s in np.linspace(0, 1, rings + 1):
        q = (edge - normal * 0.012) * s
        rows.append(np.column_stack([q, z + (bulge(q[:, 0], q[:, 1]) * (1 - s ** 4) if bulge else 0 * at)]))
        uv.append(np.column_stack([q[:, 0] / tu, q[:, 1] / tv]))
    down = np.array([0.0, 0.35, 0.7, 1.0])
    skirt = [np.column_stack([edge + normal * (0.002 + 0.012 * d * (1 + wave)), z - 0.012 - (fall - 0.012) * d * (1 + 0.1 * wave[:, 0])])
             for d in down]
    hang = [np.column_stack([at / length[-1] * _around(length[-1], tu), np.full(len(at), -(fall * d) / tv)]) for d in down]
    crown = sheet(name, role, np.array(rows)[::-1], np.array(uv)[::-1], wrap_cols=True)
    side = sheet(name, role, np.array([rows[-1], *skirt])[::-1], np.array([hang[0] + (0, 0.015 / tv), *hang])[::-1], wrap_cols=True)
    back = [row - np.column_stack([normal * 0.006, 0 * at]) for row in skirt]
    inner = sheet(name, role, np.array([*back, skirt[-1]]), np.array([*hang, hang[-1]]), wrap_cols=True)
    return buried(merge(name, [crown, side, inner]))


def leaf(name, role, base, tip, width, droop=0.0, fold=0.25, rows=6) -> Part:
    """A pointed leaf with both faces from ``base`` to ``tip``; its middle sinks by ``droop``. Uses one repeat of the leaf map."""
    base, tip = np.asarray(base, dtype=float), np.asarray(tip, dtype=float)
    along = tip - base
    side = np.cross(along, UP)
    side = _unit(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0])
    up = _unit(np.cross(side, along))
    t = np.linspace(0, 1, rows)[:, None]
    half = width / 2 * np.sin(np.pi * np.clip(t, 0.03, 0.985) ** 0.8)
    middle = base + along * t - UP * droop * 4 * t * (1 - t) * -1 - UP * droop * 2 * t ** 2
    edge = lambda s: middle + s * side * half + up * half * fold
    points = np.stack([edge(-1), middle, edge(1)], axis=1)
    uv = np.stack(np.broadcast_arrays(t, np.array([0.0, 0.5, 1.0])), axis=-1)
    return cloth(name, role, points, uv, 0.003)


def coil(name, role, path, radius, strand, turns, strands=2, sides=4, closed=False) -> list[Part]:
    """A rope: ``strands`` tubes winding round ``path``."""
    path = np.asarray(path, dtype=float)
    ring_path = np.concatenate([path, path[:1]]) if closed else path
    tangent = _unit(np.gradient(ring_path, axis=0))
    if closed:
        tangent[0] = tangent[-1] = _unit(ring_path[1] - ring_path[-2])
    first = _unit(np.cross(tangent, UP + np.array([1e-3, 2e-3, 0.0])))
    second = np.cross(tangent, first)
    t = np.linspace(0, 1, len(ring_path))[:, None]
    parts = []
    for k in range(strands):
        a = math.tau * (turns * t + k / strands)
        line = ring_path + radius * (np.cos(a) * first + np.sin(a) * second)
        parts.append(sweep(name, role, line[:-1] if closed else line, strand, sides, closed=closed))
    return parts
