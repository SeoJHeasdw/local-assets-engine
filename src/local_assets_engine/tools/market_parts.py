"""Assemblies that several market kit pieces share: lanterns, tassels, seals, studs and tiled roofs."""
from __future__ import annotations

import math

import numpy as np

from .craft_shapes import Part, ball, buried, crescent, lathe, ring, rot, sheet, spline, sweep
from .craft_maps import TILE

# (radius, share of the height) of the plain market lantern.
LANTERN = ((0.165, 0.03125), (0.235, 0.109375), (0.3, 0.28125), (0.315, 0.53125), (0.272, 0.8125), (0.165, 0.984375))


def tassel(top, length, role, bead="Brass") -> list[Part]:
    """A bead, a bound head and a fluted skirt hanging from ``top``."""
    x, y, z = top
    neck, skirt = z - length * 0.22, z - length
    flutes = lambda theta, k: 1 + (0.26 if k else 0.05) * np.cos(theta * 6)
    profile = [(0.018, neck + 0.004), (0.026, neck - length * 0.12), (0.030, neck - length * 0.45), (0.036, skirt), (0.036, skirt),
               (0.0, skirt + length * 0.08)][::-1]
    body = buried(lathe("Tassel", role, profile, 24, lambda theta, k: flutes(theta, len(profile) - 1 - k)))
    return [body.moved((x, y, 0)), ball("Tassel head", role, (x, y, neck + 0.012), (0.024, 0.024, 0.022), 8, 5),
            ball("Tassel bead", bead, (x, y, z - 0.004), 0.017, 8, 5)]


def moon_seal(name, center, radius, height, surface=None, role="Brass", back=False) -> Part:
    """A raised crescent at ``center`` facing +Y (or -Y for ``back``), lying on ``surface(x, z) -> y`` when given."""
    x0, y0, z0 = center
    if back:
        return crescent(name, role, radius, height, lambda x, z: 0 * x).turned(rot("z", 180)).moved(center)
    lie = (lambda x, z: 0 * x + y0) if surface is None else (lambda x, z: surface(x + x0, z + z0) + y0)
    return crescent(name, role, radius, height, lie).moved((x0, 0, z0))


def studs(name, points, radius, normal=(0, 1, 0), role="Brass", height=0.5) -> list[Part]:
    """Domed nail heads facing ``normal`` (an axis direction)."""
    n = np.asarray(normal, dtype=float)
    dome = buried(lathe(name, role, [(radius, 0.0), (radius * 0.72, radius * height * 0.75), (0.0, radius * height)], 8, planar=True))
    turn = {(0, 0, 1): np.eye(3), (0, 0, -1): rot("x", 180), (0, 1, 0): rot("x", -90), (0, -1, 0): rot("x", 90),
            (1, 0, 0): rot("y", 90), (-1, 0, 0): rot("y", -90)}[tuple(int(round(v)) for v in n)]
    return [dome.turned(turn).moved(p) for p in points]


def lantern_outline(outline=LANTERN, z=0.31, h=0.64) -> np.ndarray:
    return spline([(r, z + s * h) for r, s in outline], 11)


def paper_lantern(outline=LANTERN, z=0.31, h=0.64, ribs=12, rib="OakLight", cap_role="OakDark", rim=0.212, tail="Coral",
                  hoops=(3, 7), steps=3, pull=0.035, shape=None, handle=True) -> list[Part]:
    """A paper lantern standing over the origin: paper, ribs, turned caps, a bail handle and a tassel.

    ``rim`` is the radius of the caps, ``steps`` the paper's columns between two ribs and ``shape`` bends paper, ribs
    and hoops alike.
    """
    outline = lantern_outline(outline, z, h)
    bend = shape or (lambda p: p)
    # Paper is stretched between the ribs, so it draws in by a few millimetres halfway.
    drawn = lambda theta, k: 1 - pull * (1 - np.cos(theta * ribs)) / 2
    paper = lathe("Light", "Paper", outline, ribs * steps, drawn)
    if shape:
        grid = bend(paper.verts).reshape(len(outline), ribs * steps + 1, 3)
        paper = sheet("Light", "Paper", grid, paper.uv, wrap_cols=True)
    parts = [buried(paper)]
    # Ribs follow the paper's own rows, so the paper never cuts across them; they start and end inside the caps.
    for i in range(ribs):
        a = i * math.tau / ribs
        line = np.stack([outline[:, 0] * math.cos(a), outline[:, 0] * math.sin(a), outline[:, 1]], axis=1)
        parts.append(sweep("Bamboo rib", rib, bend(line), 0.0105, 4, hint=(-math.sin(a), math.cos(a), 0.0)))
    for k in hoops:
        a = np.arange(ribs * steps) / (ribs * steps) * math.tau
        r = (outline[k, 0] + 0.001) * drawn(a, k) if shape else outline[k, 0] + 0.001
        if shape:
            path = np.stack([r * np.cos(a), r * np.sin(a), 0 * a + outline[k, 1]], axis=1)
            parts.append(sweep("Hoop", rib, bend(path), 0.0055, 4, closed=True))
        else:
            parts.append(ring("Hoop", rib, (0, 0, outline[k, 1]), r, 0.0055, ribs * steps, 4))
    s = rim / 0.212
    cap = [(0.0, 0.0), (0.12, 0.0), (0.12, 0.0), (0.19, 0.012), (0.212, 0.03), (0.212, 0.03), (0.206, 0.052), (0.15, 0.062), (0.0, 0.07)]
    for name, base, flip in (("Lantern cap", z + h - 0.03, False), ("Lantern base", z + 0.035, True)):
        profile = [(r * s, base - zz) for r, zz in cap][::-1] if flip else [(r * s, base + zz) for r, zz in cap]
        parts.append(lathe(name, cap_role, profile, 24))
        parts.append(ring("Cap bead", "Brass", (0, 0, base + (-0.03 if flip else 0.03)), rim, 0.011, 24, 5))
    if handle:
        parts += bail(z + h + 0.045)
    return parts + (tassel((0, 0, z - 0.03), 0.19, tail) if tail else [])


def bail(top) -> list[Part]:
    """A carrying handle in two brass lugs."""
    line = spline([(0.125, 0, top), (0.122, 0, top + 0.09), (0.085, 0, top + 0.175), (0, 0, top + 0.21),
                   (-0.085, 0, top + 0.175), (-0.122, 0, top + 0.09), (-0.125, 0, top)], 21)
    return [sweep("Carry handle", "Brass", line, 0.0115, 8, hint=(0.0, 1.0, 0.0)),
            *[ball("Handle lug", "Brass", (s * 0.125, 0, top - 0.004), (0.026, 0.026, 0.02), 8, 5) for s in (-1, 1)]]


def bell(name, role, top, radius, height, segments=16) -> Part:
    """An open bell hanging from ``top``, with its inside."""
    r, h = radius, height
    profile = [(0.0, -0.12 * h), (0.5 * r, -0.2 * h), (0.74 * r, -0.6 * h), (0.9 * r, -h), (0.9 * r, -h), (r, -h), (r, -0.93 * h), (0.86 * r, -0.72 * h),
               (0.74 * r, -0.36 * h), (0.52 * r, -0.1 * h), (0.24 * r, 0.0), (0.0, 0.0)]
    # The inside runs down first and the outside back up, so the surface closes over the lip.
    return lathe(name, role, profile, segments).moved(top)


def tiled_roof(name, role, x0, x1, depth, ridge, eave, pitch=0.35, bump=0.05, rows=4, y=0.0) -> list[Part]:
    """Two slopes of round roof tiles along X; ``ridge(x)`` and ``eave(x)`` are heights, ``depth`` the run of one slope."""
    count = max(1, round((x1 - x0) / pitch))
    at = np.array([0.0, 0.2, 0.27, 0.37, 0.5, 0.63, 0.73, 0.8])
    lift = np.array([0.0, 0.0, 0.55, 0.88, 1.0, 0.88, 0.55, 0.0]) * bump
    x = np.concatenate([(np.arange(count)[:, None] + at).ravel(), [count]]) / count * (x1 - x0) + x0
    bumps = np.append(np.tile(lift, count), 0.0)
    v = np.linspace(0, 1, rows + 1)[:, None]
    drop = v ** 0.8  # steeper under the ridge, flatter toward the eave
    z = ridge(x) + (eave(x) - ridge(x)) * drop + bumps
    tu, tv = TILE[role]
    parts = []
    for s in (1, -1):
        points = np.stack(np.broadcast_arrays(x, y + s * depth * v, z), axis=-1)
        uv = np.stack(np.broadcast_arrays(x / tu, depth * 1.05 * v / tv), axis=-1)
        order = slice(None) if s == 1 else slice(None, None, -1)
        parts.append(buried(sheet(name, role, points[order], uv[order])))
        # The tiles' own thickness closes the wave along the eave, and round end tiles close its crests.
        lip = np.stack(np.broadcast_arrays(x, y + s * (depth - 0.002), np.stack([eave(x) - 0.075, eave(x) + bumps])), axis=-1)
        lip_uv = np.stack(np.broadcast_arrays(x / tu, np.array([[0.0], [0.1 / tv]])), axis=-1)
        order = slice(None, None, -1) if s == 1 else slice(None)
        parts.append(buried(sheet(name, role, lip[order], lip_uv[order])))
        disc = buried(lathe("Roof end tile", role, [(bump * 1.18, 0.0), (bump * 1.18, 0.022), (bump * 0.8, 0.03), (0.0, 0.022)], 8, planar=True)).turned(rot("x", -90 * s))
        for k in range(count):
            cx = x0 + (k + 0.5) / count * (x1 - x0)
            parts.append(disc.moved((cx, y + s * (depth - 0.004), float(eave(np.array(cx))) + bump * 0.12)))
    return parts
