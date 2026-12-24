"""Second-pass shapes of the market kit's animated figures and the clothes the courier can wear.

A game moves the named parts of a figure one by one, so each keeps its own node, its own pivot and no rest rotation.
Parts that belong to a moving one (inner ear, sole, bag flap) are its children and follow it.
"""
from __future__ import annotations

import math

import numpy as np

from .craft_maps import TILE
from .craft_shapes import (Part, _around, ball, blob, board, buried, cloth, jointed, lathe, patch, ring, rot, sheet, spline, sweep)
from .market_parts import moon_seal, tassel

SKULL_AT, SKULL = np.array([0.0, 0.015, 1.27]), np.array([0.425, 0.36, 0.36])
TRUNK_AT, TRUNK = np.array([0.0, 0.0, 0.72]), np.array([0.45, 0.35, 0.55])
EYE, EYE_X, EYE_Z = (0.061, 0.036, 0.084), 0.15, 1.315


# ---------------------------------------------------------------- the two big bodies and what lies on them

def _jowl(z):
    return 1 + 0.035 * np.exp(-((z + 0.12) / 0.15) ** 2)


def _girth(z):
    """A pear: full at the hips, slimmer under the scarf."""
    return 1 + 0.055 * np.exp(-((z + 0.2) / 0.22) ** 2) - 0.09 * np.clip(z / 0.55, 0, 1) ** 2


def _face(x, z):
    """Front of the head at (x, z)."""
    z = np.asarray(z) - SKULL_AT[2]
    return SKULL_AT[1] + SKULL[1] * np.sqrt(np.maximum(1 - (np.asarray(x) / _jowl(z) / SKULL[0]) ** 2 - (z / SKULL[2]) ** 2, 1e-3))


def _belly(x, z):
    """Front of the body at (x, z)."""
    z = np.asarray(z) - TRUNK_AT[2]
    wide = _girth(z)
    return TRUNK[1] * wide * np.sqrt(np.maximum(1 - (np.asarray(x) / wide / TRUNK[0]) ** 2 - (z / TRUNK[2]) ** 2, 1e-3))


def _hug(points, lift):
    """Move points sideways onto the body, ``lift`` above its fur."""
    p = np.array(points, dtype=float)
    z = p[:, 2] - TRUNK_AT[2]
    size = _girth(z) * np.sqrt(np.maximum(1 - (z / TRUNK[2]) ** 2, 1e-3)) / np.hypot(p[:, 0] / TRUNK[0], p[:, 1] / TRUNK[1])
    flat = p[:, :2] * size[:, None]
    p[:, :2] = flat + lift * flat / np.linalg.norm(flat, axis=1, keepdims=True)
    return p


def _strap(name, role, points, lift, radius, flat, sides=8) -> Part:
    """A flat strap lying on the body along ``points``."""
    path = _hug(points, lift)
    out = path * (1 / TRUNK[0] ** 2, 1 / TRUNK[1] ** 2, 0)
    out[:, 2] = (path[:, 2] - TRUNK_AT[2]) / TRUNK[2] ** 2
    return sweep(name, role, path, radius, sides, hint=out, flat=flat)


def _trunk(fur) -> list[Part]:
    pear = lambda p: p * np.stack([_girth(p[..., 2]), _girth(p[..., 2]), np.ones_like(p[..., 2])], axis=-1)
    head = lambda p: p * np.stack([_jowl(p[..., 2]), np.ones_like(p[..., 2]), np.ones_like(p[..., 2])], axis=-1)
    return [jointed(blob("Body", fur, TRUNK_AT, TRUNK, 28, 17, shape=pear), TRUNK_AT),
            jointed(blob("Head", fur, SKULL_AT, SKULL, 32, 18, shape=head), SKULL_AT)]


def _roll(name, role, center, radii, wide, tall, segments=44, sides=12, fold=0.0) -> Part:
    """A soft closed roll round the neck; ``fold`` creases it like wound cloth."""
    theta, phi = np.meshgrid(np.linspace(0, math.tau, segments + 1), np.linspace(0, math.tau, sides + 1))
    crease = 1 + fold * np.cos(3 * phi + 1.4 * np.sin(2 * theta)) + fold * 0.6 * np.cos(5 * theta + phi)
    out, up = wide * np.cos(phi) * crease, tall * np.sin(phi) * crease
    points = np.stack([(radii[0] + out) * np.cos(theta), (radii[1] + out) * np.sin(theta), up], axis=-1) + np.asarray(center)
    points[:, -1], points[-1] = points[:, 0], points[0]
    tu, tv = TILE[role]
    uv = np.stack([theta / math.tau * _around(math.tau * sum(radii) / 2, tu), phi / math.tau * _around(math.pi * (wide + tall), tv)], axis=-1)
    return sheet(name, role, points, uv, wrap_cols=True, wrap_rows=True)


# ---------------------------------------------------------------- face

def _eyes() -> list[Part]:
    parts = []
    for side in (-1, 1):
        center = np.array([side * EYE_X, float(_face(EYE_X, EYE_Z)) + 0.004, EYE_Z])
        parts.append(jointed(ball("Eye", "Ink", center, EYE, 18, 12), center))
        for dx, dz, size in ((-0.017, 0.032, (0.02, 0.008, 0.024)), (0.019, -0.034, (0.01, 0.005, 0.011))):
            dy = EYE[1] * math.sqrt(1 - (dx / EYE[0]) ** 2 - (dz / EYE[2]) ** 2)
            parts.append(jointed(ball("Eye glint", "Cream", center + (dx, dy, dz), size, 8, 6), center, ("Eye", tuple(center))))
    return parts


def _snout(fur, nose, width=0.165) -> list[Part]:
    at, size = np.array([0.0, 0.33, 1.19]), np.array([width, 0.088, 0.11])
    crease = lambda x, z: 0.014 * np.exp(-(x / 0.018) ** 2) * np.clip((0.05 - z) / 0.05, 0, 1)

    def lips(p):
        return np.stack([p[..., 0], p[..., 1] - crease(p[..., 0], p[..., 2]) * (p[..., 1] > 0.02), p[..., 2]], axis=-1)

    def front(x, z):
        z = np.asarray(z) - at[2]
        return at[1] + size[1] * np.sqrt(np.maximum(1 - (np.asarray(x) / size[0]) ** 2 - (z / size[2]) ** 2, 1e-3)) - crease(np.asarray(x), z)

    parts = [blob("Muzzle", fur, at, size, 26, 13, shape=lips),
             blob("Nose", nose, (0, float(front(0.0, 1.247)) + 0.006, 1.25), (0.046, 0.026, 0.032), 16, 9,
                  shape=lambda p: p * np.stack([1 + 7 * p[..., 2], np.ones_like(p[..., 2]), np.ones_like(p[..., 2])], axis=-1))]
    line = lambda x, z: np.stack([x, front(x, z) + 0.0015, z], axis=-1)
    parts.append(sweep("Smile", "Ink", line(0 * np.arange(4.0), np.linspace(1.226, 1.172, 4)), 0.0062, 5, hint=(0, 1, 0)))
    for side in (-1, 1):
        t = np.linspace(0, 1, 8)
        parts.append(sweep("Smile", "Ink", line(side * 0.072 * t, 1.173 - 0.024 * np.sin(math.pi * 0.8 * t)), 0.0062, 5, hint=(0, 1, 0)))
    return parts


def _cheeks() -> list[Part]:
    return [patch("Cheek", "Peach", (side * 0.262, 1.2), (0.068, 0.042), _face, 0.009, 0.012, 4, 18) for side in (-1, 1)]


def _round_ears(fur) -> list[Part]:
    size = np.array([0.138, 0.07, 0.16])
    dent = lambda x, z: 0.052 * np.exp(-(x / 0.082) ** 2 - ((z - 0.012) / 0.095) ** 2)
    front = lambda x, z: size[1] * np.sqrt(np.maximum(1 - (x / size[0]) ** 2 - (z / size[2]) ** 2, 1e-3)) - dent(x, z)
    cup = lambda p: np.stack([p[..., 0], p[..., 1] - dent(p[..., 0], p[..., 2]) * np.clip(p[..., 1] / 0.025, 0, 1), p[..., 2]], axis=-1)
    parts = []
    for side in (-1, 1):
        lean, center, pivot = rot("y", side * 14), (side * 0.315, 0.0, 1.545), (side * 0.29, 0.0, 1.45)
        parts.append(jointed(blob("Ear", fur, (0, 0, 0), size, 22, 12, shape=cup).turned(lean).moved(center), pivot))
        inner = patch("Inner ear", "Peach", (0, 0.012), (0.08, 0.094), front, 0.004, 0.006, 4, 20)
        parts.append(jointed(inner.turned(lean).moved(center), pivot, ("Ear", pivot)))
    return parts


def _pointed_ears(fur) -> list[Part]:
    low, high = -0.13, 0.385
    half = lambda t: (0.118 + 0.05 * np.sin(np.clip(t / 0.36, 0, 1) * math.pi / 2)) * np.clip(1 - t, 0, 1) ** 0.72
    deep = lambda t: 0.075 * np.clip(1 - t, 0, 1) ** 0.6
    dent = lambda x, t: 0.075 * np.clip(1 - t, 0, 1) ** 0.6 * np.exp(-(x / np.maximum(0.62 * half(t), 1e-4)) ** 2)

    def front(x, z):
        t = (np.asarray(z) - low) / (high - low)
        s = np.sqrt(np.maximum(1 - (x / np.maximum(half(t), 1e-4)) ** 2, 1e-3))
        return (deep(t) - dent(x, t)) * s

    theta, t = np.meshgrid(np.linspace(0, math.tau, 21), np.array([0, 0.12, 0.24, 0.36, 0.5, 0.63, 0.75, 0.86, 0.94, 0.985, 1.0]))
    x, s = half(t) * np.cos(theta), np.sin(theta)
    y = np.where(s > 0, (deep(t) - dent(x, t)) * s, deep(t) * s)
    grid = np.stack([x, y, low + (high - low) * t], axis=-1)
    grid[:, -1] = grid[:, 0]
    uv = np.stack([theta / math.tau * 2, t * (high - low) / TILE[fur][1]], axis=-1)
    parts = []
    for side in (-1, 1):
        lean, pivot = rot("y", side * 13), (side * 0.255, 0.0, 1.48)
        parts.append(jointed(buried(sheet("Pointy Ear", fur, grid, uv, wrap_cols=True)).turned(lean).moved(pivot), pivot))
        narrow = lambda a: 1 - 0.42 * np.abs(np.cos(a)) * np.clip(np.sin(a), 0, 1)
        inner = patch("Inner ear", "Peach", (0, 0.115), (0.082, 0.165), front, 0.004, 0.006, 5, 20, narrow)
        parts.append(jointed(inner.turned(lean).moved(pivot), pivot, ("Pointy Ear", pivot)))
    return parts


# ---------------------------------------------------------------- limbs

def _toes(p, spread, width, depth, reach):
    """Creases between three toes on the front of a paw."""
    return depth * np.exp(-((np.abs(p[..., 0]) - spread) / width) ** 2) * np.clip(p[..., 1] / reach, 0, 1)


def _paws(name, fur) -> list[Part]:
    parts = []
    for side in (-1, 1):
        center = np.array([side * 0.46, 0.02, 0.77])

        def mitten(p):
            z = p[..., 2]
            wide = 1 + 0.13 * np.clip(-z / 0.2, 0, 1) - 0.14 * np.clip(z / 0.2, 0, 1)
            return np.stack([p[..., 0] * wide, p[..., 1] * wide - _toes(p, 0.034, 0.012, 0.018, 0.05) * np.clip((-z - 0.09) / 0.07, 0, 1), z], axis=-1)

        parts.append(jointed(blob(name, fur, center, (0.1, 0.113, 0.215), 18, 12, shape=mitten), center))
        own = lambda part: jointed(part, center, (name, tuple(center)))
        parts.append(own(ball("Paw pad", "Peach", center + (0, 0.0, -0.2), (0.047, 0.04, 0.026), 12, 6)))
        parts += [own(ball("Paw pad", "Peach", center + (x, y, -0.188), (0.016, 0.018, 0.016), 7, 4)) for x, y in ((-0.04, 0.045), (0.0, 0.058), (0.04, 0.045))]
    return parts


def _ellipse(a, b):
    return lambda theta, k: 1 / np.sqrt((np.cos(theta) / a) ** 2 + (np.sin(theta) / b) ** 2)


def _boots() -> list[Part]:
    parts = []
    for side in (-1, 1):
        center = np.array([side * 0.225, 0.075, 0.145])
        own = lambda part: jointed(part, center, ("Foot", tuple(center)))
        # High instep, round toe, flat underneath.
        last = lambda p: np.stack([p[..., 0], p[..., 1], np.maximum(p[..., 2], -0.115) * (1 - 0.22 * np.clip(p[..., 1] / 0.22, 0, 1))], axis=-1)
        parts.append(jointed(blob("Foot", "LeatherDark", center, (0.172, 0.232, 0.14), 20, 11, (0.86, 0.92), last), center))
        welt = lathe("Boot sole", "Leather", [(0.0, 0.005), (0.95, 0.005), (1.0, 0.014), (1.0, 0.04), (0.96, 0.05), (0.0, 0.05)], 22, _ellipse(0.182, 0.243))
        parts.append(own(welt.moved((center[0], center[1], 0))))
        # A strap over the instep with a brass buckle.
        a = np.linspace(-1.12, 1.12, 11)
        top = np.stack([0.176 * np.sin(a), 0 * a + 0.095, 0.142 * np.cos(a) ** 0.8 * 0.925], axis=1)
        parts.append(own(sweep("Boot strap", "Leather", top + center, 0.03, 8, hint=np.stack([np.sin(a), 0 * a, np.cos(a)], axis=1), flat=0.3)))
        parts.append(own(ring("Boot buckle", "Brass", center + (side * 0.05, 0.1, 0.137), 0.022, 0.0055, 12, 5, axis=(side * 0.3, 0.25, 1.0))))
    return parts


def _bare_feet(fur) -> list[Part]:
    parts = []
    for side in (-1, 1):
        center = np.array([side * 0.225, 0.075, 0.145])

        def paw(p):
            low = np.maximum(p[..., 2], -0.138)
            return np.stack([p[..., 0], p[..., 1] - _toes(p, 0.062, 0.017, 0.034, 0.12), low], axis=-1)

        parts.append(jointed(blob("Foot", fur, center, (0.18, 0.24, 0.14), 28, 13, (0.9, 0.95), paw), center))
    return parts


# ---------------------------------------------------------------- clothes and pack

def _tail_cloth(name, role, path, half, rng, fringe=5) -> list[Part]:
    """A hanging scarf end along ``path`` (top to bottom), ``half`` wide along X, with a knotted fringe."""
    path = np.asarray(path, dtype=float)
    u = np.linspace(-1, 1, 5)
    out = np.sign(path[-1, 1])
    rows = [p + np.stack([u * half, out * 0.008 * np.cos(u * math.pi * 1.5), 0 * u], axis=1) for p in path]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    tu, tv = TILE[role]
    uv = np.stack(np.broadcast_arrays(u * half / tu, -along[:, None] / tv), axis=-1)
    grid = np.array(rows)
    if out < 0:
        grid, uv = grid[::-1], uv[::-1]
    parts = [cloth(name, role, grid, uv, 0.018)]
    end = path[-1]
    for i in range(fringe):
        x = (i / (fringe - 1) * 2 - 1) * (half - 0.012)
        sway = rng.uniform(-0.008, 0.008)
        parts.append(sweep(name, role, [end + (x, -out * 0.008, 0.012), end + (x + sway * 0.5, -out * 0.008, -0.022), end + (x + sway, -out * 0.006, -0.055)],
                           (0.0095, 0.012, 0.0075), 5))
    return parts


def _scarf(rng) -> list[Part]:
    parts = [_roll("Scarf", "Coral", (0, 0.0, 1.0), (0.333, 0.287), 0.077, 0.078, 46, 11, 0.07)]
    front = spline([(-0.2, 0.33, 0.985), (-0.215, 0.372, 0.9), (-0.225, 0.378, 0.8), (-0.24, 0.372, 0.7)], 8)
    back = spline([(0.26, -0.29, 1.0), (0.285, -0.335, 0.92), (0.3, -0.35, 0.8), (0.31, -0.36, 0.64)], 8)
    parts += _tail_cloth("Scarf tail", "Coral", front, 0.062, rng) + _tail_cloth("Scarf tail", "Coral", back, 0.062, rng)
    parts.append(blob("Scarf knot", "Coral", (-0.195, 0.322, 0.985), (0.068, 0.045, 0.06), 14, 9, (0.8, 0.8)))
    return parts


def _pack(rng) -> list[Part]:
    center = (0.0, -0.36, 0.73)
    own = lambda part: jointed(part, center, ("Backpack", center))
    parts = [jointed(blob("Backpack", "Leather", center, (0.252, 0.115, 0.278), 28, 15, (0.4, 0.42)), center)]
    # The flap folds over the top and hangs down the back in one curve.
    line = spline([(-0.265, 0.985), (-0.32, 1.02), (-0.41, 1.02), (-0.474, 0.985), (-0.493, 0.92), (-0.494, 0.835)], 12)
    u = np.linspace(-1, 1, 11)
    share = np.linspace(0, 1, 12)[:, None]
    x = 0.262 * u * (1 - 0.02 * share)
    z = line[:, 1:] - 0.028 * np.clip((share - 0.75) / 0.25, 0, 1) * (1 - u ** 2) - 0.012 * np.abs(u) ** 6
    y = line[:, :1] + 0.02 * np.abs(u) ** 5 * np.clip(share * 2 - 0.6, 0, 1)
    tu, tv = TILE["LeatherDark"]
    grid = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
    uv = np.stack(np.broadcast_arrays(x / tu, -share * 0.36 / tv), axis=-1)
    parts.append(own(cloth("Bag flap", "LeatherDark", grid[::-1], uv[::-1], 0.012)))
    for a, b in zip(np.linspace(-0.9, 0.8, 13), np.linspace(-0.82, 0.88, 13)):
        seam = lambda s: (0.257 * s, -0.497 + 0.02 * abs(s) ** 5, 0.835 - 0.028 * (1 - s ** 2) - 0.012 * abs(s) ** 6 + 0.018)
        if abs((a + b) / 2) > 0.13:
            parts.append(own(sweep("Bag stitch", "Linen", [seam(a), seam((a + b) / 2), seam(b)], 0.0035, 4, hint=(0, -1, 0))))
    parts += [own(board("Bag clasp", "Brass", (0, -0.502, 0.848), (0.066, 0.022, 0.085), rng, 0.007)),
              own(board("Bag clasp", "LeatherDark", (0, -0.51, 0.846), (0.03, 0.016, 0.05), rng, 0.004)),
              own(moon_seal("Bag moon", (0, -0.476, 0.615), 0.086, 0.013, back=True))]
    for side in (-1, 1):
        parts.append(own(blob("Bag pocket", "LeatherDark", (side * 0.258, -0.36, 0.6), (0.046, 0.078, 0.105), 14, 9, (0.6, 0.6))))
        parts.append(own(ball("Pocket button", "Brass", (side * 0.302, -0.36, 0.64), (0.008, 0.013, 0.013), 8, 5)))
    roll = lathe("Bedroll", "Linen", [(0.0, -0.215), (0.05, -0.215), (0.058, -0.205), (0.059, 0.0), (0.058, 0.205), (0.05, 0.215), (0.0, 0.215)], 18, planar=True).turned(rot("y", 90))
    parts.append(own(roll.moved((0, -0.402, 1.066))))
    for x in (-0.125, 0.125):
        parts.append(own(ring("Bedroll strap", "LeatherDark", (x, -0.402, 1.066), 0.0605, 0.0085, 18, 6, axis=(1, 0, 0))))
    # Shoulder straps come over the shoulders and back under the arms.
    for side in (-1, 1):
        path = [(0.2, -0.22, 1.02), (0.22, -0.05, 1.05), (0.22, 0.12, 1.03), (0.222, 0.22, 0.95), (0.235, 0.27, 0.85), (0.275, 0.27, 0.75), (0.345, 0.2, 0.665),
                (0.42, 0.06, 0.605), (0.42, -0.1, 0.565), (0.33, -0.24, 0.54), (0.2, -0.31, 0.52)]
        path = spline(_hug(np.array(path) * (side, 1, 1), 0.0), 30)
        parts.append(_strap("Bag strap", "LeatherDark", path, 0.008, 0.032, 0.32, 6))
    return parts


# ---------------------------------------------------------------- figures

def player(rng) -> list[Part]:
    fur = "FurTint"
    parts = _trunk(fur) + _round_ears(fur) + _eyes() + _snout("FurCream", "Ink") + _cheeks() + _paws("Delivery Paw", fur) + _boots()
    belly = patch("Belly", "FurCream", (0, 0.6), (0.235, 0.26), _belly, 0.013, 0.02, 6, 36)
    parts.append(jointed(belly, TRUNK_AT, ("Body", tuple(TRUNK_AT))))
    parts.append(jointed(ball("Tail", fur, (0, -0.37, 0.36), (0.078, 0.07, 0.072), 14, 9), (0, -0.33, 0.36)))
    return parts + _scarf(rng) + _pack(rng)


def merchant(rng) -> list[Part]:
    fur = "FurCream"
    parts = _trunk(fur) + _round_ears(fur) + _eyes() + _snout("FurCream", "Ink") + _cheeks() + _paws("Delivery Paw", fur) + _boots()
    for side in (-1, 1):
        x, z = side * 0.15, 1.44
        brow = blob("Brow", "FurBrown", (0, 0, 0), (0.06, 0.018, 0.02), 12, 7, shape=lambda p: p - np.array([0, 0, 1.0]) * (p[..., :1] / 0.06) ** 2 * 0.014)
        parts.append(brow.turned(rot("y", side * 8)).moved((x, float(_face(x, z)) + 0.002, z)))
    return parts + _scarf(rng) + _pack(rng) + _apron() + _straw_hat()


def _apron() -> list[Part]:
    """Bib, waist and gathered skirt in one piece on the belly, with a pocket and strings."""
    z = np.linspace(0.95, 0.33, 17)
    flow = np.clip((0.87 - z) / 0.17, 0, 1)
    half = 0.165 + 0.14 * flow ** 2 * (3 - 2 * flow) - 0.012 * np.clip((0.5 - z) / 0.17, 0, 1)
    u = np.linspace(-1, 1, 19)
    x = half[:, None] * u
    loose = np.clip((0.74 - z) / 0.35, 0, 1)[:, None]
    y = _belly(x, z[:, None]) + 0.02 + loose * (0.014 + 0.011 * np.cos(u * math.pi * 4))
    hem = z[:, None] - 0.03 * loose ** 3 * (1 - u ** 2)
    tu, tv = TILE["JadeCloth"]
    parts = [cloth("Apron", "JadeCloth", np.stack(np.broadcast_arrays(x, y, hem), axis=-1), np.stack(np.broadcast_arrays(x / tu, z[:, None] / tv), axis=-1), 0.01)]
    v = np.linspace(0, 1, 5)[:, None]
    u = np.linspace(-1, 1, 9)
    px, pz = 0.125 * u * (1 - 0.06 * v), 0.615 - 0.15 * v - 0.012 * v * (1 - u ** 2)
    loose = np.clip((0.74 - pz) / 0.35, 0, 1)
    py = _belly(px, pz) + 0.036 + loose * 0.024 + 0.006 * (1 - u ** 2)
    parts.append(cloth("Apron", "JadeCloth", np.stack([px, py, pz], axis=-1), np.stack([px / tu, pz / tv], axis=-1), 0.012))
    # The game gives this node another material for guards and rivals, so the pocket belongs to it.
    parts = [jointed(part, (0, 0.31, 0.65)) for part in parts]
    for side in (-1, 1):
        turn = np.radians([42, 10, -30, -75])
        waist = np.stack([side * np.cos(turn), np.sin(turn), [0.755, 0.76, 0.765, 0.765]], axis=1)
        parts.append(_strap("Apron string", "Linen", spline(waist, 12), 0.01, 0.014, 0.55, 6))
        neck = np.stack([side * np.array([0.155, 0.17, 0.2]), [0.3, 0.29, 0.25], [0.93, 0.98, 1.04]], axis=1)
        parts.append(_strap("Apron string", "Linen", spline(neck, 6), 0.014, 0.014, 0.55, 6))
    return parts


def _straw_hat() -> list[Part]:
    profile = [(0.0, 1.79), (0.2, 1.74), (0.42, 1.628), (0.485, 1.588), (0.496, 1.588), (0.499, 1.6), (0.44, 1.668), (0.3, 1.768), (0.14, 1.836), (0.05, 1.85), (0.0, 1.85)]
    slope = lambda r: float(np.interp(r, [0.14, 0.3, 0.44, 0.499], [1.836, 1.768, 1.668, 1.6]))
    parts = [lathe("Merchant hat", "Wicker", profile, 36), ring("Merchant hat rim", "OakLight", (0, 0, 1.594), 0.494, 0.0125, 36, 5)]
    parts += [ring("Merchant hat hoop", "OakLight", (0, 0, slope(r) + 0.002), r, 0.0065, 30, 4) for r in (0.36,)]
    parts.append(lathe("Merchant hat band", "Coral", [(0.29, slope(0.29) - 0.006), (0.297, slope(0.297) + 0.006), (0.262, slope(0.262) + 0.007), (0.255, slope(0.255) - 0.006)], 36))
    parts[-1] = buried(parts[-1])
    # One hat: the game hides or shows the node called "Merchant hat", so everything on it is its child.
    return [jointed(p, (0, 0, 1.6), None if p.name == "Merchant hat" else ("Merchant hat", (0, 0, 1.6))) for p in parts]


def cat(rng) -> list[Part]:
    fur = "FurCream"
    parts = _trunk(fur) + _pointed_ears(fur) + _eyes() + _snout(fur, "Peach", 0.15) + _cheeks() + _paws("Paw", fur) + _bare_feet(fur)
    # Tabby marks: three on the brow, two on each flank and rings on the tail.
    for x, z, r, h in ((0.0, 1.5, 0.02, 0.068), (-0.075, 1.49, 0.017, 0.052), (0.075, 1.49, 0.017, 0.052)):
        parts.append(patch("Tabby mark", "FurBrown", (x, z), (r, h), _face, 0.004, 0.01, 3, 14))
    for side in (-1, 1):
        for z in (0.62, 0.75):
            turn = np.radians(np.linspace(-62, -12, 9))
            stripe = np.stack([side * np.cos(turn), np.sin(turn), z + 0.05 * np.linspace(0, 1, 9)], axis=1)
            mark = _strap("Flank mark", "FurBrown", stripe, -0.004, 0.028 * np.sin(np.linspace(0.35, 2.9, 9)) + 0.004, 0.4, 6)
            parts.append(jointed(mark, TRUNK_AT, ("Body", tuple(TRUNK_AT))))
        for i in (-1, 0, 1):
            t = np.linspace(0, 1, 6)
            x = side * (0.12 + 0.25 * t)
            parts.append(sweep("Whisker", "Ink", np.stack([x, 0.392 - 0.085 * t ** 1.4, 1.19 + i * (0.016 + 0.042 * t) - 0.022 * t ** 2], axis=1), np.linspace(0.0048, 0.0016, 6), 4))
    tail = spline([(0, -0.27, 0.5), (0.2, -0.45, 0.55), (0.4, -0.52, 0.8), (0.41, -0.51, 1.05), (0.3, -0.5, 1.2), (0.24, -0.5, 1.13)], 27)
    girth = np.interp(np.linspace(0, 1, 27), [0, 0.2, 0.8, 1], [0.07, 0.066, 0.06, 0.045])
    parts += [sweep("Tail", fur, tail, girth, 12), ball("Tail", fur, tail[-1], 0.045, 12, 8)]
    for k in (11, 15, 19):
        parts.append(sweep("Tail band", "FurBrown", tail[k - 1:k + 2], girth[k] + 0.0035, 12))
    collar = (0.0, 0.0, 1.02)
    parts.append(jointed(_roll("Collar", "Coral", collar, (0.35, 0.302), 0.04, 0.046, 44, 10), collar))
    own = lambda part: jointed(part, collar, ("Collar", collar))
    parts += [own(ring("Collar loop", "Brass", (0, 0.352, 0.975), 0.018, 0.005, 12, 5, axis=(1, 0, 0))),
              own(ball("Collar bell", "Brass", (0, 0.366, 0.912), 0.052, 16, 11)), own(ring("Collar bell band", "Brass", (0, 0.366, 0.912), 0.0525, 0.005, 16, 5)),
              own(sweep("Bell slot", "Ink", [(0, 0.366 + 0.0525 * math.cos(b), 0.912 - 0.0525 * math.sin(b)) for b in np.linspace(0.45, 2.2, 8)], 0.0038, 5)),
              own(ball("Bell slot", "Ink", (0, 0.41, 0.888), (0.0095, 0.006, 0.0095), 8, 5))]
    return parts


# ---------------------------------------------------------------- clothes sold on their own

def moon_hat(rng) -> list[Part]:
    """A soft felt hat: rolled brim, creased crown leaning back, ribbon, moon pin and a tassel."""
    wave = lambda theta: 0.02 * np.cos(2 * theta) + 0.008 * np.cos(3 * theta + 0.8)
    profile = [(0.0, 0.002), (0.24, 0.0), (0.4, -0.012), (0.475, 0.0), (0.492, 0.022), (0.482, 0.034), (0.4, 0.024), (0.31, 0.03), (0.288, 0.05), (0.279, 0.12), (0.262, 0.23),
               (0.222, 0.315), (0.15, 0.36), (0.07, 0.374), (0.0, 0.376)]
    hat = lathe("Moon hat", "Felt", profile, 44)
    grid = hat.verts.reshape(len(profile), 45, 3).copy()
    theta = np.linspace(0, math.tau, 45)
    brim = np.clip((np.array([r for r, _ in profile]) - 0.3) / 0.19, 0, 1)[:, None] * (np.arange(len(profile)) < 9)[:, None]
    grid[..., 2] += brim * wave(theta)
    top = np.clip((grid[..., 2] - 0.12) / 0.25, 0, 1) * (np.arange(len(profile)) > 7)[:, None]
    grid[..., 1] -= 0.045 * top ** 1.5  # the crown leans back
    grid[..., 2] -= 0.035 * np.exp(-(grid[..., 0] / 0.05) ** 2) * np.clip((top - 0.7) / 0.3, 0, 1)  # and is pinched along the middle
    grid[:, -1] = grid[:, 0]
    parts = [sheet("Moon hat", "Felt", grid, hat.uv, wrap_cols=True)]
    edge = np.stack([0.489 * np.cos(theta[:-1]), 0.489 * np.sin(theta[:-1]), 0.012 + wave(theta[:-1])], axis=1)
    parts.append(sweep("Hat binding", "Brass", edge, 0.0085, 6, closed=True))
    parts.append(buried(lathe("Hat band", "Coral", [(0.286, 0.045), (0.2925, 0.05), (0.2865, 0.112), (0.277, 0.116)], 40)))
    parts.append(moon_seal("Hat moon", (0, 0.0, 0.158), 0.086, 0.014, lambda x, z: np.sqrt(np.maximum(0.276 ** 2 - x ** 2, 1e-4)) - 0.16 * (z - 0.12) - 0.004))
    parts.append(ball("Hat jewel", "Jade", (0.018, 0.2765, 0.155), (0.022, 0.014, 0.022), 12, 7))
    knot = np.array([0.286, 0.0, 0.082])
    parts.append(ball("Ribbon knot", "Coral", knot + (0.006, 0, 0), (0.022, 0.032, 0.028), 10, 7))
    for y in (-1, 1):
        bow = spline([knot, knot + (0.03, y * 0.045, 0.028), knot + (0.02, y * 0.088, 0.004), knot + (0.02, y * 0.045, -0.018), knot], 11)
        parts.append(sweep("Ribbon knot", "Coral", bow, 0.0125, 6, hint=(1, 0, 0), flat=0.7, twist=True))
    # The cord runs from the ribbon over the brim, and the tassel hangs outside it.
    cord = spline([knot + (0.01, 0, 0), (0.38, 0.0, 0.078), (0.47, 0.0, 0.075), (0.508, 0.0, 0.05), (0.51, 0.0, 0.03)], 12)
    return parts + [sweep("Tassel cord", "Coral", cord, 0.007, 5, twist=True)] + tassel((0.51, 0.0, 0.03), 0.15, "Coral")


def petal_cape(rng) -> list[Part]:
    """Two layers of cloth cut into petals, gathered under a rolled collar."""
    tu, tv = TILE["Coral"]

    def layer(name, length, flare, back, petals, rows, lift) -> list[Part]:
        u = np.linspace(-1, 1, petals * 6 + 1)
        phase = (u + 1) / 2 * petals
        petal = np.sqrt(np.clip(1 - (2 * (phase % 1) - 1) ** 2, 0, 1))
        petal[[0, -1]] = 0
        v = np.linspace(0, 1, rows)[:, None]
        reach = 1 - 0.17 * (1 - petal) * v ** 2.2
        x = u * (0.225 + flare * v)
        z = 0.795 - length * v * reach
        y = -0.045 - lift - back * v ** 1.2 - (0.02 + 0.016 * v) * np.cos(phase * math.tau) * -1 * v ** 0.6 + 0.05 * u ** 2 * (1 - 0.5 * v)
        grid = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
        uv = np.stack(np.broadcast_arrays(x / tu, z / tv), axis=-1)
        parts = [cloth(name, "Coral", grid[::-1], uv[::-1], 0.009)]
        parts.append(sweep("Cape hem", "Brass", grid[-1] + np.array([0, 0.004, 0]), 0.0085, 5, hint=(0, 1, 0)))
        # A vein runs down the middle of every petal.
        for k in range(petals):
            c = k * 6 + 3
            parts.append(sweep("Petal vein", "Brass", grid[rows // 3:-1, c] + np.array([0, -0.003, 0]), np.linspace(0.003, 0.0055, rows - 1 - rows // 3), 4, hint=(1, 0, 0)))
        return parts

    parts = layer("Petal cape", 0.81, 0.2, 0.125, 5, 12, 0.0) + layer("Petal mantle", 0.36, 0.09, 0.06, 5, 8, 0.028)
    collar = spline([(-0.235, 0.0, 0.79), (-0.13, -0.052, 0.812), (0, -0.07, 0.818), (0.13, -0.052, 0.812), (0.235, 0.0, 0.79)], 17)
    parts.append(sweep("Cape collar", "Coral", collar, 0.026, 9))
    for side in (-1, 1):
        parts += [ball("Cape clasp", "Brass", (side * 0.235, 0.0, 0.79), (0.036, 0.028, 0.036), 14, 9), ball("Clasp jewel", "Jade", (side * 0.238, 0.026, 0.79), (0.018, 0.012, 0.018), 10, 6)]
    return parts


FIGURES = {"player": player, "cat": cat, "merchant": merchant, "moon_hat": moon_hat, "petal_cape": petal_cape}
