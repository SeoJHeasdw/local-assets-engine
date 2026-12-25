"""Leaf cards of the camp kit: sprigs drawn into one cut-out atlas, and the bent cards that carry them.

A hedge made of single leaves costs thousands of triangles and still looks bald. A card shows a dozen leaves for four
triangles; its normals point away from the plant's middle, so the whole mass is lit as one soft volume. Plain numpy.
"""
from __future__ import annotations

import math

import numpy as np

from .camp_maps import Maps, rgb
from .craft_shapes import UP, Part, _unit, buried, merge

SIZE = 1024                    # the atlas: 2 x 2 sprigs
REACH = 0.69                   # length of the stem in its cell; the last leaf goes on from there
SPRIGS = {"bush": (0, 1), "bramble": (2, 3)}
STYLE = {"bush": dict(color="5c7a35", count=13, length=(0.25, 0.33), wide=0.56, teeth=0.03, stem="5b5230"),
         "bramble": dict(color="4c6b34", count=11, length=(0.25, 0.36), wide=0.66, teeth=0.11, stem="6d4a36")}


def _sprig(rng, leaf: Maps, size: int, color, count, length, wide, teeth, stem) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(colour, alpha, normal) of one sprig that grows up from the middle of the lower edge, top row first."""
    from scipy.ndimage import gaussian_filter
    y, x = np.meshgrid(1 - (np.arange(size) + 0.5) / size, (np.arange(size) + 0.5) / size, indexing="ij")
    tint, wood = rgb(color), rgb(stem)
    out, alpha, normal = np.tile(tint * 0.6, (size, size, 1)), np.zeros((size, size)), np.zeros((size, size, 3))
    normal[..., 2] = 1
    bow = rng.uniform(-0.09, 0.09)
    spine = lambda t: np.array([0.5 + bow * math.sin(t * math.pi), REACH * t])

    def cover(mask, colour, tilt):
        nonlocal out, normal
        # What lies underneath gets the new leaf's shadow first.
        shadow = np.clip(gaussian_filter(np.roll(mask.astype(float), size // 90, axis=0), size / 60) * 1.1, 0, 1)
        out = out * (1 - 0.5 * shadow[..., None])
        out[mask], normal[mask], alpha[mask] = colour[mask], tilt[mask], 1

    grain = leaf.base / leaf.base.reshape(-1, 3).mean(axis=0)
    side = grain.shape[0]
    t = np.clip(y / REACH, 0, 1)
    across = x - (0.5 + bow * np.sin(t * np.pi))
    cover((np.abs(across) < 0.011 * (1.25 - 0.7 * t)) & (y < REACH), np.tile(wood, (size, size, 1)) * (1 - 25 * np.abs(across))[..., None],
          np.stack([across * 60, 0 * x, np.ones_like(x)], axis=-1))
    order = [(0.16 + 0.8 * k / (count - 2), (-1) ** k) for k in range(count - 1)] + [(1.0, 0)]
    for along, hand in order:
        root = spine(along)
        turn = math.pi / 2 - hand * math.radians(rng.uniform(38, 72) * (1.2 - 0.45 * along)) + rng.normal(0, 0.08)
        way = np.array([math.cos(turn), math.sin(turn)])
        long = rng.uniform(*length) * (1.08 - 0.25 * along)
        dx, dy = x - root[0], y - root[1]
        s = (dx * way[0] + dy * way[1]) / long
        a = (-dx * way[1] + dy * way[0]) / (long * wide / 2) - rng.normal(0, 0.35) * s * (1 - s) * 2
        half = np.sin(np.pi * np.clip(s, 0, 1) ** 0.72) ** 0.9 * (1 - teeth * ((s * 9) % 1))
        mask = (s > 0) & (s < 1) & (np.abs(a) < half)
        row = np.clip(((0.5 + 0.47 * a) * side).astype(int), 0, side - 1)
        column = np.clip((s * side).astype(int), 0, side - 1)
        shade = rng.uniform(0.82, 1.2) * (1.08 - 0.2 * np.abs(a)) * (0.86 + 0.2 * s)
        hue = 1 + rng.normal(0, 1) * np.array([0.09, 0.02, -0.05])
        # Folded along the midrib and turned a little out of the card.
        fold, lean = -0.34 * np.sign(a) * np.clip(np.abs(a) * 5, 0, 1), rng.normal(0, 0.24, 2)
        rib = leaf.normal[row, column] * 2 - 1
        tx = lean[0] + fold * way[1] + rib[..., 0] * way[0] - rib[..., 1] * way[1]
        ty = lean[1] - fold * way[0] + rib[..., 0] * way[1] + rib[..., 1] * way[0]
        cover(mask, tint * grain[row, column] * shade[..., None] * hue, np.stack([tx, ty, np.ones_like(tx)], axis=-1))
    return np.clip(out, 0, 1), alpha, _unit(normal)


def atlas(leaf: Maps, seed: int) -> dict[str, np.ndarray]:
    """basecolor (RGBA) and normal, top row first. Colour runs on past the cut so mips carry no fringe."""
    from scipy.ndimage import distance_transform_edt
    half, over = SIZE // 2, 2
    base, normal = np.zeros((SIZE, SIZE, 4)), np.zeros((SIZE, SIZE, 3))
    shrink = lambda m: m.reshape(half, over, half, over, -1).mean(axis=(1, 3))
    for kind, places in SPRIGS.items():
        for place in places:
            rng = np.random.default_rng((seed, place))
            colour, alpha, tilt = _sprig(rng, leaf, half * over, **STYLE[kind])
            near = tuple(distance_transform_edt(alpha < 0.5, return_distances=False, return_indices=True))
            at = (slice(place // 2 * half, (place // 2 + 1) * half), slice(place % 2 * half, (place % 2 + 1) * half))
            base[at] = np.dstack([shrink(colour[near]), shrink(alpha)])
            normal[at] = _unit(shrink(tilt[near])) * 0.5 + 0.5
    return {"basecolor": base, "normal": normal}


def card(kind: str, rng, root, way, size: float, middle, bend=0.22) -> Part:
    """A sprig of ``size`` metres from ``root`` along ``way``: two bent quads, lit as part of a mass about ``middle``."""
    root, way = np.asarray(root, dtype=float), _unit(np.asarray(way, dtype=float))
    out = _unit(root + way * size * 0.5 - middle)
    # The face looks out of the mass as far as the way it grows allows, with a random roll about its stem.
    across = np.cross(way, out)
    across = _unit(across if np.linalg.norm(across) > 0.15 else np.cross(way, UP + (0.13, 0.21, 0)))
    face = np.cross(across, way)
    roll = rng.normal(0, 0.5)
    across, face = across * math.cos(roll) + face * math.sin(roll), face * math.cos(roll) - across * math.sin(roll)
    t = np.array([0.0, 0.5, 1.0])
    line = root + way * size * t[:, None] - face * (bend * size * t[:, None] ** 2)
    points = np.stack([line - across * size * 0.46, line + across * size * 0.46], axis=1).reshape(-1, 3)
    place = SPRIGS[kind][int(rng.integers(2))]
    u0, v0 = place % 2 / 2, 0.5 - place // 2 / 2
    flip = rng.random() < 0.5
    uv = np.array([(u0 + (0.5 - 0.004 if (side == 1) != flip else 0.004), v0 + 0.002 + 0.496 * k) for k in t for side in (0, 1)])
    faces = np.array([(0, 1, 3), (0, 3, 2), (2, 3, 5), (2, 5, 4)])
    normals = _unit(_unit(points - middle) + 0.35 * out)
    points[:, 2] = np.maximum(points[:, 2], 0.0)  # nothing hangs into the ground
    return buried(Part("Leaves", "Sprig", points, faces, normals, uv))


def thinned(cards: list[Part], keep=2, grow=1.4) -> list[Part]:
    """Every ``keep``-th card, larger: the far version."""
    out = []
    for part in cards[::keep]:
        root = part.verts[:2].mean(axis=0)
        verts = root + (part.verts - root) * grow
        verts[:, 2] = np.maximum(verts[:, 2], 0.0)
        out.append(Part(part.name, part.role, verts, part.faces, part.normals, part.uv, True))
    return out


def whole(cards: list[Part]) -> Part:
    return merge("Leaves", cards)
