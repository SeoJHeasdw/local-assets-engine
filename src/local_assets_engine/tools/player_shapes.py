"""The player of the creature kit: a 1.7 m worker in dungarees, as distance shapes plus seams drawn per texel.

Same coordinates as ``creature_shapes``: metres, +Z up, facing -Y, the left side is +X, arms straight out (T pose).
Everything grey ("outfit") is recoloured per player; threads, brass and leather are not. The right hand is a fist
round the line x = -0.77, z = 1.40 that runs along Y: maxmax puts the handle of a held tool there.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .creature_shapes import (Array, Eye, Mat, Noise, Paint, Prim, Spec, above, both, chain, cone, ellipsoid, facing, in_ellipsoid,
                              mirrored, rbox, rot, smile, smin, smoothstep)

CREAM = np.array([0.72, 0.62, 0.42])     # linear colour of the topstitching
DARK_THREAD = np.array([0.055, 0.035, 0.022])
CROWN = np.array([0.012, 0.05, 1.735])   # where the hair whorls


def squashed(prim: Prim, depth: float, cy: float = 0.0) -> Prim:
    """The same shape, ``depth`` times as deep (Y)."""
    def sdf(p):
        q = p.copy()
        q[:, 1] = (q[:, 1] - cy) / depth + cy
        return prim.sdf(q) * min(depth, 1.0)
    return replace(prim, sdf=sdf)


def band(c, rx: float, ry: float, half: float, thick: float, mat: str, r=None, **kw) -> Prim:
    """A flat strap round an oval: ``half`` its half height, ``thick`` its half thickness."""
    c = np.asarray(c, dtype=float)
    radii = np.array([rx, ry])

    def sdf(p):
        q = p - c if r is None else (p - c) @ r
        k0 = np.linalg.norm(q[:, :2] / radii, axis=1)
        k1 = np.linalg.norm(q[:, :2] / radii ** 2, axis=1)
        out = k0 * (k0 - 1) / np.maximum(k1, 1e-9)
        round_ = min(half, thick) * 0.7
        d = np.stack([np.abs(out) - thick + round_, np.abs(q[:, 2]) - half + round_], axis=1)
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0) - round_
    m = np.array([rx + thick, max(rx, ry) + thick, half + 0.03])
    return Prim(sdf, c - m, c + m, mat, **kw)


# ---------------------------------------------------------------- pattern pieces of the clothes: signed distances, negative inside

def _box(u, v, cu, cv, hu, hv, r):
    d = np.stack([np.abs(u - cu) - hu + r, np.abs(v - cv) - hv + r], axis=-1)
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(axis=-1), 0) - r


def _segment(u, v, a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    q, d = np.stack([u - a[0], v - a[1]], axis=-1), b - a
    t = np.clip(q @ d / (d @ d), 0, 1)
    side = q[..., 0] * d[1] - q[..., 1] * d[0]
    return np.linalg.norm(q - t[..., None] * d, axis=-1), np.sign(side), t * np.linalg.norm(d)


def dungarees(p: Array) -> Array:
    """Distance to the edge of the bib, the back panel and the straps where they lie over the shirt."""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    bib = np.maximum(x - (0.098 + 0.05 * smoothstep(1.24, 1.08, z) + 0.05 * smoothstep(1.12, 1.05, z)), z - 1.303)
    front = np.minimum(bib, np.maximum(np.abs(x - 0.083 - 0.06 * (z - 1.3)) - 0.021, 1.28 - z))
    spread = 0.028 + 0.0634 * smoothstep(1.2, 1.4, z)
    panel = np.maximum(x - (0.05 + 0.13 * smoothstep(1.24, 1.05, z)), z - 1.25)
    back = np.minimum(panel, np.maximum(np.abs(x - spread) - 0.021, 1.2 - z))
    return np.where(y < 0.0, front, back)


def on_trunk(p: Array) -> Array:
    """Where the shirt body is, away from the sleeves, the neck and the head."""
    return (np.abs(p[:, 0]) < 0.175) * smoothstep(1.052, 1.056, p[:, 2]) * (p[:, 2] < 1.449) * (np.linalg.norm(p[:, :2], axis=1) > 0.066)


def collar(cloth: list[Prim], thick: float, **kw) -> Prim:
    """Two pointed flaps that lie on the shirt round the neck and part in front."""
    def sdf(p):
        body = cloth[0].sdf(p)
        for prim in cloth[1:]:
            body = smin(body, prim.sdf(p), prim.k)
        x, y = np.abs(p[:, 0]), p[:, 1] - 0.002
        r, turn = np.hypot(x, y), np.arctan2(x, -y)
        edge = r - (0.082 + 0.034 * np.exp(-((turn - 0.46) / 0.30) ** 2))
        parting = np.where(y < 0, 0.004 + 0.42 * np.maximum(r - 0.052, 0) - x, -1.0)
        d = np.stack([body - thick, edge, parting, 1.33 - p[:, 2], p[:, 2] - 1.428]).max(axis=0)
        return np.where(np.abs(p[:, 2] - 1.4) < 0.12, 0.8 * d, np.maximum(0.8 * d, 0.02))
    return Prim(sdf, np.array([-0.13, -0.13, 1.32]), np.array([0.13, 0.13, 1.46]), "shirt", **kw)


def folds(p: Array, n: Array, noise: Noise) -> Array:
    """Creases where cloth bunches: knees, ankles, crotch, waist, elbows and armpits (m)."""
    x, y, z = p.T
    side = np.abs(x)
    around = np.arctan2(side - 0.098, -y)
    wander = noise(p * 11.0 + 2.0)
    out = np.zeros(len(p))
    leg = (z < 0.9) & (side < 0.3)
    wave = lambda s, length, phase=0.0: np.sin(2 * np.pi * s / length + phase + 1.6 * wander)
    knee = np.exp(-((z - 0.5) / 0.055) ** 2) * (0.35 + 0.65 * smoothstep(-0.02, 0.05, y))
    out += leg * 0.0032 * knee * wave(z + 0.22 * np.abs(y), 0.036)
    ankle = np.exp(-((z - 0.268) / 0.05) ** 2)
    out += leg * 0.0042 * ankle * wave(z + 0.014 * np.sin(2 * around + 1.0), 0.031)
    ray = np.arctan2(z - 0.82, side + 0.02)
    out += (z < 0.98) * (side < 0.3) * 0.0028 * np.exp(-((z - 0.86) ** 2 + side ** 2) / 0.011) * np.sin(9 * ray + wander)
    trunk = (z > 1.02) & (side < 0.2)
    out += trunk * 0.0026 * np.exp(-((z - 1.075) / 0.035) ** 2) * wave(z + 0.10 * side, 0.034)
    out += trunk * 0.0024 * smoothstep(0.09, 0.15, side) * wave(z + 0.55 * side, 0.052, 1.0) * smoothstep(1.36, 1.28, z)
    arm = side > 0.19
    turn = np.arctan2(y, z - 1.4)
    out += arm * 0.0034 * np.exp(-((side - 0.355) / 0.06) ** 2) * wave(side + 0.012 * np.sin(turn + 0.8), 0.038)
    out += (side > 0.13) * (z > 1.28) * 0.0028 * np.exp(-((side - 0.205) / 0.04) ** 2) * wave(side - 0.35 * (z - 1.4), 0.036)
    return out


class Pen:
    """Collects seams, stitches and panels: height, darkening, thread colour."""

    def __init__(self, count: int):
        self.height, self.shade, self.gloss = np.zeros(count), np.ones(count), np.zeros(count)
        self.weight, self.color = np.zeros(count), np.tile(CREAM, (count, 1))

    def panel(self, d: Array, where: Array, lift: float, shade: float = 1.0) -> None:
        """A separate piece of cloth sewn on: raised inside, a thin shadow round it."""
        inside = where * smoothstep(0.0012, -0.0012, d)
        self.height += lift * inside
        self.shade *= 1 + (shade - 1) * inside
        self.shade *= 1 - 0.34 * where * np.exp(-((d - 0.0016) / 0.0017) ** 2)

    def groove(self, d: Array, where: Array, width: float = 0.0016, depth: float = 0.0011, shade: float = 0.62) -> None:
        line = where * np.exp(-(d / width) ** 2)
        self.height -= depth * line
        self.shade *= 1 + (shade - 1) * line

    def stitch(self, d: Array, along: Array, where: Array, color: Array = CREAM, gap: float = 0.0088, share: float = 0.62, width: float = 0.00105) -> None:
        dash = smoothstep(0.0, 0.12, np.minimum(along / gap % 1, share - along / gap % 1) + 0.04)
        line = where * dash * smoothstep(width + 0.0004, width - 0.0004, np.abs(d))
        self.height += 0.0007 * line
        self.color = np.where(line[:, None] > self.weight[:, None], color, self.color)
        self.weight = np.maximum(self.weight, line)
        self.shade *= 1 - 0.14 * where * np.exp(-(d / (2.4 * width)) ** 2)


def marks(p: Array, n: Array, part: dict[str, Array]) -> dict[str, Array]:
    x, y, z = p.T
    side = np.abs(x)
    pen = Pen(len(p))
    outfit, front, back = part["outfit"], smoothstep(0.0, 0.25, -n[:, 1]), smoothstep(0.0, 0.25, n[:, 1])
    cloth = part["detail"][:, 7]
    hide = part["detail"][:, 9]
    shirt = cloth * (1 - outfit)

    # Bib, back panel and straps over the shirt.
    edge = dungarees(p)
    over = on_trunk(p)
    pen.panel(edge, over * cloth, 0.0032)
    pen.stitch(edge + 0.0055, x + z, over * outfit)
    # Bib pocket with a hem, and a pencil slot stitched down one side.
    pocket = _box(x, z, 0.0, 1.185, 0.058, 0.05, 0.012)
    on_bib = outfit * front * (z > 1.1) * (side < 0.09)
    pen.panel(pocket, on_bib, 0.0026, 1.05)
    pen.stitch(pocket + 0.005, x + z, on_bib)
    inside = on_bib * (pocket < -0.003)
    pen.groove(z - 1.219, inside, 0.0012, 0.0007, 0.75)
    pen.stitch(z - 1.216, x, inside)
    pen.stitch(x - 0.03, z, inside * (z < 1.216))
    # Slanted hip pockets.
    hips = outfit * front * (z < 0.99) * (z > 0.83)
    d, s, run = _segment(side, z, (0.066, 0.978), (0.148, 0.878))
    pen.groove(d, hips, 0.0018, 0.0016, 0.5)
    pen.stitch(d * s - 0.005, run, hips)
    pen.stitch(d * s - 0.010, run, hips)
    # Back pockets with a chevron.
    seat = outfit * back * (z < 0.96) * (z > 0.78)
    pocket = np.maximum(_box(side, z, 0.078, 0.885, 0.045, 0.052, 0.008), (0.84 - z) + 0.35 * np.abs(side - 0.078) - 0.004)
    pen.panel(pocket, seat, 0.0028, 1.04)
    pen.stitch(pocket + 0.005, side + z, seat)
    pen.stitch(z - 0.893 - 0.35 * np.abs(side - 0.078), side, seat * (pocket < -0.006))
    # Fly, seat seam, side seams and inside legs.
    middle = outfit * (z < 0.985) * (z > 0.79)
    pen.groove(x, middle, 0.0014, 0.0012)
    pen.stitch(x - 0.005, z, middle)
    around = np.arctan2(side - 0.098, -y)
    legs = outfit * (z < 0.985) * (z > 0.235)
    radius = np.hypot(side - 0.098, y)
    outer = (around - np.pi / 2) * radius
    pen.groove(outer, legs * (z < 0.86), 0.0015, 0.0012)
    pen.stitch(outer + 0.0045, z, legs * (z < 0.86))
    inner = np.where(around < 0, around + np.pi / 2, 9.0) * radius
    pen.groove(inner, legs * (z < 0.78), 0.0014, 0.0011)
    # A patch on the left knee, sewn on with thick thread.
    knee = outfit * (x > 0) * front * (z < 0.62) * (z > 0.38)
    across = around * radius
    patch = _box(across, z + 0.06 * across, 0.004, 0.505, 0.043, 0.05, 0.012)
    pen.panel(patch, knee, 0.003, 0.74)
    spoke = np.where(np.abs(across - 0.004) / 0.043 > np.abs(z - 0.505) / 0.05, z, across)
    pen.stitch(patch, spoke, knee * (np.abs(patch) < 0.007), gap=0.0135, share=0.34, width=0.0058)
    # Turn-ups and sleeves.
    pen.stitch(z - 0.226, around * 0.07, outfit * (z < 0.24))
    pen.groove(z - 0.234, outfit * (z < 0.25), 0.002, 0.0012, 0.6)
    pen.groove(side - 0.162 - 0.10 * (z - 1.4), shirt * (z > 1.31) * (side < 0.2), 0.0015, 0.0012, 0.7)
    pen.groove(side - 0.402, shirt, 0.0017, 0.0012, 0.66)
    pen.stitch(side - 0.4335, np.arctan2(y, z - 1.4) * 0.06, shirt, color=np.array([0.50, 0.44, 0.33]))
    # Leather: belt edges and holes, boot seams and welt, glove darts.
    belt = hide * (z > 0.97) * (z < 1.03)
    for line in (1.013, 0.987):
        pen.stitch(z - line, np.arctan2(x, -y) * 0.15, belt)
    for k in range(4):
        hole = np.hypot(x - 0.05 - 0.016 * k, z - 1.0) - 0.0026
        pen.groove(np.maximum(hole, 0), belt * front, 0.0012, 0.002, 0.25)
    boots = hide * (z < 0.2)
    cap = y + 0.098 + 3.2 * (side - 0.1) ** 2
    pen.groove(cap, boots * (z < 0.085), 0.0014, 0.0012, 0.6)
    pen.stitch(cap + 0.005, side + z, boots * (z < 0.085))
    pen.stitch(z - 0.036, np.where(np.abs(n[:, 0]) > np.abs(n[:, 1]), y, x), boots * (z < 0.05), gap=0.0095)
    quarter = np.abs(z - 0.082 - 0.55 * (y - 0.01))
    pen.groove(quarter, boots * (y > -0.06) * (y < 0.03) * (np.abs(n[:, 0]) > 0.5), 0.0014, 0.001, 0.62)
    hands = hide * (side > 0.7)
    for line in (-0.02, 0.0, 0.0195):
        pen.groove(y - line, hands * (n[:, 2] > 0.4) * smoothstep(0.735, 0.745, side) * smoothstep(0.795, 0.785, side), 0.0016, 0.0014, 0.6)
    pen.stitch(side - 0.7245, np.arctan2(y, z - 1.4) * 0.05, hands, color=DARK_THREAD)
    # Wear: paler knees, thighs, seat and pocket edges.
    worn = outfit * (0.12 * front * np.exp(-((z - 0.5) / 0.09) ** 2) + 0.09 * front * np.exp(-((z - 0.72) / 0.09) ** 2)
                     + 0.09 * back * np.exp(-((z - 0.87) / 0.07) ** 2))
    pen.shade *= 1 + worn
    return {"height": pen.height, "shade": pen.shade, "gloss": pen.gloss, "weight": pen.weight, "color": pen.color}


# ---------------------------------------------------------------- hair

def _hair() -> list[Prim]:
    """A cap and locks that fall from the crown to the hairline, a side-swept fringe in front."""
    rng = np.random.default_rng(5)
    kw = dict(k=0.007, bone="Head")
    out = [ellipsoid((0, 0.030, 1.612), (0.116, 0.118, 0.106), "hair", k=0.004, bone="Head"),
           ellipsoid((0, 0.05, 1.55), (0.108, 0.092, 0.098), "hair", k=0.012, bone="Head")]
    c, r = np.array([0, 0.012, 1.585]), np.array([0.118, 0.126, 0.134])
    start = (CROWN - c) / r
    start /= np.linalg.norm(start)

    def lock(azimuth, polar, width, sweep, lift, tip):
        """From the crown to the direction (azimuth, polar angle from +Z) in four pieces."""
        a, b = math.radians(azimuth), math.radians(polar)
        end = np.array([math.sin(b) * math.cos(a), math.sin(b) * math.sin(a), math.cos(b)])
        points = []
        for t in (0.18, 0.45, 0.72, 1.0):
            d = start * (1 - t) + end * t
            d /= np.linalg.norm(d)
            d = d @ rot(0, 0, -sweep * t * t).T
            points.append(c + d * r * (1.0 + lift * math.sin(math.pi * min(t, 0.9))))
        points[-1] = c + (points[-1] - c) * (1 + tip)
        return chain(points, [width * 0.72, width, width * 0.86, width * 0.24], "hair", **kw)
    # Back and sides, two layers.
    for ring, (polar_back, polar_side, count, shift) in enumerate(((122, 84, 11, 0), (96, 74, 9, 9))):
        for k in range(count):
            azimuth = -12 + 204 * k / (count - 1) + shift * (0.5 if k < count - 1 else -0.5)
            share = math.sin(math.radians(max(0, min(180, azimuth))))
            out += lock(azimuth, polar_side + (polar_back - polar_side) * share + rng.uniform(-5, 5), 0.0235, rng.uniform(-9, 9), 0.05 + 0.03 * ring,
                        rng.uniform(0.0, 0.07))
    # Fringe, swept to the wearer's left.
    for azimuth, polar, sweep in ((-150, 70, -14), (-128, 64, -18), (-108, 60, -20), (-88, 61, -20), (-66, 66, -16), (-44, 76, -10), (-26, 76, -4)):
        temple = azimuth in (-150, -26)  # these end on the skin beside the ears
        out += lock(azimuth, polar + rng.uniform(-2, 2), 0.0225, sweep, 0.085, -0.045 if temple else 0.05)
    # A cowlick at the crown.
    out += chain([CROWN - (0, 0, 0.012), CROWN + (0.012, 0.010, 0.006), CROWN + (0.034, 0.022, 0.002)], [0.017, 0.011, 0.003], "hair", **kw)
    return out


def _hair_flow(p: Array, n: Array) -> Array:
    d = p - CROWN
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6) + np.array([0.12, 0.0, -0.25])


# ---------------------------------------------------------------- the piece

def player() -> Spec:
    """1.7 m worker in a shirt and dungarees. The dungarees are a light grey region recoloured per player."""
    mats = {
        "skin": Mat("#eab794", "#e4ad8a", 0.34, "skin", 0.015),
        "hair": Mat("#54392a", "#452e21", 0.24, "fur", 0.05),
        "shirt": Mat("#eee4cf", None, 0.14, "cloth", 0.03),
        "outfit": Mat("#c8c8c8", None, 0.16, "cloth", 0.04),
        "boot": Mat("#7a5337", "#6d4930", 0.38, "leather", 0.05),
        "sole": Mat("#2f2722", None, 0.22, "smooth", 0.02),
        "glove": Mat("#c4935f", "#b98855", 0.28, "leather", 0.04),
        "belt": Mat("#54382a", None, 0.4, "leather", 0.03),
        "brass": Mat("#d2a95a", None, 0.68, "smooth", 0.02, metal=0.9),
        "lace": Mat("#d9c9a6", None, 0.2, "smooth", 0.03),
        "ink": Mat("#3a2820", None, 0.3, "smooth", 0.0),
        "lip": Mat("#cf8571", None, 0.42, "skin", 0.0),
        "blush": Mat("#e59b86", None, 0.3, "skin", 0.02),
    }
    torso = 0.76
    # Rib cage and the slope from the neck to the shoulders.
    cloth = [ellipsoid((0, 0.006, 1.255), (0.180, 0.120, 0.165), "shirt", k=0.05, bone="Chest"),
             *(cone((s * 0.035, 0.012, 1.402), (s * 0.150, 0.004, 1.386), 0.046, 0.049, "shirt", k=0.03, bone="Chest") for s in (1, -1))]
    neck = cone((0, 0.006, 1.34), (0, -0.002, 1.47), 0.05, 0.047, "skin", k=0.012, bone="Neck")
    P: list[Prim] = [
        squashed(ellipsoid((0, 0.0, 0.935), (0.168, 0.168, 0.12), "outfit", bone="Hips"), torso),
        squashed(cone((0, 0.0, 1.0), (0, 0.0, 1.16), 0.147, 0.158, "outfit", k=0.04, bone="Spine"), torso),
        *cloth,
        neck,
        # Head: skull, jaw, cheeks, button nose, chin.
        ellipsoid((0, 0.0, 1.578), (0.106, 0.115, 0.122), "skin", k=0.02, bone="Head"),
        ellipsoid((0, -0.03, 1.512), (0.079, 0.081, 0.06), "skin", k=0.045, bone="Head"),
        ellipsoid((0.05, -0.068, 1.522), (0.036, 0.034, 0.032), "skin", k=0.035, bone="Head"),
        ellipsoid((-0.05, -0.068, 1.522), (0.036, 0.034, 0.032), "skin", k=0.035, bone="Head"),
        ellipsoid((0, -0.1, 1.474), (0.024, 0.02, 0.016), "skin", k=0.025, bone="Head"),
        ellipsoid((0, -0.119, 1.545), (0.0145, 0.017, 0.0135), "skin", k=0.014, bone="Head"),
        *_hair(),
        # Collar stand and flaps, belt with a frame buckle, pouch with a flap.
        collar([*cloth, neck], 0.0062, k=0.0015, bone="Chest"),
        band((0, 0.0, 1.0), 0.160, 0.123, 0.0195, 0.0065, "belt", k=0.003, bone="Hips"),
        rbox((0, -0.131, 1.0), (0.027, 0.0055, 0.0235), 0.004, "brass", k=0.001, bone="Hips"),
        rbox((0.0, -0.137, 1.0), (0.0175, 0.004, 0.014), 0.003, "belt", k=0.0, bone="Hips"),
        cone((-0.016, -0.141, 1.0), (0.021, -0.141, 1.0), 0.0028, 0.0024, "brass", bone="Hips"),
        rbox((-0.158, -0.028, 0.942), (0.043, 0.026, 0.048), 0.014, "belt", r=rot(0, 0, 66), k=0.004, bone="Hips"),
        rbox((-0.1625, -0.030, 0.964), (0.046, 0.029, 0.028), 0.012, "belt", r=rot(0, 0, 66), k=0.0, bone="Hips"),
        ellipsoid((-0.187, -0.041, 0.947), (0.0075, 0.0075, 0.0075), "brass", k=0.001, bone="Hips"),
    ]
    for side, s in (("Left", 1), ("Right", -1)):
        arm, fore, hand = f"{side}UpperArm", f"{side}LowerArm", f"{side}Hand"
        thigh, shin, foot = f"{side}UpperLeg", f"{side}LowerLeg", f"{side}Foot"
        x = s * 0.098
        P += [
            # Ear with a hollow, brow.
            ellipsoid((s * 0.108, 0.006, 1.557), (0.013, 0.023, 0.032), "skin", r=rot(12, 0, s * 18), k=0.008, bone="Head"),
            Prim(ellipsoid((s * 0.121, -0.004, 1.559), (0.0085, 0.013, 0.020), r=rot(12, 0, s * 18)).sdf, np.zeros(3), np.zeros(3), op="subtract", k=0.006),
            *chain([(s * 0.027, -0.1125, 1.6165), (s * 0.047, -0.108, 1.6215), (s * 0.067, -0.0945, 1.6135)], [0.0042, 0.0050, 0.0026], "hair", k=0.002, bone="Head"),
            # Shoulder, sleeve, rolled cuff, forearm.
            ellipsoid((s * 0.165, 0.0, 1.380), (0.066, 0.066, 0.064), "shirt", k=0.045, bone=arm),
            cone((s * 0.19, 0, 1.392), (s * 0.42, 0, 1.4), 0.056, 0.053, "shirt", k=0.03, bone=arm),
            band((s * 0.42, 0, 1.4), 0.0585, 0.0585, 0.019, 0.006, "shirt", r=rot(0, 90, 0), k=0.004, bone=arm),
            cone((s * 0.445, 0, 1.4), (s * 0.55, 0.002, 1.4), 0.044, 0.045, "skin", k=0.02, bone=fore),
            cone((s * 0.55, 0.002, 1.4), (s * 0.7, 0, 1.4), 0.045, 0.034, "skin", k=0.02, bone=fore),
            # Work glove: flared cuff, palm, four curled fingers and a thumb that close round a handle.
            cone((s * 0.742, 0, 1.405), (s * 0.7, 0, 1.4), 0.036, 0.0445, "glove", k=0.006, bone=hand),
            band((s * 0.697, 0, 1.4), 0.046, 0.046, 0.0075, 0.0045, "glove", r=rot(0, 90, 0), k=0.003, bone=hand),
            rbox((s * 0.766, 0, 1.4325), (0.037, 0.043, 0.0165), 0.0155, "glove", k=0.014, bone=hand),
            *chain([(s * 0.738, -0.030, 1.414), (s * 0.744, -0.040, 1.384), (s * 0.776, -0.041, 1.361)], [0.0165, 0.0142, 0.0115], "glove", k=0.007, bone=hand),
            # Leg, knee, turn-up.
            squashed(ellipsoid((s * 0.094, 0.0, 0.845), (0.098, 0.115, 0.13), "outfit", k=0.05, bone=thigh), 0.92),
            cone((x, 0, 0.82), (x, -0.004, 0.52), 0.089, 0.07, "outfit", k=0.03, bone=thigh),
            cone((x, -0.004, 0.5), (x, 0.004, 0.23), 0.069, 0.0665, "outfit", k=0.025, bone=shin),
            band((x, 0.004, 0.216), 0.0715, 0.0715, 0.021, 0.0065, "outfit", k=0.003, bone=shin),
            # Boot: shaft with a padded collar, instep, round toe, heel, welted sole, tongue.
            cone((x, 0.006, 0.2), (x, 0.004, 0.085), 0.057, 0.053, "boot", k=0.01, bone=shin),
            ellipsoid((s * 0.1, -0.022, 0.066), (0.054, 0.08, 0.05), "boot", k=0.03, bone=foot),
            ellipsoid((s * 0.103, -0.103, 0.05), (0.057, 0.068, 0.043), "boot", k=0.03, bone=foot),
            ellipsoid((s * 0.099, 0.035, 0.055), (0.048, 0.045, 0.048), "boot", k=0.02, bone=foot),
            *chain([(s * 0.099, -0.056, 0.105), (s * 0.099, -0.056, 0.15), (s * 0.098, -0.061, 0.187)], [0.02, 0.02, 0.0165], "boot", k=0.006, bone=foot),
        ]
        for j, y in enumerate((-0.0315, -0.0105, 0.0105, 0.0305)):
            reach = (0.0, 0.004, 0.002, -0.006)[j]
            P += chain([(s * 0.79, y, 1.4365), (s * (0.824 + reach), y, 1.426), (s * (0.829 + reach), y * 0.96, 1.394), (s * 0.8, y * 0.94, 1.3715)],
                       [0.0132, 0.0126, 0.0118, 0.0108], "glove", k=0.0035, bone=hand)
        # Sole follows the foot: a wide front, a narrow waist, a heel block.
        sole = [((s * 0.103, -0.098), 0.062, 0.076), ((s * 0.099, 0.022), 0.052, 0.062)]
        for (cx, cy), rx, ry in sole:
            P.append(_slab((cx, cy, 0.0165), rx, ry, 0.0115, "sole", k=0.012, bone=foot))
        P.append(rbox((s * 0.099, 0.032, 0.014), (0.045, 0.042, 0.014), 0.008, "sole", k=0.004, bone=foot))
        # Laces cross the tongue.
        for k, z in enumerate((0.098, 0.116, 0.134, 0.152, 0.17)):
            y = -0.077 if k else -0.082
            tilt = 0.007 * (-1) ** k
            P += chain([(s * 0.099 - 0.024, y + 0.012, z - tilt), (s * 0.099, y, z), (s * 0.099 + 0.024, y + 0.012, z + tilt)], [0.0036] * 3, "lace", bone=foot)
        # Strap buttons on the bib corners.
        P.append(ellipsoid((s * 0.084, -0.1205, 1.283), (0.0125, 0.006, 0.0125), "brass", r=rot(-14, 0, s * 26), k=0.001, bone="Chest"))
    for prim in P:
        prim.bone = prim.bone or "Head"

    def cover(p, n, noise):
        return smoothstep(0.001, -0.001, dungarees(p)) * on_trunk(p)
    paints = [
        Paint(lambda p, n, noise: on_trunk(p), "shirt"),
        Paint(cover, "outfit"),
        Paint(mirrored(lambda s: in_ellipsoid((s * 0.084, -0.1245, 1.283), (0.0135, 0.007, 0.0135), 0.001, rot(-14, 0, s * 26))), "brass"),
        Paint(mirrored(lambda s: both(in_ellipsoid((s * 0.06, -0.092, 1.523), (0.026, 0.03, 0.017), 0.009), facing((0, -1, 0), -0.2, 0.2))), "blush"),
        Paint(both(in_ellipsoid((0, -0.135, 1.543), (0.013, 0.012, 0.011), 0.006)), "blush"),
        # A soft lash line over each eye.
        Paint(mirrored(lambda s: both(in_ellipsoid((s * 0.0425, -0.1, 1.5765), (0.0193, 0.04, 0.0246), 0.0008), above(1.580, 0.003))), "ink"),
        Paint(both(in_ellipsoid((0, -0.108, 1.4925), (0.0135, 0.02, 0.0042), 0.0015), facing((0, -1, 0), 0.0, 0.3)), "lip"),
        Paint(smile(0, 1.4965, 0.0215, 16.0, 0.0034, -0.05), "ink"),
    ]
    eyes = [Eye(s * 0.0425, 1.573, 0.034, 0.044, depth=0.010, bone="Head") for s in (1, -1)]
    return Spec("player", 1.73, P, mats, paints, eyes, faces=13600, texture=2048, voxel=0.0034, own_soft=0.0016,
                template="humanoid", note="1.70 m Humanoid; dungarees recoloured per player (PLAYER_OUTFITS)",
                flow=_hair_flow, folds=folds, marks=marks, coat=0.8)


def _slab(c, rx, ry, half, mat, **kw) -> Prim:
    """A flat oval plate."""
    c, radii = np.asarray(c, dtype=float), np.array([rx, ry])

    def sdf(p):
        q = p - c
        k0 = np.linalg.norm(q[:, :2] / radii, axis=1)
        k1 = np.linalg.norm(q[:, :2] / radii ** 2, axis=1)
        d = np.stack([k0 * (k0 - 1) / np.maximum(k1, 1e-9) + 0.005, np.abs(q[:, 2]) - half + 0.005], axis=1)
        return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0) - 0.005
    m = np.array([rx, ry, half])
    return Prim(sdf, c - m, c + m, mat, **kw)
