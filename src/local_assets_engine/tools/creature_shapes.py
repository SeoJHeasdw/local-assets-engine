"""Signed-distance shapes for the creature kit: numpy only, no Blender.

Coordinates are Blender's: metres, +Z up, the creature faces -Y and its left side is +X.
Each piece is a list of primitives combined with smooth unions (clay-like joins), then
colour, gloss and surface detail come from the primitive that owns each surface point plus
paint layers. Eyes and glowing parts are separate meshes so the game can give them their own
material slots. `creature_build` turns these specs into meshes, textures and FBX files.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------- noise

class Noise:
    """Seeded 3D gradient noise in about [-1, 1], vectorised over (N, 3) points."""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        self.perm = np.tile(rng.permutation(256), 2).astype(np.int64)
        grad = rng.normal(size=(256, 3))
        self.grad = grad / np.linalg.norm(grad, axis=1, keepdims=True)

    def __call__(self, p: Array) -> Array:
        cell = np.floor(p)
        f = p - cell
        i = cell.astype(np.int64) & 255
        u = f * f * f * (f * (f * 6 - 15) + 10)
        perm = self.perm
        total = np.zeros(len(p))
        for dx in (0, 1):
            wx = u[:, 0] if dx else 1 - u[:, 0]
            for dy in (0, 1):
                wy = u[:, 1] if dy else 1 - u[:, 1]
                for dz in (0, 1):
                    wz = u[:, 2] if dz else 1 - u[:, 2]
                    h = perm[perm[perm[i[:, 0] + dx] + i[:, 1] + dy] + i[:, 2] + dz]
                    g = self.grad[h]
                    d = f - np.array([dx, dy, dz])
                    total += wx * wy * wz * np.einsum("ij,ij->i", g, d)
        return total * 1.8

    def fbm(self, p: Array, octaves: int = 4, gain: float = 0.5) -> Array:
        total = np.zeros(len(p))
        amp, norm = 1.0, 0.0
        for k in range(octaves):
            total += amp * self(p * (2.0 ** k) + k * 17.31)
            norm += amp
            amp *= gain
        return total / norm


# ---------------------------------------------------------------- math helpers

def rot(x: float = 0, y: float = 0, z: float = 0) -> Array:
    """Rotation matrix from XYZ Euler degrees (applied X, then Y, then Z)."""
    a, b, c = (math.radians(v) for v in (x, y, z))
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def smoothstep(lo: float, hi: float, x: Array) -> Array:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def smin(a: Array, b: Array, k: float) -> Array:
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a: Array, b: Array, k: float) -> Array:
    return -smin(-a, -b, k)


def srgb_to_linear(c: Array) -> Array:
    c = np.asarray(c, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def hex_color(h: str) -> Array:
    h = h.lstrip("#")
    return srgb_to_linear(np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]))


def unit(v) -> Array:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- primitives

@dataclass
class Prim:
    sdf: Callable[[Array], Array]
    lo: Array            # bounding box (with margin) for grid sizing
    hi: Array
    mat: str = ""        # surface role that colours what this primitive owns
    op: str = "union"    # union | subtract | intersect
    k: float = 0.0       # smooth blend radius (m)
    bone: str = ""       # player only: the bone that moves this part


def _local(p: Array, c, r: Array | None) -> Array:
    q = p - np.asarray(c, dtype=float)
    return q if r is None else q @ r


def ellipsoid(c, radii, mat="", r=None, **kw) -> Prim:
    radii = np.asarray(radii, dtype=float)

    def sdf(p):
        q = _local(p, c, r)
        k0 = np.linalg.norm(q / radii, axis=1)
        k1 = np.linalg.norm(q / (radii * radii), axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)

    m = radii.max()
    return Prim(sdf, np.asarray(c) - m, np.asarray(c) + m, mat, **kw)


def cone(a, b, ra, rb, mat="", **kw) -> Prim:
    """Round cone: a capsule whose radius goes from ra at a to rb at b."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ba = b - a
    l2 = float(ba @ ba)
    rr = ra - rb
    a2 = l2 - rr * rr
    il2 = 1.0 / l2

    def sdf(p):
        pa = p - a
        y = pa @ ba
        z = y - l2
        x2 = np.sum((pa * l2 - y[:, None] * ba) ** 2, axis=1)
        y2 = y * y * l2
        z2 = z * z * l2
        k = np.sign(rr) * rr * rr * x2
        far = np.sqrt(x2 + z2) * il2 - rb
        near = np.sqrt(x2 + y2) * il2 - ra
        side = (np.sqrt(np.maximum(x2 * a2 * il2, 0.0)) + y * rr) * il2 - ra
        return np.where(np.sign(z) * a2 * z2 > k, far, np.where(np.sign(y) * a2 * y2 < k, near, side))

    m = max(ra, rb)
    return Prim(sdf, np.minimum(a, b) - m, np.maximum(a, b) + m, mat, **kw)


def chain(points, radii, mat="", **kw) -> list[Prim]:
    return [cone(points[i], points[i + 1], radii[i], radii[i + 1], mat, **kw) for i in range(len(points) - 1)]


def torus(c, major, minor, mat="", r=None, **kw) -> Prim:
    """Ring in the local XY plane (axis local Z)."""

    def sdf(p):
        q = _local(p, c, r)
        ring = np.linalg.norm(q[:, :2], axis=1) - major
        return np.sqrt(ring * ring + q[:, 2] ** 2) - minor

    m = major + minor
    return Prim(sdf, np.asarray(c) - m, np.asarray(c) + m, mat, **kw)


def rbox(c, half, radius, mat="", r=None, **kw) -> Prim:
    half = np.asarray(half, dtype=float)

    def sdf(p):
        q = np.abs(_local(p, c, r)) - (half - radius)
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0) - radius

    m = float(np.linalg.norm(half))
    return Prim(sdf, np.asarray(c) - m, np.asarray(c) + m, mat, **kw)


def ground_cut(z: float = 0.0, k: float = 0.02) -> Prim:
    """Flattens everything below z (creatures sit on the ground)."""
    return Prim(lambda p: z - p[:, 2], np.array([-9, -9, -9.0]), np.array([9, 9, z]), op="intersect", k=k)


# ---------------------------------------------------------------- materials, paint, extras

@dataclass
class Mat:
    color: str
    color2: str | None = None   # second colour mixed in by low-frequency noise
    gloss: float = 0.25         # smoothness 0..1
    detail: str = "fur"         # fur | feather | moss | stone | smoke | smooth | skin | cloth | vine | leather
    vary: float = 0.08          # brightness variation
    metal: float = 0.0


@dataclass
class Paint:
    mask: Callable[[Array, Array, Noise], Array]
    mat: str


@dataclass
class Eye:
    x: float            # horizontal position on the face (m, +X is the creature's left)
    z: float            # height
    w: float            # width
    h: float            # height of the eye
    depth: float = 0.0  # bulge depth; 0 -> 0.35 * w
    tilt: float = 0.0   # degrees, + raises the outer corner
    glint: bool = True  # white catchlights (painted into the body texture)
    slot: str = "Eye"
    bone: str = ""


@dataclass
class Blob:
    """Separate smooth mesh in its own material slot (glowing tail tip)."""
    c: tuple
    radii: tuple
    slot: str = "Glow"
    bone: str = ""


@dataclass
class Spec:
    name: str
    height: float                   # intended height (m) incl. ears/crests, ground to top
    prims: list[Prim]
    mats: dict[str, Mat]
    paints: list[Paint] = field(default_factory=list)
    eyes: list[Eye] = field(default_factory=list)
    blobs: list[Blob] = field(default_factory=list)
    faces: int = 5000               # LOD0 body triangles (eyes and blobs come on top)
    texture: int = 1024
    voxel: float = 0.0              # 0 -> height / 230
    own_soft: float = 0.006         # how softly neighbouring primitive colours blend (m)
    template: str = "blob"          # ART_AND_AI body template (blob, biped_small, quadruped_small, floater, humanoid)
    note: str = ""

    def sdf(self, p: Array) -> Array:
        d = None
        for prim in self.prims:
            di = prim.sdf(p)
            if d is None:
                d = di
            elif prim.op == "union":
                d = smin(d, di, prim.k)
            elif prim.op == "subtract":
                d = smax(d, -di, prim.k)
            else:
                d = smax(d, di, prim.k)
        return d

    def bounds(self) -> tuple[Array, Array]:
        owned = [p for p in self.prims if p.op == "union"]
        lo = np.min([p.lo for p in owned], axis=0)
        hi = np.max([p.hi for p in owned], axis=0)
        lo[2] = max(lo[2], -0.02)
        pad = 0.04 * self.height
        return lo - pad, hi + pad


# Mask helpers: each returns a weight in [0, 1] for points p with unit normals n.

def in_ellipsoid(c, radii, soft=0.01, r=None):
    radii = np.asarray(radii, dtype=float)

    def mask(p, n, noise):
        q = _local(p, c, r) / radii
        d = (np.linalg.norm(q, axis=1) - 1.0) * radii.min()
        return 1.0 - smoothstep(-soft, soft, d)
    return mask


def facing(direction, lo=0.2, hi=0.6):
    direction = unit(direction)

    def mask(p, n, noise):
        return smoothstep(lo, hi, n @ direction)
    return mask


def noisy(scale, threshold, soft=0.08, offset=0.0):
    def mask(p, n, noise):
        return smoothstep(threshold - soft, threshold + soft, noise.fbm(p * scale + offset, 4))
    return mask


def above(z, soft=0.01):
    return lambda p, n, noise: smoothstep(z - soft, z + soft, p[:, 2])


def below(z, soft=0.01):
    return lambda p, n, noise: 1.0 - smoothstep(z - soft, z + soft, p[:, 2])


def smile(x0, z0, half_width, curve, thickness, y_max=0.0):
    """A curved mouth line painted on front-facing surface: z = z0 + curve * (x - x0)^2."""

    def mask(p, n, noise):
        dx = p[:, 0] - x0
        line = np.abs(p[:, 2] - (z0 + curve * dx * dx))
        across = 1.0 - smoothstep(half_width * 0.85, half_width, np.abs(dx))
        front = smoothstep(0.3, 0.6, -n[:, 1]) * (p[:, 1] < y_max)
        return (1.0 - smoothstep(thickness * 0.5, thickness, line)) * across * front
    return mask


def both(*masks):
    def mask(p, n, noise):
        out = np.ones(len(p))
        for m in masks:
            out = out * m(p, n, noise)
        return out
    return mask


def either(*masks):
    def mask(p, n, noise):
        out = np.zeros(len(p))
        for m in masks:
            out = np.maximum(out, m(p, n, noise))
        return out
    return mask


def mirrored(make):
    """Mask built for the +X side, applied to both sides."""
    right, left = make(1), make(-1)
    return either(right, left)


# ---------------------------------------------------------------- creatures

def lumbo() -> Spec:
    """Chubby legless worker that stacks stone walls: grey-brown with a moss cap, a stone slab on its back."""
    mats = {
        "fur": Mat("#8d7f70", "#84766a", 0.18, "fur", 0.04),
        "belly": Mat("#c6b8a3", None, 0.2, "fur", 0.03),
        "moss": Mat("#6f8b3a", "#86a043", 0.08, "moss", 0.14),
        "leaf": Mat("#8cb04c", None, 0.3, "smooth", 0.05),
        "stone": Mat("#a49d93", "#968f86", 0.3, "stone", 0.12),
        "blush": Mat("#d9907f", None, 0.25, "fur", 0.02),
        "ink": Mat("#3b2b24", None, 0.3, "smooth", 0.0),
    }
    prims = [
        ellipsoid((0, 0, 0.33), (0.31, 0.285, 0.335), "fur"),
        ellipsoid((0, 0.0, 0.17), (0.335, 0.31, 0.17), "fur", k=0.12),
        ellipsoid((0.315, -0.06, 0.25), (0.085, 0.08, 0.11), "fur", r=rot(0, -25, 0), k=0.05),
        ellipsoid((-0.315, -0.06, 0.25), (0.085, 0.08, 0.11), "fur", r=rot(0, 25, 0), k=0.05),
        # Moss cushion with a flat stone slab and a pebble pressed into it.
        ellipsoid((0, 0.235, 0.39), (0.2, 0.09, 0.17), "moss", k=0.04),
        rbox((0.0, 0.31, 0.45), (0.16, 0.065, 0.14), 0.05, "stone", r=rot(-14, 0, 8), k=0.004),
        rbox((-0.07, 0.29, 0.28), (0.075, 0.05, 0.055), 0.03, "stone", r=rot(0, 10, -20), k=0.004),
        # Moss cap with a two-leaf sprout.
        ellipsoid((0, -0.02, 0.655), (0.11, 0.095, 0.05), "moss", k=0.04),
        ellipsoid((0.08, 0.05, 0.63), (0.07, 0.065, 0.04), "moss", k=0.03),
        ellipsoid((-0.07, 0.07, 0.625), (0.065, 0.06, 0.035), "moss", k=0.03),
        *chain([(0.0, 0.0, 0.69), (0.005, 0.0, 0.74)], [0.009, 0.007], "leaf", k=0.008),
        ellipsoid((0.04, 0.0, 0.75), (0.042, 0.016, 0.012), "leaf", r=rot(0, -28, 0), k=0.004),
        ellipsoid((-0.032, 0.002, 0.755), (0.036, 0.015, 0.011), "leaf", r=rot(0, 30, 0), k=0.004),
        ground_cut(),
    ]

    def cap(p, n, noise):
        edge = 0.5 + 0.035 * noise.fbm(p * 12.0 + 4.0, 3)
        return smoothstep(edge - 0.015, edge + 0.015, p[:, 2]) * smoothstep(0.0, 0.3, n[:, 2] + 0.15 * (p[:, 1] > 0.1))

    paints = [
        Paint(both(in_ellipsoid((0, -0.25, 0.24), (0.21, 0.16, 0.2), 0.015), facing((0, -1, 0), 0.0, 0.4)), "belly"),
        Paint(cap, "moss"),
        Paint(mirrored(lambda s: in_ellipsoid((s * 0.175, -0.255, 0.355), (0.05, 0.04, 0.032), 0.01)), "blush"),
        Paint(smile(0, 0.345, 0.032, 14.0, 0.008), "ink"),
    ]
    eyes = [Eye(s * 0.1, 0.425, 0.074, 0.09) for s in (1, -1)]
    return Spec("lumbo", 0.76, prims, mats, paints, eyes, faces=5400, template="blob",
                note="0.70 m body (0.76 m with the sprout), legless worker; stone slab on a moss cushion on its back")


def glimmer() -> Spec:
    """Small legless lavender blob with a curled tail whose tip glows like a firefly."""
    mats = {
        "fur": Mat("#b7a2d8", "#ab97cf", 0.25, "fur", 0.04),
        "cream": Mat("#f3e8d2", None, 0.25, "fur", 0.03),
        "blush": Mat("#e6a2b8", None, 0.25, "fur", 0.02),
        "ink": Mat("#3b2b38", None, 0.3, "smooth", 0.0),
    }
    tail = chain([(0, 0.13, 0.1), (0, 0.245, 0.15), (0, 0.31, 0.27), (0, 0.28, 0.39), (0, 0.2, 0.45)],
                 [0.065, 0.048, 0.036, 0.029, 0.025], "fur", k=0.03)
    prims = [
        ellipsoid((0, 0, 0.175), (0.19, 0.175, 0.175), "fur"),
        *tail,
        # Cream collar where the glowing bulb sits; its axis follows the end of the tail.
        torus((0, 0.196, 0.453), 0.024, 0.011, "cream", r=rot(53, 0, 0), k=0.006),
        *chain([(0.05, -0.03, 0.32), (0.085, -0.06, 0.39)], [0.014, 0.009], "fur", k=0.02),
        *chain([(-0.05, -0.03, 0.32), (-0.085, -0.06, 0.39)], [0.014, 0.009], "fur", k=0.02),
        ellipsoid((0.088, -0.063, 0.398), (0.02, 0.02, 0.02), "cream", k=0.004),
        ellipsoid((-0.088, -0.063, 0.398), (0.02, 0.02, 0.02), "cream", k=0.004),
        ground_cut(),
    ]
    paints = [
        Paint(both(in_ellipsoid((0, -0.16, 0.15), (0.13, 0.09, 0.115), 0.012), facing((0, -1, 0), -0.1, 0.3)), "cream"),
        Paint(mirrored(lambda s: in_ellipsoid((s * 0.118, -0.14, 0.17), (0.036, 0.03, 0.024), 0.008)), "blush"),
        Paint(smile(0, 0.163, 0.02, 22.0, 0.006), "ink"),
    ]
    eyes = [Eye(s * 0.072, 0.215, 0.058, 0.07) for s in (1, -1)]
    blobs = [Blob((0, 0.164, 0.479), (0.05, 0.05, 0.056))]
    return Spec("glimmer", 0.54, prims, mats, paints, eyes, blobs, faces=4600, template="blob",
                note="0.50 m legless; glowing tail tip in its own material slot")


def peeper() -> Spec:
    """Round two-legged bird with a little bell-shaped crest."""
    mats = {
        "feather": Mat("#7f97b8", "#7690b3", 0.22, "feather", 0.04),
        "wing": Mat("#5f78a0", None, 0.22, "feather", 0.04),
        "belly": Mat("#f2cfa2", None, 0.22, "feather", 0.04),
        "bell": Mat("#e2b24f", "#d6a443", 0.55, "smooth", 0.04),
        "beak": Mat("#e98f58", None, 0.45, "smooth", 0.02),
        "blush": Mat("#ee9d93", None, 0.25, "feather", 0.02),
    }
    prims = [
        ellipsoid((0, 0, 0.225), (0.17, 0.16, 0.168), "feather"),
        ellipsoid((0.162, 0.035, 0.205), (0.028, 0.09, 0.055), "wing", r=rot(-30, 0, 8), k=0.02),
        ellipsoid((-0.162, 0.035, 0.205), (0.028, 0.09, 0.055), "wing", r=rot(-30, 0, -8), k=0.02),
        ellipsoid((0, 0.17, 0.2), (0.055, 0.065, 0.02), "wing", r=rot(-35, 0, 0), k=0.02),
        *chain([(0, -0.152, 0.255), (0, -0.188, 0.25)], [0.026, 0.01], "beak", k=0.008),
        # Bell crest: stem, flared skirt, rim, dome and knob.
        *chain([(0, 0.0, 0.37), (0, 0.003, 0.4)], [0.013, 0.013], "bell", k=0.012),
        cone((0, 0.004, 0.402), (0, 0.004, 0.445), 0.05, 0.032, "bell", k=0.004),
        torus((0, 0.004, 0.402), 0.05, 0.01, "bell", k=0.004),
        ellipsoid((0, 0.004, 0.447), (0.034, 0.034, 0.03), "bell", k=0.01),
        ellipsoid((0, 0.004, 0.483), (0.012, 0.012, 0.012), "bell", k=0.005),
    ]
    for s in (1, -1):
        prims += chain([(s * 0.06, 0.0, 0.09), (s * 0.065, -0.01, 0.022)], [0.014, 0.012], "beak", k=0.01)
        for toe in (-0.025, 0.0, 0.025):
            prims += chain([(s * 0.065, -0.01, 0.014), (s * 0.065 + toe, -0.055, 0.01)], [0.011, 0.008], "beak", k=0.006)
    paints = [
        Paint(both(in_ellipsoid((0, -0.13, 0.2), (0.13, 0.09, 0.13), 0.012), facing((0, -1, 0), -0.15, 0.25)), "belly"),
        Paint(mirrored(lambda s: in_ellipsoid((s * 0.105, -0.13, 0.235), (0.034, 0.03, 0.022), 0.008)), "blush"),
        # A dark slot across the bell skirt so it reads as a bell.
        Paint(both(in_ellipsoid((0, -0.04, 0.418), (0.012, 0.03, 0.01), 0.003)), "wing"),
    ]
    eyes = [Eye(s * 0.07, 0.29, 0.052, 0.064) for s in (1, -1)]
    return Spec("peeper", 0.5, prims, mats, paints, eyes, faces=4800, template="biped_small",
                note="0.45 m body (0.50 m with the crest), two-legged bird; bell-shaped crest")


def thornling() -> Spec:
    """Round four-legged hedgehog-like friend with tufts of blunt rounded spines."""
    mats = {
        "fur": Mat("#a8896a", "#a08262", 0.18, "fur", 0.04),
        "cream": Mat("#ecdcc0", None, 0.22, "fur", 0.03),
        "quill": Mat("#5d4434", "#54402f", 0.3, "smooth", 0.06),
        "tip": Mat("#dcc39b", None, 0.35, "smooth", 0.03),
        "feet": Mat("#87684f", None, 0.2, "fur", 0.03),
        "ink": Mat("#2f231d", None, 0.4, "smooth", 0.0),
        "blush": Mat("#df9a88", None, 0.25, "fur", 0.02),
    }
    body_c = np.array([0, 0.02, 0.215])
    radii = np.array([0.2, 0.22, 0.17])
    prims = [
        ellipsoid(body_c, radii, "fur"),
        ellipsoid((0, -0.165, 0.2), (0.115, 0.095, 0.095), "cream", k=0.05),
        ellipsoid((0, -0.25, 0.205), (0.03, 0.025, 0.024), "cream", k=0.02),
        ellipsoid((0.115, -0.075, 0.335), (0.04, 0.025, 0.035), "fur", r=rot(0, -20, 0), k=0.02),
        ellipsoid((-0.115, -0.075, 0.335), (0.04, 0.025, 0.035), "fur", r=rot(0, 20, 0), k=0.02),
    ]
    for s in (1, -1):
        for y in (-0.09, 0.12):
            prims.append(cone((s * 0.11, y, 0.08), (s * 0.115, y - 0.01, 0.025), 0.04, 0.035, "feet", k=0.03))
    # Spine tufts: centres spread evenly over the upper back, three blunt spines per tuft.
    rng = np.random.default_rng(7)
    golden = math.pi * (3 - math.sqrt(5))
    tufts = []
    for i in range(80):
        zz = 1 - (i + 0.5) / 80 * 2
        rad = math.sqrt(1 - zz * zz)
        d = np.array([math.cos(golden * i) * rad, math.sin(golden * i) * rad, zz])
        if d[2] > -0.05 and d[1] > -0.2:
            tufts.append(d)
    lengths = []
    for d in tufts:
        base_dir = unit(d / radii)
        side = unit(np.cross(base_dir, [0, 0, 1.0]) + 1e-6)
        up = np.cross(side, base_dir)
        for j in range(3):
            a = j * 2 * math.pi / 3 + rng.uniform(0, 1)
            spread = unit(base_dir + 0.3 * (math.cos(a) * side + math.sin(a) * up))
            base = body_c + d * radii * 0.84 + 0.018 * (math.cos(a) * side + math.sin(a) * up)
            length = rng.uniform(0.065, 0.085)
            lengths.append(length)
            prims.append(cone(base, base + spread * length, 0.028, 0.014, "quill", k=0.012))

    def tips(p, n, noise):
        r = np.linalg.norm((p - body_c) / radii, axis=1)
        return smoothstep(1.2, 1.32, r)

    paints = [
        Paint(tips, "tip"),
        Paint(in_ellipsoid((0, -0.272, 0.21), (0.026, 0.02, 0.02), 0.005), "ink"),
        Paint(mirrored(lambda s: in_ellipsoid((s * 0.085, -0.225, 0.19), (0.03, 0.025, 0.02), 0.008)), "blush"),
        Paint(smile(0, 0.168, 0.022, 26.0, 0.006), "ink"),
    ]
    eyes = [Eye(s * 0.062, 0.252, 0.046, 0.057) for s in (1, -1)]
    return Spec("thornling", 0.5, prims + [ground_cut(0.0, 0.01)], mats, paints, eyes, faces=6500, template="blob",
                note="0.50 m four small legs; tufts of blunt spines")


def mossbun() -> Spec:
    """Small four-legged rabbit (the pet) with a moss saddle and sprouts on its back."""
    mats = {
        "fur": Mat("#dbc9a8", "#d3c19f", 0.18, "fur", 0.04),
        "cream": Mat("#f5ecdc", None, 0.2, "fur", 0.02),
        "inner": Mat("#e6a7a2", None, 0.25, "fur", 0.02),
        "moss": Mat("#728f3c", "#8ea548", 0.08, "moss", 0.14),
        "leaf": Mat("#8cb14f", None, 0.3, "smooth", 0.05),
        "ink": Mat("#3b2b24", None, 0.3, "smooth", 0.0),
    }
    prims = [
        ellipsoid((0, 0.05, 0.155), (0.16, 0.19, 0.15), "fur"),
        ellipsoid((0, -0.085, 0.27), (0.13, 0.12, 0.115), "fur", k=0.07),
        ellipsoid((0.055, -0.045, 0.405), (0.036, 0.026, 0.1), "fur", r=rot(-10, 14, 0), k=0.03),
        ellipsoid((-0.055, -0.045, 0.405), (0.036, 0.026, 0.1), "fur", r=rot(-10, -14, 0), k=0.03),
        ellipsoid((0.06, -0.125, 0.035), (0.035, 0.05, 0.035), "fur", k=0.03),
        ellipsoid((-0.06, -0.125, 0.035), (0.035, 0.05, 0.035), "fur", k=0.03),
        ellipsoid((0.11, 0.065, 0.032), (0.045, 0.085, 0.032), "fur", k=0.03),
        ellipsoid((-0.11, 0.065, 0.032), (0.045, 0.085, 0.032), "fur", k=0.03),
        ellipsoid((0, 0.235, 0.12), (0.047, 0.045, 0.045), "cream", k=0.02),
        # Moss saddle with two sprout leaves.
        ellipsoid((0, 0.085, 0.255), (0.12, 0.13, 0.05), "moss", r=rot(15, 0, 0), k=0.03),
        *chain([(0.0, 0.07, 0.29), (0.01, 0.075, 0.335)], [0.007, 0.006], "leaf", k=0.006),
        ellipsoid((0.034, 0.07, 0.345), (0.034, 0.013, 0.01), "leaf", r=rot(0, -25, 10), k=0.004),
        ellipsoid((-0.014, 0.08, 0.348), (0.03, 0.012, 0.009), "leaf", r=rot(0, 25, -15), k=0.004),
        ground_cut(0.0, 0.01),
    ]
    paints = [
        Paint(both(in_ellipsoid((0.055, -0.07, 0.42), (0.022, 0.03, 0.08), 0.01, rot(-10, 14, 0)), facing((0, -1, 0), 0.0, 0.4)), "inner"),
        Paint(both(in_ellipsoid((-0.055, -0.07, 0.42), (0.022, 0.03, 0.08), 0.01, rot(-10, -14, 0)), facing((0, -1, 0), 0.0, 0.4)), "inner"),
        Paint(both(in_ellipsoid((0, -0.19, 0.245), (0.065, 0.05, 0.045), 0.01), facing((0, -1, 0), 0.0, 0.4)), "cream"),
        Paint(both(in_ellipsoid((0, -0.07, 0.12), (0.1, 0.1, 0.1), 0.02), facing((0, -1, 0), 0.0, 0.4)), "cream"),
        Paint(both(in_ellipsoid((0, 0.09, 0.25), (0.15, 0.17, 0.09), 0.02), noisy(16, -0.25, 0.15)), "moss"),
        Paint(in_ellipsoid((0, -0.203, 0.267), (0.014, 0.01, 0.01), 0.004), "inner"),
        Paint(smile(0, 0.236, 0.018, 30.0, 0.005), "ink"),
    ]
    eyes = [Eye(s * 0.058, 0.3, 0.047, 0.057) for s in (1, -1)]
    return Spec("mossbun", 0.51, prims, mats, paints, eyes, faces=5200, template="quadruped_small",
                note="0.50 m four-legged rabbit pet; moss saddle")


def bramblehog() -> Spec:
    """Small daytime boar in vine armour with angry eyes."""
    mats = {
        "fur": Mat("#6a4c39", "#634634", 0.16, "fur", 0.05),
        "mane": Mat("#3f2c22", None, 0.18, "fur", 0.04),
        "snout": Mat("#8c6153", None, 0.3, "skin", 0.03),
        "tusk": Mat("#efe4c9", None, 0.45, "smooth", 0.02),
        "vine": Mat("#566a35", "#66773b", 0.25, "vine", 0.1),
        "thorn": Mat("#3e2f23", None, 0.4, "smooth", 0.04),
        "leaf": Mat("#7c9a43", None, 0.3, "smooth", 0.05),
        "hoof": Mat("#2e2420", None, 0.3, "smooth", 0.02),
        "ink": Mat("#251a15", None, 0.4, "smooth", 0.0),
    }
    body_c = np.array([0, 0.07, 0.4])
    body_r = np.array([0.26, 0.4, 0.25])
    prims = [
        ellipsoid(body_c, body_r, "fur"),
        ellipsoid((0, -0.31, 0.38), (0.2, 0.18, 0.18), "fur", k=0.08),
        *chain([(0, -0.43, 0.34), (0, -0.53, 0.325)], [0.09, 0.078], "snout", k=0.03),
        # Heavy brows, low at the inner end.
        ellipsoid((0.077, -0.42, 0.468), (0.066, 0.034, 0.024), "mane", r=rot(0, -28, 0), k=0.012),
        ellipsoid((-0.077, -0.42, 0.468), (0.066, 0.034, 0.024), "mane", r=rot(0, 28, 0), k=0.012),
        ellipsoid((0.14, -0.28, 0.53), (0.05, 0.025, 0.07), "fur", r=rot(0, -30, 0), k=0.02),
        ellipsoid((-0.14, -0.28, 0.53), (0.05, 0.025, 0.07), "fur", r=rot(0, 30, 0), k=0.02),
        *chain([(0, 0.46, 0.43), (0.02, 0.51, 0.48), (0.0, 0.5, 0.53)], [0.025, 0.02, 0.015], "fur", k=0.02),
    ]
    for s in (1, -1):
        prims += chain([(s * 0.078, -0.48, 0.29), (s * 0.1, -0.53, 0.33), (s * 0.09, -0.535, 0.38)],
                       [0.019, 0.013, 0.005], "tusk", k=0.006)
        for y in (-0.16, 0.28):
            prims.append(cone((s * 0.14, y, 0.25), (s * 0.14, y - 0.01, 0.03), 0.075, 0.058, "fur", k=0.05))
    # Bristle mane along the spine.
    for i, t in enumerate(np.linspace(-0.25, 0.32, 9)):
        z = body_c[2] + body_r[2] * math.sqrt(max(1 - ((t - body_c[1]) / body_r[1]) ** 2, 0.0)) - 0.02
        base = np.array([0.0, t, z])
        tip = base + np.array([0.0, 0.05, 0.07 + 0.015 * (i % 2)])
        prims.append(cone(base, tip, 0.04, 0.008, "mane", k=0.02))
    # Two crossing vine coils wrap the body; thorns and leaves sit on the upper turns.
    rng = np.random.default_rng(11)
    for phase in (0.0, math.pi):
        pts, rads = [], []
        for u in np.linspace(0.0, 1.0, 22):
            y = -0.17 + 0.47 * u
            a = phase + 2 * math.pi * 1.25 * u
            t = (y - body_c[1]) / body_r[1]
            scale = math.sqrt(max(1 - t * t, 0.05))
            pts.append(body_c + np.array([math.cos(a) * body_r[0] * scale * 1.02, y - body_c[1],
                                          math.sin(a) * body_r[2] * scale * 1.02]))
            rads.append(0.021)
        prims += chain(pts, rads, "vine", k=0.012)
        for j in range(2, len(pts) - 1, 3):
            out = unit(pts[j] - np.array([0, pts[j][1], body_c[2]]))
            if out[2] < -0.2:
                continue
            tip = pts[j] + unit(out + np.array([0, 0.25, 0.2])) * rng.uniform(0.055, 0.075)
            prims.append(cone(pts[j], tip, 0.019, 0.004, "thorn", k=0.006))
        for j in (5, 15):
            out = unit(pts[j] - np.array([0, pts[j][1], body_c[2]]))
            prims.append(ellipsoid(pts[j] + out * 0.018, (0.042, 0.022, 0.012), "leaf",
                                   r=rot(0, 0, math.degrees(math.atan2(out[1], out[0]))) @ rot(70, 0, 0), k=0.004))
    prims.append(ground_cut(0.0, 0.01))
    paints = [
        Paint(below(0.05, 0.012), "hoof"),
        Paint(mirrored(lambda s: in_ellipsoid((s * 0.032, -0.6, 0.33), (0.015, 0.012, 0.022), 0.004)), "ink"),
    ]
    eyes = [Eye(s * 0.08, 0.435, 0.054, 0.046, tilt=18) for s in (1, -1)]
    return Spec("bramblehog", 0.8, prims, mats, paints, eyes, faces=6800, template="quadruped_small",
                note="0.80 m daytime enemy; crossing vine coils with thorns; bristle mane; angry brows")


def _smoke_mats(extra: dict | None = None) -> dict[str, Mat]:
    mats = {
        "smoke": Mat("#141118", "#1c1726", 0.06, "smoke", 0.06),
        "deep": Mat("#251f35", "#2e2543", 0.08, "smoke", 0.06),
    }
    mats.update(extra or {})
    return mats


def nightling() -> Spec:
    """Floating lump of black smoke with two glowing eyes. No mouth, no gore."""
    prims = [
        ellipsoid((0, 0, 0.84), (0.36, 0.32, 0.44), "smoke"),
        ellipsoid((0, -0.02, 1.14), (0.3, 0.28, 0.25), "smoke", k=0.15),
        *chain([(0, 0.02, 0.6), (0.03, 0.06, 0.25), (0.08, 0.1, 0.06), (0.04, 0.08, 0.005)],
               [0.3, 0.16, 0.06, 0.025], "smoke", k=0.12),
    ]
    for s in (1, -1):
        # Arms of smoke, flame-like tufts on the head, and trailing wisps below.
        prims += chain([(s * 0.3, -0.02, 0.86), (s * 0.44, -0.09, 0.68), (s * 0.48, -0.13, 0.58)],
                       [0.095, 0.055, 0.03], "smoke", k=0.08)
        prims += chain([(s * 0.12, 0.02, 1.28), (s * 0.2, 0.04, 1.43), (s * 0.25, 0.1, 1.5)],
                       [0.09, 0.045, 0.012], "smoke", k=0.07)
        prims += chain([(s * 0.13, 0.05, 0.4), (s * 0.22, 0.12, 0.2), (s * 0.18, 0.2, 0.06)],
                       [0.08, 0.04, 0.012], "smoke", k=0.07)
    paints = [Paint(either(below(0.45, 0.2), noisy(4, 0.25, 0.2)), "deep")]
    eyes = [Eye(s * 0.11, 1.12, 0.1, 0.068, tilt=8, glint=False) for s in (1, -1)]
    return Spec("nightling", 1.5, prims, _smoke_mats(), paints, eyes, faces=6000, own_soft=0.03,
                template="floater", note="1.40 m floating smoke (1.50 m with the head tufts); eyes in the Eye slot glow in game")


def night_giant() -> Spec:
    """Base mesh of the final-night giant (the game scales it 2.6x): hunched, long arms, shadow mane and horns."""
    mats = _smoke_mats({"horn": Mat("#2f2838", "#3b3248", 0.35, "smooth", 0.05)})
    prims = [
        ellipsoid((0, 0.05, 0.8), (0.46, 0.38, 0.46), "smoke"),
        ellipsoid((0, 0.08, 1.1), (0.5, 0.34, 0.25), "smoke", k=0.16),
        ellipsoid((0, -0.22, 1.08), (0.24, 0.23, 0.21), "smoke", k=0.12),
        *chain([(0, 0.05, 0.5), (0.03, 0.12, 0.2), (0.0, 0.16, 0.03)], [0.36, 0.14, 0.05], "smoke", k=0.12),
    ]
    for s in (1, -1):
        prims += chain([(s * 0.42, 0.0, 1.08), (s * 0.55, -0.12, 0.75), (s * 0.57, -0.22, 0.45)],
                       [0.15, 0.11, 0.085], "smoke", k=0.1)
        prims.append(ellipsoid((s * 0.57, -0.25, 0.38), (0.11, 0.1, 0.1), "smoke", k=0.06))
        prims += chain([(s * 0.13, -0.2, 1.22), (s * 0.25, -0.2, 1.36), (s * 0.3, -0.27, 1.48), (s * 0.27, -0.35, 1.55)],
                       [0.055, 0.04, 0.025, 0.008], "horn", k=0.02)
    # Shadow mane: flame-like tufts along the neck and back, sweeping backwards.
    for i, (x, y, z, length) in enumerate(((0, -0.05, 1.29, 0.26), (0, 0.08, 1.33, 0.34), (0, 0.22, 1.27, 0.36),
                                           (0, 0.34, 1.12, 0.3), (0.16, 0.12, 1.28, 0.24), (-0.16, 0.12, 1.28, 0.24),
                                           (0.3, 0.12, 1.2, 0.2), (-0.3, 0.12, 1.2, 0.2))):
        base = np.array([x, y, z])
        d = unit([x * 0.8, 0.75, 0.7])
        mid = base + d * length * 0.5 + np.array([0, -0.02, 0.05])
        prims += chain([base, mid, base + d * length + np.array([0, 0.06, 0.0])], [0.08, 0.045, 0.01], "deep", k=0.06)
    paints = [Paint(either(below(0.45, 0.2), noisy(3.5, 0.3, 0.2)), "deep")]
    eyes = [Eye(s * 0.1, 1.11, 0.1, 0.064, tilt=16, glint=False) for s in (1, -1)]
    return Spec("night_giant", 1.6, prims, mats, paints, eyes, faces=7500, own_soft=0.03,
                template="floater", note="base mesh 1.6 m; the game draws it at visualScale 2.6")


CREATURES: dict[str, Callable[[], Spec]] = {
    "lumbo": lumbo, "glimmer": glimmer, "peeper": peeper, "thornling": thornling, "mossbun": mossbun,
    "bramblehog": bramblehog, "nightling": nightling, "night_giant": night_giant,
}


# ---------------------------------------------------------------- player

# T-pose skeleton (Unity Humanoid names). head, tail, parent.
# Unity's Humanoid auto-map takes all 22 bones only with two chest bones: with one, Chest and UpperChest land on
# the same joint and neither maps (Unity 6000.7, 2026-12-12).
PLAYER_BONES: dict[str, tuple[tuple, tuple, str]] = {
    "Hips": ((0, 0, 0.93), (0, 0, 1.03), ""),
    "Spine": ((0, 0, 1.03), (0, 0, 1.18), "Hips"),
    "Chest": ((0, 0, 1.18), (0, 0, 1.27), "Spine"),
    "UpperChest": ((0, 0, 1.27), (0, 0, 1.36), "Chest"),
    "Neck": ((0, 0, 1.36), (0, 0, 1.465), "UpperChest"),
    "Head": ((0, 0, 1.465), (0, 0, 1.7), "Neck"),
}
for _side, _s in (("Left", 1), ("Right", -1)):
    PLAYER_BONES.update({
        f"{_side}Shoulder": ((_s * 0.035, 0, 1.36), (_s * 0.17, 0, 1.4), "UpperChest"),
        f"{_side}UpperArm": ((_s * 0.17, 0, 1.4), (_s * 0.455, 0, 1.4), f"{_side}Shoulder"),
        f"{_side}LowerArm": ((_s * 0.455, 0, 1.4), (_s * 0.715, 0, 1.4), f"{_side}UpperArm"),
        f"{_side}Hand": ((_s * 0.715, 0, 1.4), (_s * 0.83, 0, 1.4), f"{_side}LowerArm"),
        f"{_side}UpperLeg": ((_s * 0.098, 0, 0.92), (_s * 0.098, 0, 0.49), "Hips"),
        f"{_side}LowerLeg": ((_s * 0.098, 0, 0.49), (_s * 0.098, 0.005, 0.095), f"{_side}UpperLeg"),
        f"{_side}Foot": ((_s * 0.098, 0.005, 0.095), (_s * 0.098, -0.105, 0.03), f"{_side}LowerLeg"),
        f"{_side}Toes": ((_s * 0.098, -0.105, 0.03), (_s * 0.098, -0.175, 0.03), f"{_side}Foot"),
    })

PLAYER_OUTFITS = {"a": "#4f7fbf", "b": "#c4574c", "c": "#5c9b54", "d": "#d6a537"}


def player_weight_splits(p: Array) -> list[tuple[str, str, Array]]:
    """Share of each vertex's weight a bone hands to a child that carries no SDF part (Blender coordinates).

    Unity's Humanoid auto-map skips bones without skin weight. The upper torso goes to UpperChest, the top of
    the shoulders to the shoulder bones and the boot fronts to the toes. Order matters: UpperChest hands on
    what it got from Chest.
    """
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    splits = [("Chest", "UpperChest", smoothstep(1.24, 1.30, z))]
    for side, s in (("Left", 1), ("Right", -1)):
        splits.append(("UpperChest", f"{side}Shoulder", smoothstep(0.07, 0.11, s * x) * smoothstep(1.30, 1.34, z)))
        splits.append((f"{side}Foot", f"{side}Toes", smoothstep(0.095, 0.115, -y)))
    return splits


def split_player_weights(w: Array, p: Array, limit: int = 4, floor: float = 0.01) -> Array:
    """Hand weight to the unposed children of player_weight_splits without changing any current pose.

    w: (vertices, PLAYER_BONES) with at most `limit` entries above `floor` per row. No take rotates these
    children against their parents, so moving weight between the two leaves every pose as it was. Where a
    split would add an influence past `limit`, or leave a share at or under `floor` (dropped on export),
    the whole share goes to the side with the larger part instead.
    """
    bones = list(PLAYER_BONES)
    w = w.copy()
    for src, dst, f in player_weight_splits(p):
        i, j = bones.index(src), bones.index(dst)
        moved = w[:, i] * f
        kept = w[:, i] - moved
        count = ((w > floor).sum(axis=1) - (w[:, i] > floor) - (w[:, j] > floor)
                 + (kept > floor) + (w[:, j] + moved > floor))
        snap = (count > limit) | (kept <= floor) | (moved <= floor)
        moved = np.where(snap, np.where(f >= 0.5, w[:, i], 0.0), moved)
        w[:, i] -= moved
        w[:, j] += moved
    return w


def player() -> Spec:
    """1.7 m worker in a shirt and dungarees. The dungarees are a light grey region recoloured per player."""
    mats = {
        "skin": Mat("#e8b896", "#e3b08e", 0.3, "skin", 0.02),
        "hair": Mat("#4b3426", "#3f2b1f", 0.35, "fur", 0.06),
        "shirt": Mat("#efe6d3", None, 0.15, "cloth", 0.03),
        "outfit": Mat("#c8c8c8", None, 0.18, "cloth", 0.04),
        "boot": Mat("#6b4a33", "#62432e", 0.35, "leather", 0.05),
        "sole": Mat("#2f2722", None, 0.25, "smooth", 0.02),
        "glove": Mat("#b98b5c", None, 0.3, "leather", 0.04),
        "belt": Mat("#4b3426", None, 0.35, "leather", 0.03),
        "brass": Mat("#d2a95a", None, 0.6, "smooth", 0.02, metal=0.8),
        "ink": Mat("#3a2820", None, 0.3, "smooth", 0.0),
        "blush": Mat("#e59b86", None, 0.3, "skin", 0.02),
    }
    P: list[Prim] = []
    P += [
        ellipsoid((0, 0.0, 0.94), (0.178, 0.125, 0.12), "outfit", bone="Hips"),
        cone((0, 0.0, 1.0), (0, 0.0, 1.17), 0.158, 0.166, "outfit", k=0.04, bone="Spine"),
        ellipsoid((0, 0.008, 1.26), (0.2, 0.13, 0.162), "shirt", k=0.05, bone="Chest"),
        cone((0, 0.0, 1.35), (0, 0.0, 1.47), 0.055, 0.052, "skin", k=0.02, bone="Neck"),
        ellipsoid((0, -0.005, 1.566), (0.111, 0.119, 0.132), "skin", k=0.03, bone="Head"),
        ellipsoid((0, -0.035, 1.5), (0.08, 0.08, 0.058), "skin", k=0.04, bone="Head"),
        ellipsoid((0, -0.122, 1.553), (0.017, 0.022, 0.024), "skin", k=0.012, bone="Head"),
        ellipsoid((0.112, 0.0, 1.56), (0.02, 0.03, 0.038), "skin", k=0.012, bone="Head"),
        ellipsoid((-0.112, 0.0, 1.56), (0.02, 0.03, 0.038), "skin", k=0.012, bone="Head"),
        # Hair: a cap over the skull, fringe clumps and a soft tuft at the crown.
        ellipsoid((0, 0.02, 1.618), (0.123, 0.13, 0.108), "hair", k=0.012, bone="Head"),
        ellipsoid((0, 0.045, 1.555), (0.117, 0.105, 0.11), "hair", k=0.015, bone="Head"),
        ellipsoid((-0.045, -0.095, 1.662), (0.06, 0.038, 0.032), "hair", r=rot(-20, 0, 15), k=0.01, bone="Head"),
        ellipsoid((0.04, -0.1, 1.656), (0.055, 0.035, 0.03), "hair", r=rot(-20, 0, -20), k=0.01, bone="Head"),
        ellipsoid((0.0, 0.0, 1.715), (0.045, 0.055, 0.022), "hair", r=rot(-25, 0, 0), k=0.01, bone="Head"),
        # Collar, belt with a buckle, and a pouch on the right hip.
        torus((0, 0.0, 1.39), 0.075, 0.017, "shirt", r=rot(-8, 0, 0), k=0.01, bone="Chest"),
        torus((0, 0.0, 1.0), 0.165, 0.021, "belt", k=0.006, bone="Hips"),
        rbox((0, -0.166, 1.0), (0.022, 0.009, 0.018), 0.004, "brass", k=0.002, bone="Hips"),
        rbox((-0.16, -0.035, 0.94), (0.038, 0.032, 0.052), 0.013, "belt", r=rot(0, 0, -25), k=0.006, bone="Hips"),
    ]
    for side, s in (("Left", 1), ("Right", -1)):
        P += [
            ellipsoid((s * 0.17, 0.0, 1.385), (0.078, 0.078, 0.074), "shirt", k=0.04, bone=f"{side}UpperArm"),
            cone((s * 0.19, 0, 1.4), (s * 0.43, 0, 1.4), 0.064, 0.054, "shirt", k=0.03, bone=f"{side}UpperArm"),
            torus((s * 0.42, 0, 1.4), 0.056, 0.015, "shirt", r=rot(0, 90, 0), k=0.008, bone=f"{side}UpperArm"),
            cone((s * 0.455, 0, 1.4), (s * 0.7, 0, 1.4), 0.051, 0.042, "skin", k=0.02, bone=f"{side}LowerArm"),
            ellipsoid((s * 0.77, -0.004, 1.396), (0.068, 0.038, 0.052), "glove", k=0.018, bone=f"{side}Hand"),
            torus((s * 0.712, 0, 1.4), 0.046, 0.013, "glove", r=rot(0, 90, 0), k=0.01, bone=f"{side}Hand"),
            cone((s * 0.735, -0.045, 1.39), (s * 0.785, -0.072, 1.39), 0.02, 0.016, "glove", k=0.012, bone=f"{side}Hand"),
            ellipsoid((s * 0.1, 0.0, 0.84), (0.105, 0.108, 0.13), "outfit", k=0.05, bone=f"{side}UpperLeg"),
            cone((s * 0.098, 0, 0.82), (s * 0.098, 0, 0.5), 0.096, 0.075, "outfit", k=0.03, bone=f"{side}UpperLeg"),
            cone((s * 0.098, 0, 0.49), (s * 0.098, 0.004, 0.2), 0.073, 0.064, "outfit", k=0.02, bone=f"{side}LowerLeg"),
            torus((s * 0.098, 0.004, 0.205), 0.068, 0.016, "outfit", k=0.008, bone=f"{side}LowerLeg"),
            cone((s * 0.098, 0.004, 0.2), (s * 0.098, 0.004, 0.09), 0.064, 0.064, "boot", k=0.01, bone=f"{side}LowerLeg"),
            rbox((s * 0.1, -0.035, 0.058), (0.064, 0.125, 0.058), 0.044, "boot", k=0.02, bone=f"{side}Foot"),
            rbox((s * 0.1, -0.035, 0.012), (0.068, 0.132, 0.012), 0.008, "sole", k=0.004, bone=f"{side}Foot"),
        ]
    # Bib and straps of the dungarees are painted over the shirt, with brass buttons on the bib corners.
    paints = [
        Paint(both(lambda p, n, noise: 1.0 - smoothstep(0.125, 0.135, np.abs(p[:, 0])), below(1.31, 0.004),
                   lambda p, n, noise: (p[:, 1] < -0.02).astype(float), above(1.05, 0.01)), "outfit"),
        Paint(both(lambda p, n, noise: (p[:, 1] > 0.02).astype(float), below(1.22, 0.004),
                   lambda p, n, noise: 1.0 - smoothstep(0.14, 0.15, np.abs(p[:, 0]))), "outfit"),
        Paint(mirrored(lambda s: both(
            lambda p, n, noise: 1.0 - smoothstep(0.024, 0.03, np.abs(p[:, 0] - s * 0.1)),
            above(1.2, 0.004), below(1.43, 0.01))), "outfit"),
        Paint(mirrored(lambda s: in_ellipsoid((s * 0.105, -0.13, 1.3), (0.014, 0.014, 0.014), 0.003)), "brass"),
        Paint(mirrored(lambda s: both(
            in_ellipsoid((s * 0.048, -0.105, 1.618), (0.028, 0.02, 0.0065), 0.003, rot(0, s * 10, 0)),
            facing((0, -1, 0), 0.2, 0.5))), "hair"),
        Paint(smile(0, 1.493, 0.019, 18.0, 0.005), "ink"),
        Paint(mirrored(lambda s: in_ellipsoid((s * 0.066, -0.095, 1.522), (0.026, 0.02, 0.017), 0.006)), "blush"),
    ]
    eyes = [Eye(s * 0.042, 1.57, 0.031, 0.04, depth=0.009, bone="Head") for s in (1, -1)]
    return Spec("player", 1.73, P, mats, paints, eyes, faces=13000, texture=2048, voxel=0.0055, own_soft=0.004,
                template="humanoid", note="1.70 m Humanoid; dungarees recoloured per player (PLAYER_OUTFITS)")


PIECES: dict[str, Callable[[], Spec]] = {**CREATURES, "player": player}


# ---------------------------------------------------------------- queries shared with Blender and tests

def raycast_front(spec: Spec, x: float, z: float, start: float = -2.0) -> tuple[Array, Array]:
    """First surface point hit by a ray going +Y at (x, z), and the outward normal there."""
    y = start
    p = np.array([[x, y, z]])
    for _ in range(400):
        d = float(spec.sdf(p)[0])
        if d < 1e-5:
            break
        y += max(d, 1e-4)
        p[0, 1] = y
    return p[0], sdf_normal(spec, p)[0]


def sdf_normal(spec: Spec, p: Array, eps: float = 5e-4) -> Array:
    n = np.zeros_like(p)
    for axis in range(3):
        off = np.zeros(3)
        off[axis] = eps
        n[:, axis] = spec.sdf(p + off) - spec.sdf(p - off)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def sample_grid(spec: Spec, voxel: float) -> tuple[Array, Array, float]:
    """SDF values on a regular grid covering the shape: (field[x, y, z], origin, voxel)."""
    lo, hi = spec.bounds()
    shape = np.ceil((hi - lo) / voxel).astype(int) + 1
    xs = lo[0] + np.arange(shape[0]) * voxel
    ys = lo[1] + np.arange(shape[1]) * voxel
    zs = lo[2] + np.arange(shape[2]) * voxel
    field = np.empty(tuple(shape), dtype=np.float32)
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    plane = np.stack([np.zeros(yy.size), yy.ravel(), zz.ravel()], axis=1)
    for i, x in enumerate(xs):
        plane[:, 0] = x
        field[i] = spec.sdf(plane).reshape(yy.shape)
    return field, lo, voxel


def ownership(spec: Spec, p: Array) -> tuple[Array, list[Prim]]:
    """Soft weights of the union primitives that own each point (rows sum to 1)."""
    owners = [prim for prim in spec.prims if prim.op == "union"]
    d = np.stack([prim.sdf(p) for prim in owners], axis=1)
    w = np.exp(-(d - d.min(axis=1, keepdims=True)) / spec.own_soft)
    return w / w.sum(axis=1, keepdims=True), owners


DETAIL_KINDS = ("fur", "feather", "moss", "stone", "smoke", "smooth", "skin", "cloth", "vine", "leather")


def surface(spec: Spec, p: Array, n: Array, seed: int) -> dict[str, Array]:
    """Per-point linear colour, smoothness, metallic and detail weights for the high mesh."""
    noise = Noise(seed)
    weights, owners = ownership(spec, p)
    names = list(spec.mats)
    role = np.zeros((len(p), len(names)))
    for j, prim in enumerate(owners):
        role[:, names.index(prim.mat)] += weights[:, j]
    for paint in spec.paints:
        m = np.clip(paint.mask(p, n, noise), 0.0, 1.0)[:, None]
        target = np.zeros(len(names))
        target[names.index(paint.mat)] = 1.0
        role = role * (1 - m) + target * m
    color = np.zeros((len(p), 3))
    gloss = np.zeros(len(p))
    metal = np.zeros(len(p))
    detail = np.zeros((len(p), len(DETAIL_KINDS)))
    low = noise.fbm(p * 9.0 + 3.1, 3)
    grain = noise.fbm(p * 40.0 + 7.7, 3)
    for i, name in enumerate(names):
        w = role[:, i]
        if not w.any():
            continue
        mat = spec.mats[name]
        c = np.tile(hex_color(mat.color), (len(p), 1))
        if mat.color2:
            mix = smoothstep(-0.35, 0.35, low)[:, None]
            c = c * (1 - mix) + hex_color(mat.color2) * mix
        c = c * (1 + mat.vary * (0.6 * low + 0.4 * grain))[:, None]
        color += c * w[:, None]
        gloss += mat.gloss * w
        metal += mat.metal * w
        detail[:, DETAIL_KINDS.index(mat.detail)] += w
    # Slightly darker toward the ground, like dust and bounce shadow, so the shapes read in flat light.
    ground = smoothstep(0.0, 0.35 * spec.height, p[:, 2])
    color *= (0.86 + 0.14 * ground)[:, None]
    return {"color": np.clip(color, 0, 1), "gloss": np.clip(gloss, 0, 1), "metal": np.clip(metal, 0, 1),
            "detail": detail}


# Mid-scale relief (m) per detail kind, added along the normal of the high mesh.
def relief(spec: Spec, p: Array, detail: Array, seed: int) -> Array:
    noise = Noise(seed + 101)
    k = {name: detail[:, i] for i, name in enumerate(DETAIL_KINDS)}
    out = np.zeros(len(p))
    if k["fur"].any() or k["feather"].any():
        strokes = noise.fbm(p * np.array([55.0, 55.0, 20.0]), 3)
        out += (k["fur"] * 0.001 + k["feather"] * 0.0007) * strokes
    if k["moss"].any():
        clumps = np.maximum(noise.fbm(p * 32.0 + 5.0, 3), -0.2)
        out += k["moss"] * (0.006 * clumps + 0.0018 * noise(p * 110.0))
    if k["stone"].any():
        out += k["stone"] * (0.004 * noise.fbm(p * 18.0 + 2.0, 4) - 0.0025 * np.abs(noise(p * 45.0)))
    if k["smoke"].any():
        out += k["smoke"] * (0.012 * noise.fbm(p * 4.5 + 9.0, 3) + 0.004 * noise.fbm(p * 14.0, 3))
    if k["vine"].any():
        out += k["vine"] * 0.0018 * noise.fbm(p * np.array([30.0, 90.0, 30.0]), 3)
    if k["cloth"].any():
        out += k["cloth"] * 0.0006 * noise.fbm(p * 70.0, 2)
    if k["leather"].any():
        out += k["leather"] * 0.0008 * noise.fbm(p * 50.0, 3)
    return out


def measure(spec: Spec, voxel: float | None = None) -> dict[str, float]:
    """Height and footprint of the SDF shape (coarse), used by tests and the report."""
    field, lo, h = sample_grid(spec, voxel or spec.height / 60)
    inside = np.argwhere(field <= 0)
    mn = lo + inside.min(axis=0) * h
    mx = lo + inside.max(axis=0) * h
    top = max([mx[2]] + [b.c[2] + b.radii[2] for b in spec.blobs])
    return {"height": float(top - max(mn[2], 0.0)), "width": float(mx[0] - mn[0]), "depth": float(mx[1] - mn[1]),
            "bottom": float(mn[2])}
