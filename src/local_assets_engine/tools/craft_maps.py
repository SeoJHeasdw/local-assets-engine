"""Tileable colour, normal and mask maps of the market kit's shared materials, as plain numpy.

One role is one material that every piece shares. ``TILE`` is the size of one repeat in metres, which the shapes in
``craft_shapes`` lay their UVs out in, so grain, weave and hammer marks keep one scale across the kit.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

# Metres covered by one repeat of a role's maps (U, V). Grain, leaf ribs and brushed fur have a direction: wood grain
# and leaves run along U, fur lies along V.
WOOD, METAL, CLOTH, PAPER = (0.9, 0.45), (0.25, 0.25), (0.16, 0.16), (0.5, 0.5)
FUR, HIDE, GLAZE, SKIN, FELT = (0.3, 0.3), (0.3, 0.3), (0.5, 0.5), (0.3, 0.3), (0.2, 0.2)
TILE = {"Oak": WOOD, "OakLight": WOOD, "OakDark": WOOD, "Indigo": WOOD, "JadeWood": WOOD, "Brass": METAL,
        "Tint": CLOTH, "Linen": CLOTH, "Coral": CLOTH, "JadeCloth": CLOTH, "Paper": PAPER,
        "FurTint": FUR, "FurCream": FUR, "FurBrown": FUR, "Leather": HIDE, "LeatherDark": HIDE,
        "Jade": GLAZE, "IndigoGlaze": GLAZE, "Cream": GLAZE, "Ink": GLAZE, "Peach": SKIN, "Citrus": SKIN,
        "Felt": FELT, "Wicker": (0.3, 0.3), "Stone": (1.0, 1.0), "Clay": (1.6, 1.6), "Soil": (0.8, 0.8), "Leaf": (0.4, 0.1)}
# Threads of the woven roles in one repeat; even, so over and under meet at the edge.
THREADS = 64
# Colour, roughness and metallic of every role. The game recolours Tint and FurTint and lights Paper.
ROLES = {"Oak": ("976439", 0.72, 0.0), "OakLight": ("c28c50", 0.68, 0.0), "OakDark": ("51372d", 0.8, 0.0),
         "Indigo": ("343b61", 0.76, 0.0), "JadeWood": ("469286", 0.62, 0.0), "Brass": ("d9ac61", 0.38, 0.55),
         "Tint": ("ffffff", 0.75, 0.0), "Linen": ("f3dfb4", 0.86, 0.0), "Coral": ("cf796b", 0.6, 0.0),
         "JadeCloth": ("469286", 0.84, 0.0), "Felt": ("343b61", 0.92, 0.0), "Paper": ("f6d18b", 0.75, 0.0),
         "FurTint": ("ffffff", 0.8, 0.0), "FurCream": ("f1dfbc", 0.88, 0.0), "FurBrown": ("a8713f", 0.88, 0.0),
         "Leather": ("8f5c36", 0.56, 0.0), "LeatherDark": ("51372d", 0.6, 0.0), "Wicker": ("c39355", 0.72, 0.0),
         "Jade": ("469286", 0.36, 0.0), "IndigoGlaze": ("343b61", 0.42, 0.0), "Cream": ("f3dfb4", 0.46, 0.0),
         "Ink": ("1f2333", 0.16, 0.0), "Peach": ("d98474", 0.7, 0.0), "Citrus": ("eeb65a", 0.55, 0.0),
         "Stone": ("819496", 0.85, 0.0), "Clay": ("b8946b", 0.92, 0.0), "Soil": ("4b3c32", 0.95, 0.0),
         "Leaf": ("507d67", 0.8, 0.0)}


# ---------------------------------------------------------------- makers: (tone, height in m, roughness offset)

def noise(rng, size: int, across_x: float, across_y: float, low: float = 0.0) -> np.ndarray:
    """Tileable Gaussian noise whose features repeat about ``across_*`` times over the map; mean 0, deviation 1."""
    fy, fx = np.meshgrid(np.fft.fftfreq(size, 1 / size), np.fft.rfftfreq(size, 1 / size), indexing="ij")
    reach = np.hypot(fx / across_x, fy / across_y)
    weight = np.exp(-reach ** 2) * (1 - np.exp(-(reach / low) ** 2) if low else 1.0)
    weight[0, 0] = 0
    field = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((size, size))) * weight, s=(size, size))
    return field / field.std()


def _wood(rng, size):
    """Flat-sawn grain along U: warped growth rings, fibres, pores and a few knots. Returns (tone, height in m, rough)."""
    y, x = np.mgrid[0:size, 0:size] / size
    phase = y * 9 + 0.55 * noise(rng, size, 1.5, 3) + 0.06 * noise(rng, size, 5, 24)
    knots = np.zeros_like(x)
    for cx, cy, r in ((0.23, 0.31, 0.045), (0.71, 0.78, 0.032)):
        dx, dy = (x - cx + 0.5) % 1 - 0.5, (y - cy + 0.5) % 1 - 0.5
        d = np.sqrt((dx / 2.0) ** 2 + dy ** 2 + 1e-6)
        phase += np.sign(dy) * 0.9 * np.exp(-(d / (r * 1.8)) ** 2) * np.tanh(np.abs(dy) / (r * 0.5))
        knots = np.maximum(knots, np.exp(-(np.hypot(dx / 1.3, dy) / (r * 0.55)) ** 2))
    t = phase % 1.0
    late = t ** 2.2 * (1 - np.clip((t - 0.93) / 0.07, 0, 1))  # pale spring wood darkens to a sharp late line
    fibre = noise(rng, size, 5, 170)
    pores = np.clip(noise(rng, size, 14, 210) - 1.7, 0, 1)
    broad = noise(rng, size, 1.2, 2.2)
    tone = 1 + 0.06 * broad - 0.24 * (late - 0.3) + 0.028 * fibre - 0.2 * pores - 0.42 * knots
    height = 0.0005 * (-late) + 0.00007 * fibre - 0.0004 * pores - 0.0006 * knots
    return tone, height, 0.05 * late + 0.06 * pores - 0.015 * broad


def _brass(rng, size):
    """Hand-hammered metal: shallow round dents that run into each other without a hard edge."""
    count, blend = 12, 9.0
    cell = (np.stack(np.meshgrid(np.arange(count), np.arange(count), indexing="ij"), -1) + 0.5
            + rng.uniform(-0.34, 0.34, (count, count, 2))).reshape(-1, 2) / count
    y, x = np.mgrid[0:size, 0:size] / size
    near = np.zeros((size, size))
    for cy, cx in cell:
        dx, dy = (x - cx + 0.5) % 1 - 0.5, (y - cy + 0.5) % 1 - 0.5
        near += np.exp(-blend * (dx * dx + dy * dy) * count * count)
    dent = -np.log(near + 1e-9) / blend  # squared distance to the nearest dent, rounded where dents meet
    rise = np.clip(dent / np.percentile(dent, 98), 0, 1)
    broad = noise(rng, size, 3, 3)
    scratch = noise(rng, size, 4, 190)
    height = 0.00022 * dent + 0.000004 * scratch
    return 1 + 0.04 * broad + 0.05 * (rise - 0.4) + 0.008 * scratch, height, 0.03 * broad - 0.04 * rise + 0.015 * scratch


def _weave(rng, size):
    """Plain weave of slightly uneven threads."""
    threads = THREADS
    y, x = np.mgrid[0:size, 0:size] / size
    x = x + 0.001 * noise(rng, size, 3, 9)
    y = y + 0.001 * noise(rng, size, 9, 3)
    u, v = x * threads, y * threads
    over = (np.floor(u) + np.floor(v)) % 2 == 0
    warp, weft = np.abs(np.sin(np.pi * u)), np.abs(np.sin(np.pi * v))
    top = np.where(over, warp ** 0.7 * (0.55 + 0.45 * weft), weft ** 0.7 * (0.55 + 0.45 * warp))
    slub = noise(rng, size, 6, 60) * over + noise(rng, size, 60, 6) * ~over
    soft = noise(rng, size, 3, 3)
    tone = 1 - 0.12 * (1 - top) + 0.022 * slub + 0.022 * soft
    return tone, 0.00024 * top + 0.0005 * soft * 0.35, 0.05 * (1 - top)


def _washi(rng, size):
    """Long pale fibres in soft, cloudy paper."""
    from PIL import Image, ImageDraw, ImageFilter
    canvas = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(canvas)
    t = np.linspace(0, 1, 10)[:, None]
    for _ in range(420):
        start, angle = rng.random(2) * size, rng.random() * math.tau
        reach, bend = rng.uniform(0.03, 0.14) * size, rng.uniform(-0.3, 0.3)
        way, side = np.array([math.cos(angle), math.sin(angle)]), np.array([-math.sin(angle), math.cos(angle)])
        line = start + way * reach * t + side * reach * bend * 4 * t * (1 - t)
        shade = int(rng.uniform(70, 230))
        for ox in (-size, 0, size):
            for oy in (-size, 0, size):
                moved = line + (ox, oy)
                if (moved.max(axis=0) > 0).all() and (moved.min(axis=0) < size).all():
                    draw.line([tuple(p) for p in moved], fill=shade, width=2)
    wide = Image.new("L", (size * 2, size * 2))
    for ox in (0, size):
        for oy in (0, size):
            wide.paste(canvas, (ox, oy))
    half = size // 2
    fibres = np.asarray(wide.filter(ImageFilter.GaussianBlur(1.1)).crop((half, half, half + size, half + size)), dtype=float) / 255
    fibres = np.roll(fibres, (half, half), axis=(0, 1))
    cloud = noise(rng, size, 5, 5)
    return 1 + 0.028 * cloud + 0.11 * (fibres - fibres.mean()), 0.00012 * fibres + 0.00005 * cloud, 0.02 * cloud


def _fur(rng, size):
    """Short plush: fine strands lying along V in soft clumps."""
    strand, clump, broad = noise(rng, size, 120, 15), noise(rng, size, 26, 9), noise(rng, size, 4, 4)
    return 1 + 0.035 * strand + 0.03 * clump + 0.02 * broad, 0.00009 * strand + 0.0003 * clump, 0.02 * strand


def _hide(rng, size):
    """Leather: small pebbles between fine creases, rubbed lighter in places."""
    crease = np.exp(-(noise(rng, size, 34, 34) / 0.3) ** 2)
    long_crease = np.exp(-(noise(rng, size, 7, 11) / 0.05) ** 2)
    rubbed = noise(rng, size, 3, 3)
    return (1 - 0.1 * crease - 0.08 * long_crease + 0.055 * rubbed, -0.00012 * crease - 0.0002 * long_crease,
            0.07 * crease - 0.035 * rubbed)


def _glaze(rng, size):
    """Ceramic glaze: pooled tone, a few iron specks and an almost flat surface."""
    pool = noise(rng, size, 3, 3)
    speck = np.clip(noise(rng, size, 90, 90) - 2.4, 0, 1)
    return 1 + 0.04 * pool - 0.22 * speck, 0.00006 * noise(rng, size, 9, 9), 0.025 * pool


def _gloss(rng, size):
    """Lacquer: nearly plain, so eyes stay clean."""
    return 1 + 0.01 * noise(rng, size, 3, 3), 0.000002 * noise(rng, size, 5, 5), 0.01 * noise(rng, size, 4, 4)


def _skin(rng, size):
    """Fruit skin and blush: soft mottling with pores."""
    pore = np.clip(noise(rng, size, 110, 110) - 1.2, 0, 1)
    mottle = noise(rng, size, 5, 5)
    return 1 + 0.045 * mottle - 0.05 * pore, -0.00005 * pore + 0.00006 * mottle, 0.05 * pore


def _felt(rng, size):
    """Pressed wool without a weave."""
    fuzz, broad = noise(rng, size, 110, 110), noise(rng, size, 7, 7)
    return 1 + 0.05 * fuzz + 0.035 * broad, 0.00012 * fuzz + 0.00025 * broad, 0.02 * fuzz


def _wicker(rng, size):
    """Split bamboo woven flat: 12 strips along U over and under 8 upright stakes."""
    rows, stakes = 12, 8
    y, x = np.mgrid[0:size, 0:size] / size
    row, column = np.floor(y * rows).astype(int), np.floor(x * stakes).astype(int)
    fv, fu = y * rows % 1 * 2 - 1, x * stakes % 1 * 2 - 1
    wave = np.cos(np.pi * (np.floor(x * stakes) + row)) * np.cos(np.pi * fu / 2) ** 0.7
    strip = (1 - np.abs(fv) ** 5) * (0.55 + 0.45 * wave)
    stake = (1 - np.minimum(np.abs(fu) / 0.45, 1) ** 4) * 0.5
    top = np.maximum(strip, stake)
    shade = rng.normal(0, 0.05, rows)[row] * (strip >= stake) + rng.normal(0, 0.05, stakes)[column] * (strip < stake)
    fibre = np.where(strip >= stake, noise(rng, size, 5, 170), noise(rng, size, 170, 5))
    return 1 + shade + 0.03 * fibre - 0.42 * (1 - np.clip(top, 0, 1)) ** 1.5, 0.0022 * top + 0.00005 * fibre, 0.12 * (1 - top)


def _stone(rng, size):
    """Dressed granite: speckle, worn hollows and small pits."""
    speck, hollow, broad = noise(rng, size, 150, 150), noise(rng, size, 9, 9), noise(rng, size, 2.5, 2.5)
    pit = np.clip(noise(rng, size, 45, 45) - 1.8, 0, 1)
    return (1 + 0.05 * speck + 0.03 * hollow + 0.06 * broad - 0.3 * pit, 0.0011 * hollow + 0.00016 * speck - 0.0022 * pit,
            0.03 * speck - 0.04 * broad)


def _clay(rng, size):
    """Trowelled clay wall with grit and bits of straw."""
    broad, sweep, grit = noise(rng, size, 2.5, 2.5), noise(rng, size, 5, 14), noise(rng, size, 130, 130)
    straw = np.clip(noise(rng, size, 14, 150) - 2.2, 0, 1)
    return 1 + 0.045 * broad + 0.025 * sweep + 0.02 * grit + 0.2 * straw, 0.0009 * sweep + 0.00022 * grit + 0.0004 * straw, 0.02 * grit


def _leaf(rng, size):
    """One leaf: U from stalk to tip, V across it, with a midrib and slanted side ribs."""
    y, x = np.mgrid[0:size, 0:size] / size
    side = np.abs(y - 0.5)
    midrib = np.exp(-(side / 0.022) ** 2)
    slant = (x * 10 - side * 5) % 1
    ribs = np.exp(-(np.minimum(slant, 1 - slant) / 0.09) ** 2) * (1 - midrib)
    broad = noise(rng, size, 5, 5)
    return 1 + 0.22 * midrib + 0.07 * ribs + 0.06 * broad, 0.0004 * midrib + 0.00012 * ribs, 0.04 * broad


MAKERS = {"Oak": _wood, "OakLight": _wood, "OakDark": _wood, "Indigo": _wood, "JadeWood": _wood, "Brass": _brass,
          "Tint": _weave, "Linen": _weave, "Coral": _weave, "JadeCloth": _weave, "Paper": _washi,
          "FurTint": _fur, "FurCream": _fur, "FurBrown": _fur, "Leather": _hide, "LeatherDark": _hide,
          "Jade": _glaze, "IndigoGlaze": _glaze, "Cream": _glaze, "Ink": _gloss, "Peach": _skin, "Citrus": _skin,
          "Felt": _felt, "Wicker": _wicker, "Stone": _stone, "Clay": _clay, "Soil": _clay, "Leaf": _leaf}
# Paint and dark stain fill the grain.
STRENGTH = {"Indigo": 0.45, "OakDark": 0.85, "JadeWood": 0.55}
# Map size in pixels; roles on small or plain parts use 512.
SIZE = {role: 1024 for role in ("Oak", "OakLight", "OakDark", "Indigo", "JadeWood", "Brass", "Tint", "Linen", "Coral",
                                "Paper", "Stone", "Clay")}


def role_maps(role: str, color, roughness: float, metallic: float, size: int | None = None) -> dict[str, np.ndarray]:
    """Tileable maps of one role, top row first, 0..1: ``basecolor`` (sRGB, mean = the palette colour),
    ``normal`` (OpenGL +Y) and ``metallicsmoothness`` (R metallic, G cavity occlusion, B 0, A smoothness)."""
    size = size or SIZE.get(role, 512)
    rng = np.random.default_rng(zlib.crc32(role.encode()))
    tone, height, rough = MAKERS[role](rng, size)
    strength = STRENGTH.get(role, 1.0)
    tone, height, rough = 1 + (tone - tone.mean()) * strength, height * strength, (rough - rough.mean()) * strength
    color = np.asarray(color, dtype=float)
    # Darker texels are a little more saturated, as in oiled wood and dyed thread.
    base = color * tone[..., None] ** (1 + 0.35 * (1 - color / color.max()))
    if color.min() > 0.99:
        base = base / np.percentile(base, 99.5)  # a tint base stays white at its brightest
    else:
        base *= color / base.reshape(-1, 3).mean(axis=0)
    tu, tv = TILE[role]
    slope_u = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2 * tu / size)
    slope_v = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) / (2 * tv / size)  # rows run against V
    normal = np.stack([-slope_u, -slope_v, np.ones_like(height)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    spread = np.percentile(height, 95) - np.percentile(height, 5)
    cavity = np.clip(1 + 0.35 * (height - np.percentile(height, 60)) / max(spread, 1e-9), 0.55, 1.0)
    mask = np.stack([np.full_like(height, metallic), cavity, np.zeros_like(height), np.clip(1 - roughness - rough, 0, 1)], axis=-1)
    return {"basecolor": np.clip(base, 0, 1), "normal": normal * 0.5 + 0.5, "metallicsmoothness": mask}
