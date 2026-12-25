"""Tileable material maps of maxmax's camp kit, as plain numpy.

The wood is the same graded CC0 scan the building kit uses (``kit_atlas``), so furniture and houses share one wood.
Rock is the CC0 rock-face scan without its rust colour. Everything else is drawn here or by ``craft_maps``. The tiles
are only sources: ``camp_build`` bakes them into the kit's one atlas.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import craft_maps, kit_atlas
from .craft_maps import noise

PERIOD = 1.87  # metres of the plank scan across one repeat, as in the building kit
# Metres covered by one repeat of a role (U, V); grain, straw and leaf ribs run along U.
TILE = {"Timber": (PERIOD, PERIOD / 2), "TimberDark": (PERIOD, PERIOD / 2), "Plank": (PERIOD, PERIOD), "Char": (0.5, 0.25),
        "Rock": (1.5, 1.5), "Iron": (0.35, 0.35), "Bronze": (0.3, 0.3), "Straw": (0.42, 0.21), "Rug": (1.8, 1.3),
        "Foliage": (0.4, 0.1), "Vine": (0.24, 0.12), "Petal": (0.2, 0.05), "Earth": (0.7, 0.7), "Moss": (0.35, 0.35),
        "Terracotta": (0.9, 0.9), "Pane": (0.4, 0.4), "Crystal": (0.4, 0.4), "Firefly": (0.4, 0.1), "Ember": (0.3, 0.3),
        "Flame": (1.0, 1.0), "Shade": (0.4, 0.1), "Berry": (0.2, 0.2)}
craft_maps.TILE.update(TILE)  # the shape builders look tiles up there
# sRGB colour, roughness, metallic. Rock, Timber and Plank take their colour from the scans.
ROLES = {"TimberDark": ("6a4a30", 0.78, 0.0), "Char": ("2a211c", 0.92, 0.0), "Iron": ("4b4b4d", 0.52, 0.85),
         "Bronze": ("b98a45", 0.4, 0.9), "Straw": ("cba562", 0.82, 0.0), "Rug": ("c9a368", 0.9, 0.0),
         "Foliage": ("6f8a3a", 0.62, 0.0), "Vine": ("5f6b36", 0.74, 0.0), "Petal": ("f0c544", 0.55, 0.0),
         "Earth": ("4a3627", 0.95, 0.0), "Moss": ("6c8338", 0.92, 0.0), "Terracotta": ("b06a45", 0.78, 0.0),
         "Pane": ("ffdc94", 0.5, 0.0), "Crystal": ("cfe6ff", 0.25, 0.0), "Firefly": ("f4ee9a", 0.5, 0.0),
         "Shade": ("2c3a1c", 0.8, 0.0), "Berry": ("b3202f", 0.24, 0.0),
         "Ember": ("e8622a", 0.9, 0.0), "Flame": ("ffb042", 0.8, 0.0)}
# Roles the game lights at night; they form a renderer of their own.
GLOW = ("Pane", "Crystal", "Firefly", "Ember", "Flame")


@dataclass
class Maps:
    base: np.ndarray    # sRGB 0..1, top row first
    normal: np.ndarray  # tangent space, OpenGL +Y, 0..1
    rough: np.ndarray
    metal: np.ndarray


def rgb(text: str) -> np.ndarray:
    return np.array([int(text[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def slope_normal(height: np.ndarray, tile: tuple[float, float]) -> np.ndarray:
    """Normal map of a tileable height field in metres."""
    rows, columns = height.shape
    du = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) / (2 * tile[0] / columns)
    dv = (np.roll(height, 1, axis=0) - np.roll(height, -1, axis=0)) / (2 * tile[1] / rows)
    n = np.stack([-du, -dv, np.ones_like(height)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5


# ---------------------------------------------------------------- drawn makers: (tone, height in m, roughness offset)

def _strands(rng, size, count, length, width, lean):
    """Straws lying along U in many layers: returns (shade 0..1 per straw, height 0..1)."""
    from PIL import Image, ImageDraw
    big = size * 2
    shade, height = Image.new("F", (big, big), 0.35), Image.new("F", (big, big), 0.0)
    ds, dh = ImageDraw.Draw(shade), ImageDraw.Draw(height)
    for k in range(count):
        x, y = rng.random(2) * size
        reach, angle = rng.uniform(*length) * size / 2, rng.normal(0, lean)
        dx, dy, w = reach * math.cos(angle), reach * math.sin(angle), rng.uniform(*width) * size
        tone, layer = rng.uniform(0.35, 1.0), 0.25 + 0.75 * k / count
        for ox in (0, size):
            for oy in (0, size):
                px, py = x + ox, y + oy
                for at, bright, rise in ((1.0, 0.6, 0.35), (0.62, 0.9, 0.8), (0.25, 1.0, 1.0)):  # round section: rim to crown
                    line = [(px - dx, py - dy), (px + dx, py + dy)]
                    ds.line(line, fill=tone * bright, width=max(1, round(w * at)))
                    dh.line(line, fill=layer * 0.8 + 0.2 * rise, width=max(1, round(w * at)))
    crop = (size // 2, size // 2, size // 2 + size, size // 2 + size)
    # Only the lower right copy of every straw is whole, so take a window that wraps.
    a, b = (np.roll(np.asarray(im.crop(crop), dtype=float), (size // 2, size // 2), axis=(0, 1)) for im in (shade, height))
    return a, b


def _straw(rng, size):
    shade, height = _strands(rng, size, 2600, (0.12, 0.42), (0.008, 0.015), 0.16)
    broad = noise(rng, size, 3, 3)
    return 0.45 + 0.8 * shade * (0.55 + 0.45 * height) + 0.05 * broad, 0.0035 * height, 0.05 * (1 - height)


def _moss(rng, size):
    clump, tuft, fine = noise(rng, size, 14, 14), noise(rng, size, 48, 48), noise(rng, size, 150, 150)
    h = np.clip(0.5 + 0.22 * clump + 0.16 * tuft + 0.08 * fine, 0, 1.2)
    return 0.55 + 0.75 * h + 0.05 * noise(rng, size, 3, 3), 0.006 * h, 0 * h


def _iron(rng, size):
    """Forged iron: broad hammer flats, scale and a little pitting."""
    tone, height, rough = craft_maps._brass(rng, size)
    pit = np.clip(noise(rng, size, 60, 60) - 1.5, 0, 1)
    scale = noise(rng, size, 7, 7)
    return tone + 0.12 * scale - 0.35 * pit, height * 1.6 - 0.0003 * pit, rough + 0.09 * scale + 0.25 * pit


def _char(rng, size):
    """Burnt wood split into small blocks, ash on the edges."""
    x_cut = np.abs(noise(rng, size, 5, 26)) ** 0.6
    y_cut = np.abs(noise(rng, size, 16, 7)) ** 0.6
    block = np.minimum(np.clip(x_cut * 1.8, 0, 1), np.clip(y_cut * 1.8, 0, 1))
    ash = np.clip(noise(rng, size, 9, 9) - 0.7, 0, 1) * block
    return 0.55 + 0.55 * block + 2.2 * ash, 0.004 * block, 0 * block


def _vine(rng, size):
    ridge, knot, broad = noise(rng, size, 4, 46), noise(rng, size, 9, 9), noise(rng, size, 3, 3)
    return 1 + 0.12 * ridge + 0.1 * broad - 0.1 * np.clip(knot - 1, 0, 1), 0.0007 * ridge + 0.0005 * knot, 0.03 * ridge


def _petal(rng, size):
    y, x = np.mgrid[0:size, 0:size] / size
    ribs = noise(rng, size, 1.5, 42)
    return 0.8 + 0.32 * x[:, ::-1] ** 0 * (0.4 + 0.6 * x) + 0.05 * ribs, 0.0003 * ribs, 0.02 * ribs


def _earth(rng, size):
    grain, crumb, broad = noise(rng, size, 120, 120), noise(rng, size, 30, 30), noise(rng, size, 5, 5)
    stone = np.clip(noise(rng, size, 40, 40) - 1.9, 0, 1)
    return 1 + 0.1 * grain + 0.16 * crumb + 0.08 * broad + 0.9 * stone, 0.0035 * crumb + 0.0008 * grain + 0.003 * stone, 0 * grain


def _pot(rng, size):
    """Thrown clay: fine turning lines along U, mineral bloom and a few chips."""
    lines, bloom, grit = noise(rng, size, 1.5, 70), noise(rng, size, 4, 6), noise(rng, size, 140, 140)
    chip = np.clip(noise(rng, size, 18, 18) - 2.3, 0, 1)
    return 1 + 0.03 * lines + 0.11 * bloom + 0.03 * grit + 0.25 * chip, 0.0005 * lines + 0.0002 * grit - 0.002 * chip, 0.04 * bloom


def _pane(rng, size):
    """Oiled paper: pale fibres, a warm heart and darker rims come from the bake."""
    tone, height, rough = craft_maps._washi(rng, size)
    return tone, height, rough


def _crystal(rng, size):
    vein = np.exp(-(noise(rng, size, 5, 5) / 0.06) ** 2)
    broad = noise(rng, size, 3, 3)
    return 0.93 + 0.05 * broad + 0.12 * vein, 0.0004 * noise(rng, size, 6, 6), 0.03 * broad


def _firefly(rng, size):
    """Skin of a glowing seed pod: ribs along U."""
    y, x = np.mgrid[0:size, 0:size] / size
    rib = np.exp(-(((y * 3) % 1 - 0.5) / 0.06) ** 2)
    net = np.exp(-(noise(rng, size, 9, 12) / 0.1) ** 2)
    return 1.05 - 0.32 * rib - 0.12 * net + 0.05 * noise(rng, size, 3, 3), 0.0008 * rib + 0.0003 * net, 0 * rib


def _ember(rng, size):
    hot = np.clip(0.5 + 0.5 * noise(rng, size, 7, 7), 0, 1.4)
    crack = np.exp(-(noise(rng, size, 10, 10) / 0.18) ** 2)
    return 0.12 + 0.55 * hot + 0.7 * crack, 0.004 * hot, 0 * hot


MAKERS = {"Char": _char, "Iron": _iron, "Bronze": craft_maps._brass, "Straw": _straw, "Foliage": craft_maps._leaf, "Vine": _vine,
          "Petal": _petal, "Earth": _earth, "Moss": _moss, "Terracotta": _pot, "Pane": _pane, "Crystal": _crystal,
          "Shade": craft_maps._leaf, "Berry": craft_maps._skin, "Firefly": _firefly, "Ember": _ember}


def drawn(role: str, size: int) -> Maps:
    color, roughness, metallic = rgb(ROLES[role][0]), ROLES[role][1], ROLES[role][2]
    rng = np.random.default_rng(zlib.crc32(role.encode()))
    tone, height, rough = MAKERS[role](rng, size)
    base = color * np.clip(tone, 0, None)[..., None] ** (1 + 0.35 * (1 - color / color.max()))
    base *= color / base.reshape(-1, 3).mean(axis=0)
    if role == "Ember":  # black crust, orange heart
        heat = np.clip(tone, 0, 1.3)[..., None]
        base = rgb("1d1512") * (1 - np.clip(heat, 0, 1)) + np.clip(heat, 0, 1) * (rgb("e4501c") * (1 - heat / 2.2) + rgb("ffd27a") * heat / 2.2)
    if role == "Foliage":  # younger tips
        x = np.linspace(0, 1, size)[None, :, None]
        base = base * (0.82 + 0.36 * x) * np.array([1.04, 1.0, 0.92])
    return Maps(np.clip(base, 0, 1), slope_normal(height, TILE[role]), np.clip(roughness + rough - rough.mean(), 0.05, 1),
                np.full_like(height, metallic))


def rug(size: int = 2048) -> Maps:
    """The whole rug: braided plant fibre, a dyed border and a diamond row."""
    rng = np.random.default_rng(91)
    height_px = round(size * TILE["Rug"][1] / TILE["Rug"][0] / 2) * 2
    y, x = np.mgrid[0:height_px, 0:size]
    width_m, depth_m = TILE["Rug"]
    u, v = x / size * width_m, y / height_px * depth_m
    rows, step = 72, 0.022
    row = np.floor(v / depth_m * rows).astype(int)
    fv = v / depth_m * rows % 1 * 2 - 1
    # A plait: two strands leaning towards each other in neighbouring rows.
    lean = np.where(row % 2 == 0, 1.0, -1.0)
    phase = (u + lean * fv * step * 0.28) / step
    strand = np.abs(np.sin(np.pi * phase)) ** 0.5 * (1 - np.abs(fv) ** 3)
    square = np.zeros((size, size))
    square[:] = noise(rng, size, 9, 200)
    fibre = square[:height_px]
    broad = noise(rng, size, 4, 4)[:height_px]
    edge = np.minimum(np.minimum(u, width_m - u), np.minimum(v, depth_m - v))
    straw, madder, dark = rgb("c8a56c"), rgb("9c4f3c"), rgb("5d4a38")
    color = np.tile(straw, (height_px, size, 1))
    snap = lambda value: np.floor(value / 0.018) * 0.018
    band = (edge > 0.07) & (edge < 0.15)
    line = ((edge > 0.045) & (edge < 0.06)) | ((edge > 0.16) & (edge < 0.175))
    du = ((snap(u) - width_m / 2 + 0.18) % 0.36) - 0.18  # three whole diamonds about the middle
    diamond = (np.abs(du) / 0.13 + np.abs(snap(v) - depth_m / 2) / 0.17 < 1) & (np.abs(u - width_m / 2) < 0.54)
    inner = (np.abs(du) / 0.06 + np.abs(snap(v) - depth_m / 2) / 0.08 < 1) & (np.abs(u - width_m / 2) < 0.54)
    color[band] = madder
    color[line] = dark
    color[diamond] = madder
    color[inner] = straw * 1.06
    tone = 0.55 + 0.5 * strand + 0.05 * fibre + 0.04 * broad + rng.normal(0, 0.035, rows)[np.clip(row, 0, rows - 1)]
    height = 0.004 * strand + 0.0002 * fibre
    flat = np.full(height.shape, 0.9)
    return Maps(np.clip(color * tone[..., None], 0, 1), slope_normal(height, TILE["Rug"]), flat, 0 * flat)


def flame(size: int = 512) -> Maps:
    """V runs from the root of a tongue (0, bottom) to its tip (1, top)."""
    rng = np.random.default_rng(17)
    v = np.linspace(1, 0, size)[:, None] + 0.05 * noise(rng, size, 6, 2)
    stops = [(0.0, "fff0b8"), (0.3, "ffd263"), (0.62, "ff962c"), (1.0, "e2501a")]
    at = np.array([s for s, _ in stops])
    base = np.stack([np.interp(v, at, [rgb(c)[k] for _, c in stops]) for k in range(3)], axis=-1)
    flat = np.full((size, size), 0.9)
    return Maps(np.clip(base, 0, 1), np.dstack([flat * 0 + 0.5, flat * 0 + 0.5, flat * 0 + 1]), flat, 0 * flat)


def gray_rock(folder: Path, size: int) -> Maps:
    """The rock-face scan in the neutral grey-brown of maxmax's boulders, with even broad tone so it can repeat."""
    from scipy.ndimage import gaussian_filter
    scan = kit_atlas.load_material(folder, size)
    luminance = scan["diff"] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    even = luminance / np.maximum(gaussian_filter(luminance, size / 10, mode="wrap"), 1e-3)
    base = np.clip(even, 0, 2)[..., None] * rgb("8f8a80")
    hue = scan["diff"] / np.maximum(luminance[..., None], 1e-3)
    base = base * (1 + 0.16 * (hue / hue.mean(axis=(0, 1)) - 1)) * (0.7 + 0.3 * scan["ao"][..., None])
    return Maps(np.clip(base, 0, 1), scan["nor_gl"], np.clip(scan["rough"] * 0.4 + 0.5, 0, 1), 0 * luminance)


def wood(planks: Path, timber: Path, width: int, seed: int) -> tuple[dict[str, Maps], list[tuple[float, float]]]:
    """Timber, TimberDark and Plank from the building kit's trim sheet, and the plank rows as V ranges."""
    atlas, layout = kit_atlas.compose({"planks": planks, "timber": timber}, width, seed)
    cut = lambda rows: {key: image[rows].copy() for key, image in atlas.items()}
    make = lambda part: Maps(part["diff"] * (0.75 + 0.25 * part["ao"][..., None]), part["nor_gl"], part["rough"], 0 * part["rough"])
    boards, beams = make(cut(slice(0, width))), make(cut(slice(width, width + width // 2)))
    dark = beams.base * rgb(ROLES["TimberDark"][0]) / beams.base.reshape(-1, 3).mean(axis=0)
    low, high = layout["regions"]["planks"]["v"]
    rows = [((a - low) / (high - low), (b - low) / (high - low)) for a, b in layout["regions"]["planks"]["rows"]]
    return {"Plank": boards, "Timber": beams, "TimberDark": Maps(np.clip(dark, 0, 1), beams.normal, beams.rough, beams.metal)}, rows


def make_all(planks: Path, timber: Path, rock: Path, seed: int = 7) -> tuple[dict[str, Maps], list[tuple[float, float]]]:
    maps, rows = wood(planks, timber, 2048, seed)
    maps["Rock"] = gray_rock(rock, 2048)
    maps["Rug"], maps["Flame"] = rug(), flame()
    for role in MAKERS:
        maps[role] = drawn(role, 1024 if role in ("Straw", "Terracotta", "Moss", "Earth", "Iron") else 512)
    return maps, rows
