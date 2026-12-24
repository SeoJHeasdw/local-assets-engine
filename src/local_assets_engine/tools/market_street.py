"""Second-pass shapes of the market kit's street and building pieces. They stand still, so a game merges each by material."""
from __future__ import annotations

import math

import numpy as np

from .craft_maps import CLOTH, TILE
from .craft_shapes import (Part, _unit, ball, board, buried, cloth, leaf, lathe, merge, prism, relief, ring, rot,
                           sheet, spline, strut, sweep)
from .market_parts import moon_seal, paper_lantern, studs, tiled_roof


CANOPY = {"x": 2.3, "front": -2.25, "depth": 4.9, "strips": 10}


def canopy_height(x, y):
    """Cloth over the arch: pulled up at the poles, sagging a few centimetres between the seams."""
    t = (np.asarray(y) - CANOPY["front"]) / CANOPY["depth"]
    seam = (np.asarray(x) + CANOPY["x"]) / (2 * CANOPY["x"] / CANOPY["strips"])
    sag = 0.022 * np.sin(np.pi * seam) ** 2 + 0.03 * np.sin(np.pi * np.clip(t, 0, 1) * 4) ** 2
    return 2.68 + 0.48 * np.sin(np.pi * np.clip(t, 0, 1)) - sag * np.sin(np.pi * np.clip(t, 0, 1)) ** 0.5


def stall(rng) -> list[Part]:
    parts: list[Part] = []
    add = lambda name, role, center, size, chamfer=0.012: parts.append(board(name, role, center, size, rng, chamfer))
    # Counter: a dark carcass seen through the gaps, boards all round, a skirting and a top rail.
    half_x, half_y = 1.9, 2.075
    add("Counter carcass", "OakDark", (0, 0, 0.66), (2 * half_x - 0.1, 2 * half_y - 0.1, 1.08), 0.01)
    for axis, half, other, count in ((0, half_x, half_y, 12), (1, half_y, half_x, 13)):
        pitch = 2 * half / count
        for side in (-1, 1):
            for i in range(count):
                along = -half + (i + 0.5) * pitch
                out = side * (other - 0.028 + rng.uniform(-0.006, 0.006))
                size = [pitch - rng.uniform(0.008, 0.016), 0.05]
                center, extent = ((along, out), size) if axis == 0 else ((out, along), size[::-1])
                add("Counter plank", "Oak" if rng.random() < 0.62 else "OakLight", (*center, 0.66 + rng.uniform(-0.004, 0.004)),
                    (*extent, 1.06), 0.009)
        for z, tall, proud in ((0.09, 0.18, 0.022), (1.175, 0.11, 0.016)):
            for side in (-1, 1):
                center, extent = (0, side * (other + proud - 0.03)), (2 * half + 0.05, 0.06)
                if axis == 1:
                    center, extent = center[::-1], (extent[1], extent[0] - 0.12)
                add("Counter rail", "OakDark", (*center, z), (*extent, tall), 0.014)
    # Counter top: four edge boards round a sunk middle that the cloth covers.
    add("Counter middle", "OakDark", (0, 0, 1.3), (3.7, 4.05, 0.11))
    for side in (-1, 1):
        add("Counter edge", "OakDark", (0, side * 2.1, 1.3), (4.05, 0.2, 0.14), 0.028)
        add("Counter edge", "OakDark", (side * 1.925, 0, 1.3), (0.2, 4.0, 0.14), 0.028)
    parts.append(table_cloth())
    # Frame: posts stand on the counter in brass shoes, braced to the beams that carry the canopy.
    for x in (-1.72, 1.72):
        for y in (-1.6, 1.6):
            add("Timber post", "OakDark", (x, y, 2.0), (0.15, 0.15, 1.24), 0.02)
            add("Post shoe", "Brass", (x, y, 1.455), (0.19, 0.19, 0.1), 0.014)
            inward_x, inward_y = -math.copysign(1, x), -math.copysign(1, y)
            parts.append(strut("Knee brace", "OakDark", (x, y, 2.22), (x + inward_x * 0.38, y, 2.6), 0.085, 0.07, rng))
            parts.append(strut("Knee brace", "OakDark", (x, y, 2.22), (x, y + inward_y * 0.38, 2.6), 0.085, 0.07, rng))
        add("Side beam", "OakDark", (x, 0.0, 2.62), (0.13, 3.75, 0.13), 0.018)
        add("King post", "OakDark", (x, 0.2, 2.87), (0.1, 0.1, 0.42), 0.014)
    for y in (-1.6, 1.6):
        add("Roof cross beam", "OakDark", (0, y, 2.64), (3.9, 0.15, 0.15), 0.02)
    reach = CANOPY["x"] - 0.04
    pole = lambda name, y, z, r: sweep(name, "OakLight", [(k * reach, y, z) for k in np.linspace(-1, 1, 5)], r, 8)
    parts.append(pole("Ridge pole", 0.2, float(canopy_height(0.0, 0.2)) - 0.055, 0.035))
    front, back = CANOPY["front"], CANOPY["front"] + CANOPY["depth"]
    # These two are sewn into the cloth's hem and sway with it.
    parts += [pole("Canopy", front, 2.672, 0.026), pole("Canopy", back, 2.672, 0.026)]
    parts += canopy()
    # Sign: a framed board whose panel keeps its face at y = -2.02 for the game's lettering.
    add("Shop Sign Back", "OakDark", (0, -1.9, 3.06), (2.84, 0.12, 0.62))
    add("Shop Sign", "Indigo", (0, -1.98, 3.06), (2.72, 0.08, 0.5), 0.006)
    for side in (-1, 1):
        add("Shop Sign Frame", "OakLight", (0, -1.95, 3.06 + side * 0.293), (2.92, 0.19, 0.085), 0.016)
        add("Shop Sign Frame", "OakLight", (side * 1.408, -1.95, 3.06), (0.085, 0.19, 0.51), 0.016)
        for z in (2.767, 3.353):
            add("Sign corner", "Brass", (side * 1.408, -1.952, z), (0.112, 0.206, 0.112), 0.01)
        parts.append(ball("Sign rivet", "Brass", (side * 1.25, -2.02, 3.06), (0.026, 0.014, 0.026), 10, 5))
        # The board hangs from straps on the front beam.
        parts.append(strut("Sign strap", "Brass", (side * 0.95, -1.63, 2.66), (side * 0.95, -1.86, 2.9), 0.05, 0.014, rng, 0.003))
    return parts


def table_cloth() -> Part:
    """The coloured cloth: flat where the game sets its props (z = 1.4075), falling over the counter's edge."""
    top, half, corner = 1.4075, np.array([2.045, 2.22]), 0.04
    # Walk once round a rounded rectangle.
    outline = []
    for cx, cy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for a in np.radians(np.linspace(start, start + 90, 5)):
            outline.append((np.array([cx, cy]) * (half - corner), np.array([math.cos(a), math.sin(a)])))
    path = np.array([c + corner * n for c, n in outline] + [outline[0][0] + corner * outline[0][1]])
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    # Even steps for the ripples plus the corner arcs, which an even step would cut across.
    at = np.unique(np.concatenate([np.linspace(0, length[-1], 113), length]).round(6))
    count = len(at) - 1
    edge = np.stack([np.interp(at, length, path[:, k]) for k in range(2)], axis=1)
    normal = np.stack([np.interp(at, length, np.array([n for _, n in outline] + [outline[0][1]])[:, k]) for k in range(2)], axis=1)
    normal = _unit(normal)
    wave = np.sin(at / length[-1] * math.tau * 28)
    fall = 0.128 + 0.012 * np.sin(at / length[-1] * math.tau * 28 + 1.2)
    rings = [np.column_stack([edge * 0.0, np.full(count + 1, top)]), np.column_stack([edge - normal * 0.03, np.full(count + 1, top)]),
             np.column_stack([edge - normal * 0.008, np.full(count + 1, top - 0.004)])]
    skirt = [np.column_stack([edge + normal * (0.004 + 0.01 * d * (1 + wave[:, None])), top - 0.018 - (fall - 0.018) * d]) for d in (0.0, 0.5, 1.0)]
    tu, tv = TILE["Tint"]
    flat = [np.column_stack([r[:, 0] / tu, r[:, 1] / tv]) for r in rings]
    hang = [np.column_stack([at / length[-1] * round(length[-1] / tu), np.full(count + 1, -(0.02 + 0.11 * d) / tv)]) for d in (0.0, 0.5, 1.0)]
    # Rows run outward and down while columns run counter-clockwise, so both sheets are reversed to face out.
    crown = sheet("Color Cloth", "Tint", np.array(rings)[::-1], np.array(flat)[::-1], wrap_cols=True)
    side = sheet("Color Cloth", "Tint", np.array([rings[-1], *skirt])[::-1], np.array([hang[0] + (0, 0.02 / tv), *hang])[::-1], wrap_cols=True)
    back = np.array(skirt) - np.concatenate([normal * 0.008, np.zeros((count + 1, 1))], axis=1)
    inner = sheet("Color Cloth", "Tint", np.concatenate([np.array(skirt)[-1:], back[::-1]])[::-1], np.array([*hang, hang[-1]]), wrap_cols=True)
    return buried(merge("Color Cloth", [crown, side, inner]))


def canopy() -> list[Part]:
    parts = []
    width, front, depth = 2 * CANOPY["x"] / CANOPY["strips"], CANOPY["front"], CANOPY["depth"]
    ys = front + depth * np.linspace(0, 1, 17)
    tu, tv = CLOTH
    for i in range(CANOPY["strips"]):
        role = "Linen" if i % 3 == 0 else "Tint"
        x0 = -CANOPY["x"] + i * width
        xs = np.linspace(x0, x0 + width, 4)
        gx, gy = np.meshgrid(xs, ys)
        points = np.stack([gx, gy, canopy_height(gx, gy)], axis=-1)
        along = np.concatenate([[0], np.cumsum(np.hypot(np.diff(ys), np.diff(points[:, 0, 2])))])
        uv = np.stack([gx / tu, np.repeat(along[:, None], 4, axis=1) / tv], axis=-1)
        parts.append(cloth("Canopy", role, points, uv))
        # A hanging flap with a round end, blown slightly outward.
        u = np.linspace(-1, 1, 9)
        drop = np.linspace(0, 1, 5)[:, None]
        bottom = 0.21 + 0.1 * np.sqrt(np.clip(1 - np.abs(u) ** 2.4, 0, 1))
        bulge = 0.02 * np.sin(drop * math.pi * 0.75) * np.cos(u * math.pi / 2) + 0.035 * drop ** 2
        flap = np.stack([np.broadcast_to(x0 + width / 2 + u * width * 0.492, (5, 9)), front - 0.03 - bulge,
                         2.68 - drop * bottom], axis=-1)
        # Rows go down, so reverse them to face the street.
        parts.append(cloth("Valance", role, flap[::-1], np.stack([flap[..., 0] / tu, flap[..., 2] / tv], axis=-1)[::-1], 0.006))
        parts.append(sweep("Scallop", "Brass", flap[-1] + np.array([0, -0.002, 0]), 0.0085, 4, hint=(0.0, -1.0, 0.0)))
    return parts


# ---------------------------------------------------------------- street furniture

def street_lamp(rng) -> list[Part]:
    """A post on a stone foot whose curved bracket carries one of the market's paper lanterns."""
    foot = [(0.0, 0.0), (0.262, 0.0), (0.27, 0.02), (0.262, 0.09), (0.262, 0.09), (0.215, 0.105), (0.2, 0.17), (0.2, 0.17), (0.15, 0.185), (0.135, 0.24), (0.0, 0.245)]
    square = lambda theta, k: 1 + 0.035 * np.cos(theta * 8)
    parts = [lathe("Lamp foot", "Stone", foot, 24, square), board("Lamp post", "OakDark", (0, 0, 1.33), (0.125, 0.125, 2.2), rng, 0.026)]
    for z in (0.27, 1.02, 2.2):
        parts.append(board("Post collar", "Brass", (0, 0, z), (0.152, 0.152, 0.06), rng, 0.012))
    parts.append(lathe("Lamp cap", "Jade", [(0.0, 2.42), (0.125, 2.42), (0.15, 2.432), (0.146, 2.452), (0.085, 2.5), (0.045, 2.55), (0.0, 2.555)], 20))
    parts.append(ball("Lamp finial", "Brass", (0, 0, 2.585), (0.036, 0.036, 0.046), 12, 8))
    # The arm springs out of the post, dips to the hook and ends in a curl; a brace holds it from below.
    arm = spline([(0, 0.04, 2.27), (0, 0.24, 2.46), (0, 0.5, 2.58), (0, 0.75, 2.6), (0, 0.95, 2.535), (0, 1.07, 2.525), (0, 1.14, 2.58), (0, 1.12, 2.65), (0, 1.06, 2.65)], 44)
    parts.append(sweep("Lamp arm", "OakDark", arm, np.interp(np.linspace(0, 1, 44), [0, 0.7, 1], [0.052, 0.038, 0.018]), 10, hint=(1, 0, 0)))
    brace = spline([(0, 0.05, 1.86), (0, 0.13, 2.1), (0, 0.32, 2.3), (0, 0.55, 2.565)], 14)
    parts.append(sweep("Lamp brace", "OakDark", brace, 0.03, 8, hint=(1, 0, 0)))
    for k in (13, 31):
        parts.append(ring("Arm ring", "Brass", arm[k], 0.048 if k < 20 else 0.036, 0.009, 16, 5, axis=_unit(arm[k + 1] - arm[k - 1])))
    # Links between the arm and the lantern's handle, whose top is at 0.31 + 0.64 + 0.255 above the lantern's foot.
    top = 1.1 + 1.205
    parts.append(ring("Lamp hook", "Brass", (0, 0.85, 2.51), 0.052, 0.01, 18, 6, axis=(0, 1, 0)))
    for i, z in enumerate((2.44, 2.395, 2.35, top + 0.014)):
        parts.append(ring("Lamp chain", "Brass", (0, 0.85, z), 0.029, 0.0075, 14, 5, axis=(1, 0, 0) if i % 2 else (0, 1, 0)))
    return parts + [p.moved((0, 0.85, 1.1)) for p in paper_lantern()]


def sign_frame(rng) -> list[Part]:
    """A framed board hung from two brass rings; the painted face stays at y = 0.1, where a game puts its lettering."""
    parts = [board("Sign backing", "OakDark", (0, -0.005, 0.38), (1.16, 0.09, 0.6), rng, 0.012), board("Sign inset", "Indigo", (0, 0.07, 0.38), (1.1, 0.06, 0.54), rng, 0.006)]
    for s in (-1, 1):
        parts.append(board("Sign frame", "OakLight", (0, 0.03, 0.38 + s * 0.308), (1.25, 0.16, 0.084), rng, 0.018))
        parts.append(board("Sign frame", "OakLight", (s * 0.583, 0.03, 0.38), (0.084, 0.156, 0.545), rng, 0.018))
        for z in (0.072, 0.688):
            parts.append(board("Sign corner", "Brass", (s * 0.583, 0.03, z), (0.1, 0.172, 0.1), rng, 0.012))
        parts.append(ball("Hook plate", "Brass", (s * 0.4, 0.03, 0.735), (0.042, 0.042, 0.018), 12, 6))
        parts.append(ring("Sign hook", "Brass", (s * 0.4, 0.03, 0.79), 0.05, 0.0115, 20, 6, axis=(0, 1, 0)))
    # A thin gilt line inside the frame.
    for s in (-1, 1):
        parts.append(board("Sign line", "Brass", (0, 0.1, 0.38 + s * 0.232), (1.02, 0.008, 0.009), rng, 0.002))
        parts.append(board("Sign line", "Brass", (s * 0.506, 0.1, 0.38), (0.009, 0.008, 0.455), rng, 0.002))
    return parts


def stone_tile(rng) -> list[Part]:
    """Cut paving in a sand bed; rows of unlike stones, and joints that meet when the tile repeats every 1.98 m."""
    side, joint = 1.98, 0.022
    parts = [board("Paving bed", "Soil", (0, 0, -0.022), (1.96, 1.96, 0.034), rng, 0.008)]
    rows, y = ((0.7, (0.62, 0.74, 0.62)), (0.6, (0.44, 0.62, 0.5, 0.42)), (0.68, (0.7, 0.52, 0.76))), -side / 2
    for deep, widths in rows:
        x = -side / 2
        for wide in widths:
            w, d = wide - joint, deep - joint
            lift = rng.uniform(-0.004, 0.004)
            stone = relief("Paving stone", "Stone", w, d, 0.055, rng, 0.016, grain="x", steps=3)
            grid = stone.verts.reshape(6, 6, 3).copy()
            # Feet have worn the middle of each stone; its corners are knocked off a little.
            grid[..., 1] -= 0.006 * np.exp(-(grid[..., 0] / (w * 0.35)) ** 2 - (grid[..., 2] / (d * 0.35)) ** 2) * (grid[..., 1] > 0.01)
            grid[1:-1, 1:-1, 1] += rng.uniform(-0.0022, 0.0022, (4, 4))
            for i, j in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
                grid[i, j, [0, 2]] *= 1 - rng.uniform(0.01, 0.045)
            worn = sheet("Paving stone", "Stone", grid, stone.uv.reshape(6, 6, 2))
            top = sheet("Paving stone", "Stone", grid[1:-1, 1:-1], stone.uv.reshape(6, 6, 2)[1:-1, 1:-1])
            worn.normals.reshape(6, 6, 3)[1:-1, 1:-1] = top.normals.reshape(4, 4, 3)  # the chamfer does not round the face
            stone = buried(worn)
            parts.append(stone.turned(rot("x", 90) @ rot("z", rng.uniform(-0.25, 0.25))).moved((x + wide / 2, y + deep / 2, -0.018 + lift)))
            x += wide
        y += deep
    return parts


def planter(rng) -> list[Part]:
    """A glazed pot of bamboo: jointed canes, bound by a cord, with long folded leaves."""
    pot = [(0.0, 0.03), (0.19, 0.03), (0.2, 0.0), (0.235, 0.0), (0.24, 0.035), *spline([(0.25, 0.05), (0.3, 0.16), (0.32, 0.32), (0.3, 0.45)], 8), (0.305, 0.465), (0.335, 0.475), (0.34, 0.5),
           (0.33, 0.522), (0.3, 0.522), (0.283, 0.5), (0.28, 0.44), (0.0, 0.44)]
    parts = [lathe("Plant pot", "Jade", pot, 36), ring("Pot line", "Brass", (0, 0, 0.405), 0.3115, 0.007, 36, 5), ring("Pot line", "Brass", (0, 0, 0.09), 0.272, 0.007, 36, 5)]
    parts.append(buried(lathe("Soil", "Soil", [(0.29, 0.462), (0.2, 0.476), (0.1, 0.484), (0.0, 0.486)], 18)))
    for _ in range(9):
        a, r, s = rng.uniform(0, math.tau), rng.uniform(0.13, 0.24), rng.uniform(0.02, 0.036)
        parts.append(ball("Pebble", "Stone", (r * math.cos(a), r * math.sin(a), 0.476), (s, s * 0.8, s * 0.6), 8, 5))
    face = lambda x, z: np.sqrt(np.maximum(np.interp(z, [0.05, 0.16, 0.32, 0.45], [0.25, 0.3, 0.32, 0.3]) ** 2 - x ** 2, 1e-4))
    parts.append(moon_seal("Pot moon", (0, 0.002, 0.245), 0.085, 0.012, face, role="Cream"))
    for i in range(6):
        a = i * 2.4
        base = np.array([0.07 * math.cos(a), 0.07 * math.sin(a), 0.45])
        tip = np.array([0.13 * math.cos(a), 0.11 * math.sin(a), 1.02 + 0.055 * i])
        t = np.linspace(0, 1, 16)
        cane = base + (tip - base) * t[:, None] + np.outer(np.sin(t * math.pi) * 0.02, [math.sin(a), math.cos(a), 0])
        joints = np.array([3, 7, 11])
        girth = 0.0165 - 0.006 * t
        girth[joints] += 0.0045
        parts.append(sweep("Bamboo stem", "OakLight", cane, girth, 7))
        for k in (7, 11, 15):
            for j in range(3):
                b = a + j * 2.1 + k * 0.9
                length = rng.uniform(0.24, 0.33) * (1 if k < 15 else 0.85)
                reach = np.array([math.cos(b) * length, math.sin(b) * length * 0.85, rng.uniform(-0.02, 0.075)])
                end = cane[k] + reach
                end[0], end[1] = np.clip(end[0], -0.42, 0.42), np.clip(end[1], -0.33, 0.33)
                parts.append(leaf("Bamboo leaf", "Leaf", cane[k], end, 0.05, droop=0.03, fold=0.22, rows=6))
    return parts


def screen(rng) -> list[Part]:
    """A standing partition: planks between posts, a lattice on the back and a hung cloth."""
    parts = []
    for x in (-1.42, 1.42):
        parts.append(board("Screen post", "OakDark", (x, 0, 1.13), (0.15, 0.2, 2.24), rng, 0.022))
        parts.append(board("Screen foot", "OakDark", (x, -0.02, 0.055), (0.17, 0.36, 0.1), rng, 0.026))
        for s in (-1, 1):
            parts.append(strut("Foot brace", "OakDark", (x, s * 0.13, 0.1), (x, s * 0.09, 0.34), 0.07, 0.05, rng))
        parts += [board("Post cap", "Brass", (x, 0, 2.245), (0.17, 0.165, 0.05), rng, 0.012), ball("Screen finial", "Brass", (x, 0, 2.32), (0.058, 0.058, 0.062), 14, 9)]
    for z, tall in ((0.17, 0.13), (1.36, 0.09), (2.11, 0.15)):
        parts.append(board("Screen rail", "OakDark", (0, 0, z), (2.76, 0.15, tall), rng, 0.018))
    count = 12
    for i in range(count):
        wide = 2.7 / count
        parts.append(board("Screen panel", "Oak" if rng.random() < 0.6 else "OakLight", (-1.35 + (i + 0.5) * wide, 0.01 + rng.uniform(-0.004, 0.004), 1.14), (wide - 0.008, 0.055, 1.9), rng, 0.009))
    for i in range(9):
        parts.append(board("Screen slat", "OakLight", (-1.2 + i * 0.3, -0.062, 0.78), (0.042, 0.04, 1.08), rng, 0.01))
    for z in (0.55, 0.95):
        parts.append(board("Screen slat", "OakLight", (0, -0.075, z), (2.68, 0.032, 0.042), rng, 0.009))
    t = np.arange(32) / 32 * math.tau
    parts += [prism("Screen medallion", "OakDark", np.stack([0.24 * np.cos(t), 0.24 * np.sin(t)], axis=1), 0.05, 0.01).moved((0, 0.06, 1.62)), moon_seal("Screen moon", (0, 0.084, 1.62), 0.185, 0.02)]
    # The coloured cloth hangs by rings from a rod.
    z = 2.03
    parts.append(sweep("Cloth rod", "Brass", [(x, -0.155, z) for x in np.linspace(-1.36, 1.36, 5)], 0.016, 8))
    for s in (-1, 1):
        parts += [ball("Rod end", "Brass", (s * 1.385, -0.155, z), 0.028, 10, 7), board("Rod bracket", "Brass", (s * 1.3, -0.115, z), (0.03, 0.09, 0.04), rng, 0.008)]
    u, v = np.meshgrid(np.linspace(-1, 1, 65), np.linspace(1, 0, 7))
    fold = np.cos(u * math.pi * 9)
    x, y = 1.28 * u, -0.158 + (0.014 + 0.014 * v) * fold - 0.008 * v
    zz = z - 0.03 - 0.56 * v - 0.01 * v * fold
    tu, tv = TILE["Tint"]
    parts.append(cloth("Screen cloth", "Tint", np.stack([x, y, zz], axis=-1), np.stack([x * 1.1 / tu, zz / tv], axis=-1), 0.008))
    parts.append(sweep("Cloth hem", "Coral", np.stack([x[0], y[0], zz[0]], axis=1), 0.012, 5))
    for k in range(10):
        parts.append(ring("Cloth ring", "Brass", (-1.28 + k * 2.56 / 9, -0.155, z), 0.024, 0.005, 12, 4, axis=(1, 0, 0)))
    return parts


# ---------------------------------------------------------------- buildings

def facade(rng) -> list[Part]:
    """A timber house: stone footing, planked base, clay wall between posts, latticed paper windows and a tiled roof along Y."""
    parts = [board("House wall", "Clay", (0, 0, 2.6), (3.36, 8.44, 5.1), rng, 0.01)]
    # The long walls are built facing +Y and turned to either side; the short ends reuse the same parts.
    long, short = 8.5, 3.4
    for face, width, out in ((90, long, 1.68), (-90, long, 1.68), (0, short, 4.22), (180, short, 4.22)):
        wall, wide = [], width == long
        count = round(width / 0.62)
        for i in range(count):
            w = width / count
            wall.append(relief("House footing", "Stone", w - 0.014, 0.34, 0.075 + rng.uniform(-0.008, 0.008), rng, 0.022, "x").moved((-width / 2 + (i + 0.5) * w, 0, 0.17)))
        count = round(width / 0.27)
        for i in range(count):
            w = width / count
            wall.append(relief("Wall plank", "Oak" if rng.random() < 0.6 else "OakLight", w - 0.012, 1.5, 0.034 + rng.uniform(-0.005, 0.005), rng, 0.01).moved((-width / 2 + (i + 0.5) * w, 0, 1.12)))
        posts = (-4.16, -1.4, 1.4, 4.16) if wide else (-1.61, 1.61)
        for x in posts:
            wall.append(board("Wall framing", "OakDark", (x, 0.03, 2.72), (0.17, 0.13, 4.82), rng, 0.018))
        for z, tall in ((0.385, 0.11), (1.93, 0.14), (4.86, 0.18)):
            wall.append(board("Wall beam", "OakDark", (0, 0.045, z), (width + (0.0 if wide else 0.16), 0.13, tall), rng, 0.018))
        if wide:
            for x in (-2.78, 0.0, 2.78):
                wall += _window(x, 3.42, rng)
            for x in np.arange(-5, 6) * 0.8:
                wall.append(board("Rafter end", "OakDark", (x, 0.2, 5.02), (0.09, 0.32, 0.1), rng, 0.014))
        else:
            wall.append(board("Wall framing", "OakDark", (0, 0.03, 3.4), (0.14, 0.11, 2.8), rng, 0.016))
            t = np.arange(24) / 24 * math.tau
            wall += [prism("House crest", "OakDark", np.stack([0.42 * np.cos(t), 0.42 * np.sin(t)], axis=1), 0.08, 0.014).moved((0, 0.085, 3.5)), moon_seal("House moon", (0, 0.124, 3.5), 0.33, 0.035)]
        turn = rot("z", -face)
        parts += [p.moved((0, out, 0)).turned(turn) for p in wall]
    roof = tiled_roof("Eaves", "IndigoGlaze", -4.5, 4.5, 2.05, lambda x: 0 * x + 5.36, lambda x: 0 * x + 5.11, 0.5, 0.05, 3)
    roof.append(board("Roof soffit", "OakDark", (0, 0, 5.085), (8.96, 4.02, 0.06), rng, 0.014))
    ridge = [(x, 0, 5.372) for x in np.linspace(-4.46, 4.46, 9)]
    roof += [sweep("Roof ridge", "Jade", ridge, 0.058, 10)] + [ball("Ridge end", "Jade", (s * 4.45, 0, 5.36), (0.075, 0.085, 0.07), 12, 8) for s in (-1, 1)]
    for s in (-1, 1):
        # Barge boards close the ends of the roof.
        for side in (-1, 1):
            roof.append(strut("Barge board", "OakDark", (s * 4.46, 0.0, 5.3), (s * 4.46, side * 2.0, 5.06), 0.1, 0.06, rng))
    turn = rot("z", 90)
    return parts + [p.turned(turn) for p in roof]


def _window(x, z, rng) -> list[Part]:
    """A paper window on a wall facing +Y: frame, lattice, sill on brackets and a small hood."""
    parts = [relief("Window paper", "Paper", 1.12, 1.26, 0.055, rng, 0.004, "x").moved((x, 0, z))]
    for s in (-1, 1):
        parts.append(board("Window frame", "OakLight", (x + s * 0.61, 0.06, z), (0.1, 0.12, 1.46), rng, 0.016))
        parts.append(board("Window frame", "OakLight", (x, 0.06, z + s * 0.68), (1.12, 0.12, 0.1), rng, 0.016))
        parts.append(relief("Window lattice", "OakDark", 0.034, 1.27, 0.04, rng, 0.006).moved((x + s * 0.19, 0.053, z)))
        parts.append(board("Sill bracket", "OakDark", (x + s * 0.48, 0.1, z - 0.83), (0.08, 0.15, 0.11), rng, 0.014))
    for dz in (-0.42, 0.0, 0.42):
        parts.append(relief("Window lattice", "OakDark", 1.13, 0.034, 0.046, rng, 0.006, "x").moved((x, 0.053, z + dz)))
    parts.append(board("Window sill", "OakDark", (x, 0.12, z - 0.755), (1.42, 0.22, 0.06), rng, 0.014))
    hood = board("Window hood", "Indigo", (0, 0, 0), (1.5, 0.3, 0.045), rng, 0.012).turned(rot("x", -22)).moved((x, 0.14, z + 0.83))
    return parts + [hood]


def entry_arch(rng) -> list[Part]:
    """The market gate: two posts on stone drums, two beams, brackets and a tiled roof that sweeps up at its ends."""
    parts = []
    for x in (-6.2, 6.2):
        drum = [(0.0, 0.0), (0.42, 0.0), (0.43, 0.03), (0.43, 0.14), (0.43, 0.14), (0.36, 0.17), (0.37, 0.3), (0.36, 0.42), (0.36, 0.42), (0.32, 0.46), (0.31, 0.56), (0.28, 0.6), (0.0, 0.6)]
        parts.append(lathe("Arch base", "Stone", drum, 24).moved((x, 0, 0)))
        parts.append(ring("Base ring", "Brass", (x, 0, 0.51), 0.318, 0.018, 24, 5))
        parts.append(board("Arch post", "OakDark", (x, 0, 2.55), (0.44, 0.46, 4.0), rng, 0.07))
        for z in (0.72, 3.3, 4.22):
            parts.append(board("Post collar", "Brass", (x, 0, z), (0.49, 0.51, 0.12), rng, 0.03))
        # Tie beam ends with a wedge, and stepped brackets under the roof.
        parts.append(board("Tie end", "OakDark", (x + math.copysign(0.42, x), 0, 3.78), (0.5, 0.2, 0.3), rng, 0.04))
        for k, (reach, z) in enumerate(((0.95, 4.93), (1.45, 5.0))):
            parts.append(board("Roof bracket", "OakLight" if k else "OakDark", (x, 0, z - 0.06 * k), (0.2, reach, 0.12), rng, 0.03))
        for s in (-1, 1):
            parts.append(strut("Arch brace", "OakDark", (x + s * 0.2, 0, 3.95), (x + s * 0.62, 0, 4.42), 0.16, 0.14, rng, 0.02))
    parts.append(board("Tie beam", "OakDark", (0, 0, 3.78), (12.0, 0.22, 0.3), rng, 0.04))
    parts.append(board("Arch beam", "Oak", (0, 0, 4.62), (13.7, 0.5, 0.42), rng, 0.06))
    for x in (-6.86, 6.86):
        parts.append(board("Beam shoe", "Brass", (x, 0, 4.62), (0.14, 0.54, 0.46), rng, 0.03))
    for x in np.arange(-4, 5) * 1.25:
        if abs(x) > 2.6:
            parts.append(board("Beam strut", "OakLight", (x, 0, 4.17), (0.16, 0.16, 0.5), rng, 0.03))
    curve = lambda x: 0.22 * (np.abs(x) / 7) ** 3
    ridge, eave = lambda x: 5.25 + curve(x), lambda x: 5.06 + curve(x)
    parts += tiled_roof("Gate roof", "Jade", -7.0, 7.0, 1.0, ridge, eave, 0.5, 0.05, 3)
    # Boards under the tiles follow the same curve.
    x, side = np.meshgrid(np.linspace(-6.98, 6.98, 21), np.array([1.0, 0.0, -1.0]))
    under = np.stack([x, side * 0.985, np.where(side == 0, ridge(x), eave(x)) - 0.05], axis=-1)
    tu, tv = TILE["OakDark"]
    parts.append(cloth("Gate soffit", "OakDark", under[::-1], np.stack([x / tu, side / tv], axis=-1)[::-1], 0.055))
    for x in np.linspace(-6.6, 6.6, 23):
        for s in (-1, 1):
            parts.append(strut("Gate rafter", "OakDark", (x, s * 0.3, float(ridge(np.array(x))) - 0.145), (x, s * 0.95, float(eave(np.array(x))) - 0.115), 0.07, 0.07, rng))
    along = np.linspace(-6.98, 6.98, 25)
    parts.append(sweep("Roof ridge", "Indigo", np.stack([along, 0 * along, ridge(along) + 0.05], axis=1), 0.075, 10))
    for s in (-1, 1):
        tip = spline([(s * 6.86, 0, 5.5), (s * 6.95, 0, 5.52), (s * 6.985, 0, 5.56)], 6)
        parts.append(sweep("Ridge horn", "Brass", tip, np.linspace(0.085, 0.03, 6), 10))
    # The sign keeps its face at y = -0.58 for the game's lettering.
    parts.append(board("Sign backing", "OakDark", (0, -0.4, 4.6), (5.36, 0.2, 0.94), rng, 0.03))
    parts.append(board("Welcome sign", "Indigo", (0, -0.52, 4.6), (5.14, 0.12, 0.74), rng, 0.008))
    for s in (-1, 1):
        parts.append(board("Sign border", "OakLight", (0, -0.52, 4.6 + s * 0.42), (5.44, 0.2, 0.1), rng, 0.022))
        parts.append(board("Sign border", "OakLight", (s * 2.67, -0.52, 4.6), (0.1, 0.2, 0.74), rng, 0.022))
        for z in (4.18, 5.02):
            parts.append(board("Sign corner", "Brass", (s * 2.67, -0.52, z), (0.13, 0.22, 0.13), rng, 0.016))
        parts.append(moon_seal("Sign moon", (s * 2.36, -0.578, 4.6), 0.15, 0.02, back=True))
        parts.append(strut("Sign strap", "Brass", (s * 1.6, -0.27, 4.8), (s * 1.6, -0.5, 5.1), 0.08, 0.03, rng, 0.006))
    return parts


def warehouse_door(rng) -> list[Part]:
    """Two painted plank leaves with brass straps, ring pulls and a round moon lock across the gap."""
    parts = []
    for s in (-1, 1):
        middle = s * 0.835
        parts.append(board("Door leaf", "JadeWood", (middle, -0.02, 1.4), (1.655, 0.2, 2.8), rng, 0.018))
        count = 6
        for i in range(count):
            wide = 1.6 / count
            for y, turn in ((0.08, 0), (-0.12, 180)):
                plank = relief("Door plank", "JadeWood", wide - 0.012, 2.7, 0.03 + rng.uniform(-0.004, 0.004), rng, 0.011)
                parts.append(plank.turned(rot("z", turn)).moved((middle - 0.8 + (i + 0.5) * wide, y, 1.4)))
        for z in (0.32, 1.02, 2.46):
            parts.append(board("Door brace", "OakDark", (middle, 0.135, z), (1.62, 0.06, 0.17), rng, 0.014))
        parts.append(strut("Door brace", "OakDark", (s * 1.5, 0.13, 0.42), (s * 0.24, 0.13, 0.94), 0.13, 0.05, rng))
        for z in (0.32, 2.46):
            strap = [(s * (1.64 - 1.12 * t), 0.17, z) for t in np.linspace(0, 1, 5)]
            parts.append(sweep("Door strap", "Brass", strap, (0.055, 0.055, 0.05, 0.042, 0.022), 8, hint=(0, 1, 0), flat=0.24))
            parts += studs("Door stud", [(s * (1.56 - 0.24 * k), 0.18, z) for k in range(4)], 0.026)
        parts.append(lathe("Handle plate", "Brass", [(0.0, 0.0), (0.095, 0.0), (0.095, 0.012), (0.075, 0.024), (0.04, 0.03), (0.0, 0.034)], 20).turned(rot("x", -90)).moved((s * 0.36, 0.105, 1.4)))
        parts += [ball("Handle boss", "Brass", (s * 0.36, 0.146, 1.4), (0.032, 0.03, 0.032), 12, 8), ring("Door handle", "Brass", (s * 0.36, 0.17, 1.3), 0.1, 0.0165, 24, 7, axis=(0, 1, 0.12))]
    t = np.arange(40) / 40 * math.tau
    disc = np.stack([np.cos(t), np.sin(t)], axis=1)
    parts += [prism("Door seal plate", "OakDark", disc * 0.27, 0.07, 0.014).moved((0, 0.135, 1.86)), prism("Door seal rim", "Brass", disc * 0.235, 0.02, 0.006).moved((0, 0.172, 1.86)),
              prism("Door seal face", "Indigo", disc * 0.205, 0.02, 0.004).moved((0, 0.178, 1.86)), moon_seal("Door seal", (0, 0.187, 1.86), 0.165, 0.026), ball("Seal jewel", "Jade", (0.03, 0.19, 1.86), (0.045, 0.03, 0.045), 16, 9)]
    return parts


STREET = {"stall": stall, "street_lamp": street_lamp, "sign_frame": sign_frame, "stone_tile": stone_tile, "planter": planter, "screen": screen,
          "facade": facade, "entry_arch": entry_arch, "warehouse_door": warehouse_door}
