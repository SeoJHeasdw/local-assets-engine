"""The shapes of the market kit's 32 pieces.

``build(name)`` returns the parts of one piece. Props are here, animated figures and clothes in ``market_figures`` and
street and building pieces in ``market_street``. The game depends on the names, sizes and origins of the parts it
moves, lights, recolours or puts things on. Nothing here needs Blender; ``market_build`` turns the parts into objects.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import replace

import numpy as np

from . import market_figures, market_street
from .craft_shapes import (Part, ball, blob, board, buried, cloth, coil, crescent, drape, leaf, lathe, patch, prism,
                           relief, ring, rot, sheet, spline, sweep)
from .market_parts import bail, bell, lantern_outline, moon_seal, paper_lantern, studs, tassel


# ---------------------------------------------------------------- lanterns

def lantern_paper(rng) -> list[Part]:
    return paper_lantern()


def lantern_bell(rng) -> list[Part]:
    """The noisy one: a temple bell instead of the tassel and small bells round the base."""
    parts = paper_lantern(tail=None, hoops=(5,))
    parts += [sweep("Bell cord", "Coral", [(0, 0, 0.3), (0, 0, 0.265)], 0.012, 6), bell("Bell", "Brass", (0, 0, 0.27), 0.085, 0.13, 20),
              ring("Bell band", "Brass", (0, 0, 0.196), 0.0665, 0.005, 20, 4), ball("Bell clapper", "Ink", (0, 0, 0.135), 0.024, 10, 6)]
    parts += tassel((0, 0, 0.135), 0.075, "Coral")
    for i in range(6):
        a = (i + 0.5) * math.tau / 6
        x, y = 0.196 * math.cos(a), 0.196 * math.sin(a)
        parts += [bell("Small bell", "Brass", (x, y, 0.302), 0.026, 0.042, 10), ball("Small clapper", "Ink", (x, y, 0.262), 0.009, 6, 4)]
    return parts


GRAND = ((0.2, 0.025), (0.292, 0.11), (0.36, 0.275), (0.376, 0.525), (0.322, 0.815), (0.2, 0.9875))


def _grand(hoops=(3, 7)) -> tuple[list[Part], float, float]:
    z, h = 0.31, 0.8
    parts = paper_lantern(GRAND, z, h, rib="Brass", cap_role="Jade", rim=0.248, hoops=hoops, handle=False)
    top = z + h + 0.03
    # A lobed enamel crown with pearls between the lobes.
    lobes = lambda theta, k: 1 + (0.07 * np.cos(theta * 6) if k in (2, 3, 4) else 0 * theta)
    crown = [(0.0, top - 0.02), (0.2, top - 0.02), (0.275, top + 0.006), (0.28, top + 0.02), (0.262, top + 0.03), (0.17, top + 0.05), (0.14, top + 0.075),
             (0.0, top + 0.085)]
    parts.append(lathe("Crown", "Jade", crown, 48, lobes))
    for i in range(6):
        a = (i + 0.5) * math.tau / 6
        c, s = math.cos(a), math.sin(a)
        parts += [ball("Crown pearl", "Brass", (0.178 * c, 0.178 * s, top + 0.076), (0.034, 0.034, 0.042), 10, 7),
                  ball("Pearl seat", "Jade", (0.178 * c, 0.178 * s, top + 0.045), (0.042, 0.042, 0.014), 8, 4)]
    parts += bail(top + 0.075)
    return parts, z, h


def _front(outline, z, h):
    """Height of a lantern's paper towards +Y."""
    line = lantern_outline(outline, z, h)
    return lambda x, zz: np.sqrt(np.maximum(np.interp(zz, line[:, 1], line[:, 0]) ** 2 - np.asarray(x) ** 2, 1e-4))


def lantern_royal(rng) -> list[Part]:
    parts, z, h = _grand()
    face = _front(GRAND, z, h)
    parts.append(moon_seal("Moon seal", (0, 0.006, z + h * 0.53), 0.135, 0.016, face))
    # Silk cords fall from the crown on both sides and end in tassels.
    for s in (-1, 1):
        line = spline([(s * 0.2, 0.17, z + h + 0.03), (s * 0.235, 0.232, z + h * 0.84), (s * 0.26, 0.266, z + h * 0.66)], 8)
        parts.append(sweep("Side cord", "Coral", line, 0.008, 5, twist=True))
        parts += tassel((s * 0.262, 0.274, z + h * 0.68), 0.17, "Coral")
    return parts


def lantern_vault(rng) -> list[Part]:
    """The treasure: banded like a strongbox, with jade charms and a lock plate."""
    parts, z, h = _grand(hoops=())
    line = lantern_outline(GRAND, z, h)
    for k in (3, 7):
        band = [(line[k, 0] - 0.012, -0.026), (line[k, 0] + 0.012, -0.024), (line[k, 0] + 0.014, 0.0), (line[k, 0] + 0.012, 0.024), (line[k, 0] - 0.012, 0.026)]
        parts.append(buried(lathe("Vault band", "Brass", band, 36)).moved((0, 0, line[k, 1])))
        for i in range(12):
            a = (i + 0.5) * math.tau / 12
            parts.append(ball("Band rivet", "Brass", ((line[k, 0] + 0.013) * math.cos(a), (line[k, 0] + 0.013) * math.sin(a), line[k, 1]), 0.011, 6, 4))
    face = _front(GRAND, z, h)
    middle = z + h * 0.53
    a = np.arange(28) / 28 * math.tau
    plate = np.stack([0.1 * np.cos(a), 0.118 * np.sin(a) + 0.012 * np.cos(2 * a)], axis=1)
    y = float(face(0.0, middle)) + 0.002
    parts += [prism("Lock plate", "Brass", plate, 0.024, 0.006).moved((0, y, middle)),
              moon_seal("Moon seal", (0, y + 0.013, middle + 0.012), 0.066, 0.012, role="Jade"),
              ball("Keyhole", "Ink", (0, y + 0.012, middle - 0.072), (0.011, 0.005, 0.015), 8, 5)]
    # Jade rings swing from the upper band at the sides and the back.
    for deg in (0, 180, 270):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        r, zz = line[7, 0] + 0.03, line[7, 1] - 0.036
        parts += [ring("Charm link", "Brass", (r * c, r * s, zz + 0.016), 0.02, 0.005, 12, 4, axis=(-s, c, 0)),
                  ring("Treasure charm", "Jade", ((r + 0.012) * c, (r + 0.012) * s, zz - 0.052), 0.046, 0.013, 20, 6, axis=(c, s, 0))]
        parts += [p for p in tassel(((r + 0.02) * c, (r + 0.02) * s, zz - 0.108), 0.13, "Coral")]
    return parts


CURSED = ((0.14, 0.03), (0.27, 0.1), (0.325, 0.4), (0.27, 0.74), (0.15, 0.985))


def lantern_cursed(rng) -> list[Part]:
    """Eight dark ribs, a crooked stand, narrowed eyes and a paper charm that should not be peeled off."""
    z, h = 0.31, 0.68
    crooked = lambda p: np.stack([p[..., 0] + 0.022 * np.sin((p[..., 2] - z) / h * math.pi), p[..., 1] - 0.012 * np.sin((p[..., 2] - z) / h * math.tau), p[..., 2]], axis=-1)
    parts = paper_lantern(CURSED, z, h, ribs=8, rib="OakDark", rim=0.19, tail="Felt", hoops=(4, 8), steps=4, pull=0.09, shape=crooked)
    line = lantern_outline(CURSED, z, h)

    def face(x, zz):
        """The front of the bent, eight-sided paper."""
        sway = np.sin((np.asarray(zz) - z) / h * math.pi)
        x = np.asarray(x) - 0.022 * sway
        r = np.interp(zz, line[:, 1], line[:, 0])
        theta = np.arccos(np.clip(x / r, -0.98, 0.98))
        return r * (1 - 0.09 * (1 - np.cos(theta * 8)) / 2) * np.sin(theta) - 0.012 * np.sin((np.asarray(zz) - z) / h * math.tau)

    for s in (-1, 1):
        # Narrow at the outer end and slanting down to the middle.
        almond = lambda theta: (1 - 0.72 * np.clip(np.sin(theta), 0, 1) ** 0.8) * (0.8 + 0.2 * np.abs(np.cos(theta)))
        eye = patch("Seal eye", "Ink", (0, 0), (0.088, 0.05), lambda x, zz: 0 * x, 0.014, 0.006, 3, 24, almond)
        turn = rot("y", s * 20)
        v = eye.verts @ turn.T + np.array([s * 0.125 + 0.02, 0, 0.67])
        v[:, 1] += face(v[:, 0], v[:, 2])
        points = v.reshape(4, 25, 3)
        parts.append(buried(sheet("Seal eye", "Ink", points, eye.uv, wrap_cols=True)))
        at = np.array([s * 0.115 + 0.02, 0.0, 0.655])
        parts.append(ball("Eye slit", "Brass", at + (0, float(face(at[0], at[2])) + 0.013, 0), (0.0095, 0.006, 0.021), 10, 6))
    # The charm hangs from the cap and curls at its foot.
    u, v = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(0, 1, 9))
    zz = 0.965 - 0.235 * v
    x = 0.02 + 0.042 * u
    y = np.maximum(face(x, np.minimum(zz, 0.95)), 0.13 + 0.17 * v) + 0.012 + 0.05 * v ** 4
    strip = np.stack([x, y, zz], axis=-1)[::-1]
    parts.append(cloth("Paper charm", "Linen", strip, np.stack([x / 0.16, zz / 0.16], axis=-1)[::-1], 0.004))
    at = lambda xx, h01: (0.02 + xx, float(np.interp(h01, v[:, 0], y[:, 2])) + 0.004, 0.965 - 0.235 * h01)
    for start, end in (((-0.022, 0.2), (0.022, 0.2)), ((0.0, 0.12), (0.0, 0.62)), ((-0.024, 0.4), (0.024, 0.4)), ((-0.02, 0.62), (0.02, 0.62)), ((-0.02, 0.62), (-0.02, 0.78)),
                       ((0.02, 0.62), (0.02, 0.78))):
        parts.append(sweep("Charm mark", "Coral", [at(start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t) for t in np.linspace(0, 1, 4)], 0.0042, 4,
                           hint=(0, 1, 0), flat=0.6))
    return parts


# ---------------------------------------------------------------- props

def coin_pouch(rng) -> list[Part]:
    control = [(0.0, 0.004), (0.09, 0.002), (0.17, 0.02), (0.222, 0.085), (0.234, 0.165), (0.21, 0.26), (0.155, 0.35),
               (0.1, 0.405), (0.092, 0.425), (0.118, 0.465), (0.152, 0.5)]
    outline = spline(control, 17)
    outline[0] = control[0]
    height = outline[:, 1]
    # Gathers are deep at the cord and fade out over the full belly.
    depth = np.interp(height, [0.0, 0.12, 0.26, 0.4, 0.43, 0.5], [0.0, 0.006, 0.035, 0.13, 0.13, 0.07])

    def folds(theta, k=None, amount=None):
        wave = np.cos(9 * theta + 0.6 * np.sin(2 * theta)) * 0.7 + 0.3 * np.cos(4 * theta + 1.1)
        return 1 + (depth[k] if amount is None else amount) * wave

    around = 72
    body = lathe("Pouch", "Coral", outline, around, folds)
    # The bag leans and settles a little; the coins inside push the front out.
    lean = lambda p: np.stack([p[..., 0] * 1.03 + 0.012 * (p[..., 2] / 0.5) ** 2, p[..., 1] * 0.97, p[..., 2]], axis=-1)
    grid = lean(body.verts).reshape(len(outline), around + 1, 3)
    body = buried(sheet("Pouch", "Coral", grid, body.uv, wrap_cols=True))
    # The mouth is open, so the cloth needs an inside down to the coins.
    inside = grid[-4:][::-1] * np.array([0.93, 0.93, 1.0]) + np.array([0.0008, 0, 0.0])
    lining = buried(sheet("Pouch lining", "Coral", np.concatenate([grid[-1:], inside]), np.concatenate(
        [body.uv.reshape(len(outline), around + 1, 2)[-1:], body.uv.reshape(len(outline), around + 1, 2)[-4:][::-1]]), wrap_cols=True))
    parts = [body, lining]
    a = np.arange(36) / 36 * math.tau
    for zz in (0.406, 0.427):
        # Pulled tight: the cord lies on the outer folds and only dips a little between them.
        r = np.interp(zz, height, outline[:, 0]) * (1.07 + folds(a, amount=0.05) - 1) + 0.008
        path = lean(np.stack([r * np.cos(a), r * np.sin(a), zz + 0.003 * np.sin(2 * a + zz * 90)], axis=1))
        parts.append(sweep("Cord", "Linen", path, 0.0105, 6, closed=True, twist=True))
    knot = np.array([0.055, 0.125, 0.418])
    parts.append(ball("Cord knot", "Linen", knot, (0.024, 0.02, 0.02), 8, 5))
    front = lambda x, zz: np.sqrt(np.maximum(np.interp(zz, height, outline[:, 0]) ** 2 - np.asarray(x) ** 2, 1e-4)) * 0.97
    for dx, drop in ((-0.035, 0.12), (0.06, 0.15)):
        end = np.array([knot[0] + dx, 0, knot[2] - drop])
        end[1] = front(end[0], end[2]) + 0.016
        middle = (knot + end) / 2 + np.array([dx * 0.4, 0.024, 0.012])
        parts.append(sweep("Cord end", "Linen", spline([knot, middle, end], 9), 0.008, 6, twist=True))
        parts.append(ball("Cord bead", "Brass", end - np.array([0, 0, 0.008]), 0.016, 8, 5))
    seal = np.array([-0.045, 0, 0.17])
    parts.append(crescent("Pouch seal", "Brass", 0.082, 0.014, lambda x, zz: front(x + seal[0], zz + seal[2]) + 0.004).moved((seal[0], 0, seal[2])))
    coin = [(0.0, 0.0), (0.05, 0.0), (0.056, 0.004), (0.056, 0.011), (0.05, 0.0145), (0.045, 0.0115), (0.0, 0.0115)]
    for x, y, zz, tilt, turn in ((-0.03, 0.01, 0.455, 24, 0.4), (0.045, -0.02, 0.462, -28, 1.9), (0.0, 0.035, 0.482, 62, 1.2)):
        c, s, ct, st = math.cos(math.radians(tilt)), math.sin(math.radians(tilt)), math.cos(turn), math.sin(turn)
        matrix = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        parts.append(lathe("Coin", "Brass", coin, 20, planar=True).turned(matrix).moved((x, y, zz)))
    return parts


def moon_coffer(rng) -> list[Part]:
    """A treasure chest of planks under a stave lid, held by brass bands."""
    parts = []
    half_x, half_y, low, high = 0.585, 0.355, 0.1, 0.665
    parts.append(board("Coffer core", "OakDark", (0, 0, 0.385), (2 * half_x - 0.05, 2 * half_y - 0.05, 0.54), rng, 0.01))
    for k in range(3):
        z = low + (k + 0.5) * (high - low) / 3
        tall = (high - low) / 3 - 0.008
        for s in (-1, 1):
            parts.append(board("Coffer body", "Oak", (0, s * half_y, z), (2 * half_x, 0.05, tall), rng, 0.01))
            parts.append(board("Coffer body", "Oak", (s * half_x, 0, z), (0.05, 2 * half_y - 0.02, tall), rng, 0.01))
    for z in (0.095, 0.66):
        for s in (-1, 1):
            parts.append(board("Coffer rail", "OakDark", (0, s * 0.365, z), (1.24, 0.07, 0.062), rng, 0.012))
            parts.append(board("Coffer rail", "OakDark", (s * 0.595, 0, z), (0.07, 0.68, 0.062), rng, 0.012))
    for x in (-0.6, 0.6):
        for y in (-0.37, 0.37):
            parts.append(blob("Jade corner", "Jade", (x, y, 0.38), (0.062, 0.062, 0.31), 12, 7, (0.25, 0.45)))
            parts.append(blob("Coffer foot", "Brass", (x, y, 0.045), (0.066, 0.066, 0.045), 12, 6, (0.6, 0.8)))
    # Lid: staves laid along an arch, closed by plank ends.
    rise, reach, base = 0.32, 0.4, 0.685
    arch = lambda a, d=0.0: np.array([(reach + d) * math.cos(a), base + (rise + d) * math.sin(a)])
    count = 11
    for i in range(count):
        a0, a1 = i * math.pi / count, (i + 1) * math.pi / count
        p, q = arch(a0), arch(a1)
        middle, across = (p + q) / 2, q - p
        width = float(np.linalg.norm(across))
        stave = board("Arched lid", "OakLight", (0, 0, 0), (1.25, width - 0.006, 0.05), rng, 0.01)
        tilt = math.degrees(math.atan2(across[1], across[0])) + 180
        parts.append(stave.turned(rot("x", tilt)).moved((0, middle[0], middle[1])))
    a = np.linspace(0, math.pi, 15)
    end = np.array([arch(t, -0.025) for t in a])
    for s in (-1, 1):
        parts.append(prism("Lid end", "Oak", end[:, :], 0.05, 0.006).turned(rot("z", 90)).moved((s * 0.585, 0, 0)))
    # Bands run up the front, over the lid and down the back.
    for x in (-0.36, 0.36):
        line = [(x, 0.392, 0.1), (x, 0.392, 0.4), (x, 0.4, 0.66)] + [(x, *arch(t, 0.03)) for t in np.linspace(0.04, math.pi - 0.04, 17)] + [(x, -0.4, 0.66), (x, -0.392, 0.4), (x, -0.392, 0.1)]
        path = np.array(line)
        parts.append(_strap("Arched brass band", "Brass", path, 0.034, 0.011))
        parts += studs("Rivet", [(x, 0.4, z) for z in (0.17, 0.33, 0.54)], 0.014)
        parts += studs("Rivet", [(x, -0.4, z) for z in (0.17, 0.33, 0.54)], 0.014, (0, -1, 0))
    for s in (-1, 1):
        parts.append(board("Grip mount", "Brass", (s * 0.628, 0, 0.5), (0.03, 0.2, 0.085), rng, 0.01))
        grip = spline([(0, 0.082, 0.5), (0, 0.112, 0.42), (0, 0.07, 0.345), (0, -0.07, 0.345), (0, -0.112, 0.42), (0, -0.082, 0.5)], 17)
        parts.append(sweep("Side grip", "Brass", grip + (s * 0.668, 0, 0), 0.019, 8, hint=(1, 0, 0)))
        parts += [ball("Grip hinge", "Brass", (s * 0.655, y, 0.5), 0.028, 10, 6) for y in (-0.082, 0.082)]
    # Lock: a round plate with the crescent and a jade keyhole gem.
    t = np.arange(32) / 32 * math.tau
    parts += [prism("Lock plate", "Brass", np.stack([0.155 * np.cos(t), 0.155 * np.sin(t)], axis=1), 0.03, 0.008).moved((0, 0.405, 0.52)),
              moon_seal("Crescent lock", (0, 0.424, 0.52), 0.125, 0.018), ball("Lock gem", "Jade", (0.024, 0.424, 0.52), (0.04, 0.024, 0.04), 14, 8)]
    parts += tassel((0.2, 0.425, 0.6), 0.2, "Coral")
    parts += [lathe("Moon pedestal", "Jade", [(0.0, 0.98), (0.125, 0.985), (0.13, 1.01), (0.07, 1.035), (0.05, 1.065), (0.0, 1.07)], 20),
              crescent("Crest moon", "Brass", 0.125, 0.026, lambda x, z: 0 * x).turned(rot("y", -20)).moved((0, 0, 1.185)),
              ball("Crest pearl", "Cream", (0.03, 0, 1.18), 0.032, 12, 8)]
    return parts


def _strap(name, role, path, width, thick) -> Part:
    """A flat band ``width`` to either side of a path that stays in one X plane."""
    path = np.asarray(path, dtype=float)
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.array([1.0, 0.0, 0.0])
    out = np.cross(tangent, side)
    corner = lambda s, o: path + side * s * width + out * o * thick
    loop = [corner(-1, -0.4), corner(1, -0.4), corner(1, -0.4), corner(1, 0.5), corner(0.72, 1), corner(-0.72, 1), corner(-1, 0.5), corner(-1, -0.4)]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]) / 0.25
    points = np.array(loop)
    uv = np.stack(np.broadcast_arrays(along, (np.arange(len(loop)) * width / 1.5)[:, None]), axis=-1)
    band = sheet(name, role, points, uv)
    middle = np.einsum("ij,ij->i", band.normals.reshape(points.shape)[4], out)
    if middle.mean() < 0:
        band = sheet(name, role, points[::-1], uv[::-1])
    return buried(band)


def crate(rng) -> list[Part]:
    """A slatted fruit crate: posts, boards with gaps over a dark inside, nails and a branded moon."""
    parts = [board("Crate inside", "OakDark", (0, 0, 0.42), (0.86, 0.82, 0.76), rng, 0.01)]
    for x in (-0.445, 0.445):
        for y in (-0.425, 0.425):
            parts.append(board("Crate post", "OakDark", (x, y, 0.4), (0.09, 0.09, 0.8), rng, 0.014))
    for k in range(4):
        z = 0.105 + k * 0.197
        tall = 0.175 - rng.uniform(0, 0.012)
        for s in (-1, 1):
            parts.append(board("Crate plank", "OakLight" if (k + s) % 3 else "Oak", (0, s * 0.448, z), (0.985, 0.05, tall), rng, 0.012))
            parts.append(board("Side plank", "Oak" if k % 2 else "OakLight", (s * 0.468, 0, z), (0.05, 0.84, tall), rng, 0.012))
            parts += studs("Crate nail", [(x, s * 0.473, z + dz) for x in (-0.445, 0.445) for dz in (-0.045, 0.045)], 0.011, (0, s, 0))
    for i in range(5):
        parts.append(board("Lid plank", "OakLight" if i % 2 else "Oak", (-0.394 + i * 0.197, 0, 0.838), (0.183, 0.96, 0.052), rng, 0.014))
    for y in (-0.33, 0.33):
        parts.append(board("Lid batten", "OakDark", (0, y, 0.87), (0.94, 0.085, 0.03), rng, 0.01))
        parts += studs("Crate nail", [(-0.394 + i * 0.197, y, 0.885) for i in range(5)], 0.011, (0, 0, 1))
    t = np.arange(28) / 28 * math.tau
    parts += [prism("Crate stamp plate", "OakDark", np.stack([0.15 * np.cos(t), 0.15 * np.sin(t)], axis=1), 0.024, 0.006).moved((0, 0.478, 0.42)),
              moon_seal("Crate stamp", (0, 0.493, 0.42), 0.115, 0.014)]
    return parts


def steamer(rng) -> list[Part]:
    """Three stacked bamboo baskets with bound rims; the top one is open on pleated buns."""
    parts = []
    for k in range(3):
        z = k * 0.162
        parts.append(buried(lathe("Steamer basket", "Wicker", [(0.0, z + 0.004), (0.3, z + 0.004), (0.3, z + 0.004), (0.313, z + 0.03), (0.315, z + 0.13), (0.308, z + 0.156)], 28)))
        for zz, r in ((z + 0.017, 0.318), (z + 0.143, 0.32)):
            parts.append(lathe("Steamer rim", "OakLight", [(r - 0.024, zz - 0.02), (r - 0.004, zz - 0.02), (r + 0.007, zz - 0.012), (r + 0.007, zz + 0.012), (r - 0.004, zz + 0.02),
                                                           (r - 0.024, zz + 0.02), (r - 0.024, zz - 0.02)], 28))
        # Rattan binding where the bent rims overlap.
        for i in range(4):
            a = math.radians(38 + 90 * i + 25 * k)
            for zz in (z + 0.017, z + 0.143):
                for d in (-0.05, 0.0, 0.05):
                    tie = relief("Rattan tie", "OakDark", 0.012, 0.047, 0.007, rng, 0.003).moved((0, 0.323, zz))
                    parts.append(tie.turned(rot("z", math.degrees(a + d))))
    top = 0.44
    parts.append(buried(lathe("Steamer inside", "Wicker", [(0.0, top), (0.296, top), (0.296, top), (0.298, 0.488)][::-1], 28)))
    parts.append(lathe("Bun cloth", "Linen", [(0.0, top + 0.002), (0.25, top + 0.002), (0.262, top + 0.006), (0.25, top + 0.01), (0.0, top + 0.012)], 24,
                       lambda theta, k: 1 + 0.025 * np.sin(theta * 9) * (k in (1, 2, 3)), planar=True))
    for x, y, turn in ((-0.128, -0.078, 0.2), (0.13, -0.074, 1.7), (0.0, 0.146, 3.1)):
        parts.append(_bun().turned(rot("z", math.degrees(turn))).moved((x, y, top + 0.008)))
    return parts


def _bun() -> Part:
    profile = spline([(0.0, 0.0), (0.075, 0.002), (0.114, 0.03), (0.119, 0.065), (0.095, 0.106), (0.052, 0.134), (0.02, 0.142), (0.017, 0.152), (0.0, 0.158)], 15)
    depth = np.interp(profile[:, 1], [0.05, 0.1, 0.135, 0.15], [0.0, 0.06, 0.2, 0.25])
    pleats = lambda theta, k: 1 + depth[k] * np.cos(theta * 8 + profile[k, 1] * 22)
    return lathe("Dumpling", "Cream", np.concatenate([[(0.0, 0.0)], profile[1:-1], [(0.0, 0.158)]]), 32, pleats)


def teapot(rng) -> list[Part]:
    body = spline([(0.13, 0.03), (0.215, 0.075), (0.276, 0.17), (0.283, 0.25), (0.235, 0.355), (0.165, 0.415)], 15)
    line = [(0.0, 0.02), (0.13, 0.02), (0.142, 0.0), (0.158, 0.0), (0.16, 0.022), (0.15, 0.036), *body[1:], (0.158, 0.425), (0.14, 0.42), (0.0, 0.4)]
    face = lambda x, z: np.sqrt(np.maximum(np.interp(z, body[:, 1], body[:, 0]) ** 2 - np.asarray(x) ** 2, 1e-4))
    parts = [lathe("Tea pot", "Jade", line, 36),
             lathe("Lid", "Brass", [(0.0, 0.415), (0.17, 0.418), (0.182, 0.428), (0.176, 0.44), (0.15, 0.452), (0.085, 0.487), (0.032, 0.5), (0.024, 0.512), (0.0, 0.514)], 32),
             lathe("Lid knob", "Jade", [(0.0, 0.508), (0.02, 0.512), (0.045, 0.535), (0.046, 0.552), (0.028, 0.576), (0.0, 0.585)], 18)]
    spout = spline([(0.2, 0, 0.135), (0.315, 0, 0.17), (0.375, 0, 0.29), (0.45, 0, 0.415)], 13)
    parts.append(sweep("Spout", "Jade", spout, np.interp(np.linspace(0, 1, 13), [0, 0.35, 0.75, 1], [0.082, 0.055, 0.036, 0.034]), 14, hint=(0, 1, 0)))
    tip = spout[-1] - spout[-2]
    tip = tip / np.linalg.norm(tip)
    parts += [ring("Spout lip", "Brass", spout[-1] + tip * 0.008, 0.034, 0.0085, 20, 6, axis=tip),
              ball("Spout mouth", "Ink", (0, 0, 0), (0.028, 0.028, 0.004), 12, 5).turned(_facing(tip)).moved(spout[-1] + tip * 0.017)]
    handle = spline([(-0.225, 0, 0.36), (-0.33, 0, 0.405), (-0.39, 0, 0.3), (-0.355, 0, 0.16), (-0.25, 0, 0.115)], 19)
    parts.append(sweep("Tea handle", "OakDark", handle, np.interp(np.linspace(0, 1, 19), [0, 0.5, 1], [0.024, 0.031, 0.022]), 10, hint=(0, 1, 0)))
    for k in (2, 16):
        d = handle[k + 1] - handle[k - 1]
        parts.append(ring("Handle band", "Brass", handle[k], 0.028, 0.007, 16, 5, axis=d / np.linalg.norm(d)))
    parts.append(moon_seal("Tea moon", (0, 0.002, 0.235), 0.088, 0.011, face, role="Cream"))
    parts.append(ring("Pot line", "Brass", (0, 0, 0.36), float(np.interp(0.36, body[:, 1], body[:, 0])) + 0.001, 0.005, 36, 4))
    return parts


def _facing(axis) -> np.ndarray:
    """The turn that carries +Z to ``axis``."""
    z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    x = np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def teacup(rng) -> list[Part]:
    outer = spline([(0.082, 0.036), (0.112, 0.06), (0.135, 0.12), (0.143, 0.203)], 8)
    inner = spline([(0.135, 0.203), (0.126, 0.12), (0.1, 0.066), (0.0, 0.055)], 8)
    cup = [(0.0, 0.034), (0.058, 0.034), (0.062, 0.02), (0.076, 0.02), (0.078, 0.034), *outer[1:], (0.139, 0.208), *inner[:-1], (0.0, 0.055)]
    petals = lambda theta, k: 1 + (0.035 * np.cos(theta * 8) if k in (2, 3, 4) else 0 * theta)
    saucer = [(0.0, 0.0), (0.09, 0.0), (0.165, 0.012), (0.19, 0.026), (0.186, 0.032), (0.15, 0.022), (0.09, 0.014), (0.086, 0.02), (0.0, 0.02)]
    return [lathe("Cup", "Jade", cup, 32), ring("Cup rim", "Brass", (0, 0, 0.206), 0.139, 0.0058, 32, 5), ring("Cup line", "Brass", (0, 0, 0.1), 0.1305, 0.004, 32, 4),
            buried(lathe("Tea", "Citrus", [(0.137, 0.17), (0.0, 0.17)], 24, planar=True)), leaf("Tea leaf", "Leaf", (-0.05, 0.025, 0.173), (0.03, -0.012, 0.173), 0.026, fold=0.15, rows=9),
            lathe("Saucer", "Cream", saucer, 48, petals), ring("Saucer line", "Brass", (0, 0, 0.0235), 0.158, 0.003, 36, 4)]


def silk_roll(rng) -> list[Part]:
    """A bolt of cloth on a wooden core, tied with a band and with its loose end hanging out."""
    r, half, z = 0.166, 0.315, 0.175
    lay = rot("x", 90)
    soft = lambda theta, k: 1 + 0.008 * np.sin(theta * 3 + k * 0.7) + 0.012 * np.clip(np.cos(theta - 2.4), 0.8, 1)
    side = [(r - 0.012, -half), (r, -half + 0.012), (r - 0.002, -0.15), (r - 0.012, -0.045), (r - 0.014, 0.0), (r - 0.012, 0.045), (r - 0.002, 0.15), (r, half - 0.012), (r - 0.012, half)]
    bolt = [buried(lathe("Silk roll", "Tint", side, 36, soft))]
    # The ends show the layers as a spiral of cloth edges.
    turns, count = 4.5, 72
    a = np.linspace(0, turns * math.tau, count)
    radius = np.linspace(0.045, r - 0.016, count)
    for s in (-1, 1):
        bolt.append(buried(lathe("Silk roll", "Tint", [(0.0, 0.0), (r - 0.012, 0.0)][:: -s], 30, planar=True)).moved((0, 0, s * (half - 0.006))))
        bolt.append(sweep("Fabric spiral", "Tint", np.stack([radius * np.cos(a), s * radius * np.sin(a), 0 * a + s * (half - 0.004)], axis=1), 0.0095, 4, hint=(0, 0, 1)))
        bolt.append(lathe("Fabric core", "OakDark", [(0.0, -0.03), (0.034, -0.03), (0.036, 0.016), (0.03, 0.022), (0.0, 0.022)], 14, planar=True).turned(np.diag([1.0, s, s])).moved((0, 0, s * (half - 0.004))))
    parts = [p.turned(lay).moved((0, 0, z)) for p in bolt]
    # The loose end comes out from under the roll and lies on the table.
    v, u = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-1, 1, 13), indexing="ij")
    ripple = 0.007 * np.clip(v * 1.6 - 0.6, 0, 1) * (1 + np.sin(u * 7 + v * 2))
    flap = np.stack([0.02 + 0.21 * v, u * (half - 0.012), 0.004 + ripple], axis=-1)
    parts.append(cloth("Loose end", "Tint", flap[:, ::-1], np.stack([u * half / 0.16, v * 0.21 / 0.16], axis=-1)[:, ::-1], 0.005))
    parts.append(lathe("Fabric band", "Coral", [(r - 0.02, -0.03), (r - 0.006, -0.03), (r - 0.004, 0.0), (r - 0.006, 0.03), (r - 0.02, 0.03), (r - 0.02, -0.03)], 36).turned(lay).moved((0, 0, z)))
    knot = np.array([0.0, 0.0, z + r - 0.004])
    parts.append(ball("Band knot", "Coral", knot + (0, 0, 0.006), (0.026, 0.024, 0.016), 10, 6))
    for s in (-1, 1):
        bow = spline([knot, knot + (s * 0.05, 0.016, 0.018), knot + (s * 0.084, 0.0, 0.008), knot + (s * 0.05, -0.016, 0.004), knot], 11)
        parts.append(sweep("Band bow", "Coral", bow, 0.0085, 5, hint=(0, 1, 0), twist=True))
    return parts


def basket(rng) -> list[Part]:
    """A woven basket with a rope rim, two handles and market fruit."""
    wall = spline([(0.215, 0.012), (0.285, 0.09), (0.335, 0.22), (0.362, 0.395)], 8)
    inside = spline([(0.34, 0.395), (0.31, 0.24), (0.27, 0.2)], 4)
    parts = [lathe("Basket", "Wicker", [(0.0, 0.0), (0.2, 0.0), *wall, *inside, (0.0, 0.19)], 32)]
    a = np.arange(40) / 40 * math.tau
    for r, z, wide in ((0.354, 0.402, 0.0165), (0.222, 0.014, 0.012)):
        parts += coil("Basket lip", "OakLight", np.stack([r * np.cos(a), r * np.sin(a), 0 * a + z], axis=1), wide * 0.72, wide, 10, 2, 5, closed=True)
    for s in (-1, 1):
        grip = spline([(s * 0.345, -0.085, 0.39), (s * 0.378, -0.075, 0.45), (s * 0.388, 0, 0.478), (s * 0.378, 0.075, 0.45), (s * 0.345, 0.085, 0.39)], 11)
        parts.append(sweep("Basket handle", "OakDark", grip, 0.013, 6, hint=(1, 0, 0)))
    parts.append(buried(lathe("Fruit shade", "LeatherDark", [(0.328, 0.36), (0.0, 0.36)], 20, planar=True)))
    spots = [(0.0, 0.0, 0.435)] + [(0.205 * math.cos(k * math.tau / 6 + 0.3), 0.205 * math.sin(k * math.tau / 6 + 0.3), 0.4) for k in range(6)]
    for i, (x, y, z) in enumerate(spots):
        lean = rot("z", rng.uniform(0, 360)) @ rot("x", rng.uniform(-22, 22))
        peach = i % 2 == 0
        fruit = _peach() if peach else blob("Fruit", "Citrus", (0, 0, 0), (0.108, 0.108, 0.1), 18, 11, shape=_navel)
        stalk = [sweep("Fruit stalk", "OakDark", [(0, 0, 0.075), (0.004, 0, 0.1), (0.012, 0, 0.114)], 0.006, 5)]
        leaves = [leaf("Leaf", "Leaf", (0.004, 0, 0.098), (0.085, 0.035 * (-1) ** i, 0.098), 0.05, droop=0.022)]
        if peach:
            leaves.append(leaf("Leaf", "Leaf", (0.004, 0, 0.098), (-0.07, 0.03, 0.094), 0.04, droop=0.02))
        parts += [p.turned(lean).moved((x, y, z)) for p in (fruit, *stalk, *leaves)]
    return parts


def _navel(p):
    r = np.hypot(p[..., 0], p[..., 1])
    return np.stack([p[..., 0], p[..., 1], p[..., 2] - np.sign(p[..., 2]) * 0.018 * np.exp(-(r / 0.03) ** 2)], axis=-1)


def _peach() -> Part:
    def cleft(p):
        r = np.hypot(p[..., 0], p[..., 1])
        groove = 0.1 * np.exp(-(p[..., 0] / 0.018) ** 2) * (p[..., 1] > 0) * np.clip(p[..., 1] / 0.05, 0, 1)
        return np.stack([p[..., 0], p[..., 1] * (1 - groove), p[..., 2] - 0.026 * np.exp(-(r / 0.034) ** 2) * (p[..., 2] > 0)], axis=-1)
    return blob("Fruit", "Peach", (0, 0, 0), (0.112, 0.112, 0.106), 24, 11, shape=cleft)


def wind_chime(rng) -> list[Part]:
    """A garden bell under a turned cap, with a jade bead and a paper wish turning below."""
    parts = [bell("Bell", "Brass", (0, 0, 0.51), 0.175, 0.32, 28), ring("Bell band", "Brass", (0, 0, 0.36), 0.139, 0.008, 28, 5), ring("Bell band", "Brass", (0, 0, 0.225), 0.166, 0.008, 28, 5),
             lathe("Bell cap", "Jade", [(0.0, 0.49), (0.075, 0.495), (0.08, 0.51), (0.05, 0.53), (0.022, 0.555), (0.0, 0.56)], 18),
             sweep("String", "Coral", [(0, 0, 0.55), (0, 0, 0.65), (0, 0, 0.752)], 0.009, 5, twist=True), ring("Hang ring", "Brass", (0, 0, 0.776), 0.024, 0.006, 16, 5, axis=(0, 1, 0)),
             sweep("String", "Coral", [(0, 0, 0.47), (0, 0, 0.3), (0, 0, 0.12)], 0.006, 5, twist=True), ball("Clapper", "OakDark", (0, 0, 0.235), (0.045, 0.045, 0.034), 14, 8),
             ball("Jade bead", "Jade", (0, 0, 0.142), (0.022, 0.022, 0.026), 12, 8)]
    v, u = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-1, 1, 5), indexing="ij")
    turn = 0.55 * v
    x, z = 0.058 * u, 0.122 - 0.17 * v
    sway = 0.012 * np.sin(v * math.pi * 1.3)
    strip = np.stack([x * np.cos(turn), x * np.sin(turn) + sway, z], axis=-1)
    parts.append(cloth("Paper wish", "Linen", strip[::-1], np.stack([x / 0.16, z / 0.16], axis=-1)[::-1], 0.004))
    parts.append(moon_seal("Wish seal", (0, 0.012, 0.045), 0.036, 0.006, role="Coral").turned(rot("z", 14)))
    return parts


def key(rng) -> list[Part]:
    """The storehouse key: a moon in its bow, turned collars and a stepped bit."""
    t = np.arange(18) / 18 * math.tau
    bit = [(0.0, 0.03), (0.105, 0.03), (0.105, 0.066), (0.062, 0.066), (0.062, 0.09), (0.12, 0.09), (0.12, 0.135), (0.075, 0.135), (0.075, 0.158), (0.105, 0.158), (0.105, 0.19), (0.0, 0.19)]
    parts = [ring("Key bow", "Brass", (0, 0, 0.415), 0.108, 0.0175, 32, 8, axis=(0, 1, 0)),
             *[ball("Bow bead", "Brass", (0.125 * math.sin(a), 0, 0.415 + 0.125 * math.cos(a)), 0.02, 10, 7) for a in (0, math.pi / 2, -math.pi / 2)],
             crescent("Bow moon", "Brass", 0.072, 0.014, lambda x, z: 0 * x).turned(rot("y", -90)).moved((0, 0, 0.412)), ball("Bow gem", "Jade", (0, 0, 0.424), (0.026, 0.018, 0.026), 14, 8),
             lathe("Key stem", "Brass", [(0.0, 0.008), (0.018, 0.01), (0.0205, 0.02), (0.0205, 0.2), (0.03, 0.206), (0.032, 0.216), (0.022, 0.226), (0.021, 0.262), (0.034, 0.27), (0.038, 0.284), (0.026, 0.298),
                                         (0.024, 0.31), (0.0, 0.312)], 14)]
    # Each tooth is its own plate: a comb is not star-shaped.
    parts.append(prism("Key tooth", "Brass", [(0.0, 0.03), (0.062, 0.03), (0.062, 0.19), (0.0, 0.19)], 0.026, 0.004))
    for x1, z0, z1 in ((0.108, 0.033, 0.066), (0.124, 0.09, 0.133), (0.108, 0.156, 0.187)):
        parts.append(prism("Key tooth", "Brass", [(0.05, z0), (x1, z0), (x1, z1), (0.05, z1)], 0.028, 0.004))
    return parts


def _soft(outline) -> np.ndarray:
    """A closed (x, z) outline rounded through its points."""
    p = np.array([(x, z, 0.0) for x, z in outline])
    return spline(np.concatenate([p[-2:], p, p[:3]]), 4 * (len(p) + 4) + 1)[8:-12, :2]


def fish(rng) -> list[Part]:
    """A dried-fish decoy that a cat believes in."""
    def swim(p):
        t = np.clip((0.27 - p[..., 0]) / 0.56, 0, 1)  # nose to tail
        slim = np.interp(t, [0, 0.12, 0.4, 0.75, 1], [0.86, 1.0, 1.0, 0.62, 0.34])
        return np.stack([p[..., 0], p[..., 1] * slim + 0.02 * np.sin(t * 5) * t, p[..., 2] * slim], axis=-1)
    whole = blob("Fish", "Jade", (0, 0, 0.128), (0.28, 0.1, 0.122), 28, 19, shape=swim)
    # One skin, pale below: both halves share the row where the colour changes.
    waist, across = 7, 29
    under = (whole.faces < (waist + 1) * across).all(axis=1)
    parts = [buried(replace(whole, faces=whole.faces[~under])), buried(replace(whole, name="Fish belly", role="Cream", faces=whole.faces[under]))]
    fork = [(-0.02, 0.0), (-0.06, 0.06), (-0.125, 0.13), (-0.14, 0.115), (-0.108, 0.0), (-0.14, -0.1), (-0.125, -0.115), (-0.06, -0.055)]
    parts.append(prism("Fish tail", "Coral", _soft(fork), 0.02, 0.006).moved((-0.21, 0.013, 0.128)))
    fin = [(0.1, 0.0), (0.045, 0.055), (-0.03, 0.074), (-0.09, 0.05), (-0.12, 0.004)]
    parts.append(prism("Fish fin", "Coral", _soft(fin), 0.016, 0.005).moved((0.02, 0, 0.232)))
    for s in (-1, 1):
        side = prism("Fish fin", "Coral", _soft([(0.0, 0.0), (-0.035, 0.035), (-0.105, 0.022), (-0.115, -0.022), (-0.04, -0.022)]), 0.012, 0.004)
        parts.append(side.turned(rot("z", -s * 32) @ rot("x", s * 38)).moved((0.075, s * 0.094, 0.105)))
        parts += [ball("Fish eye ring", "Cream", (0.176, s * 0.077, 0.162), (0.032, 0.014, 0.032), 14, 7), ball("Fish eye", "Ink", (0.179, s * 0.087, 0.163), (0.021, 0.011, 0.021), 12, 7),
                  ball("Eye spark", "Cream", (0.185, s * 0.0965, 0.171), (0.006, 0.004, 0.006), 6, 4)]
        gill = [(0.115 - 0.028 * math.cos(b), s * (0.101 - 0.012 * abs(math.sin(b))), 0.128 + 0.066 * math.sin(b)) for b in np.linspace(-1.25, 1.25, 9)]
        parts.append(sweep("Gill", "Jade", gill, 0.0065, 5, hint=(0, s, 0)))
    az = np.radians(np.linspace(-34, 34, 11))
    low = -0.034 + 0.014 * (az / az[-1]) ** 2
    level = np.sqrt(1 - (low / 0.122) ** 2)
    lips = swim(np.stack([0.28 * level * np.cos(az), 0.1 * level * np.sin(az), low], axis=1))
    parts.append(sweep("Fish mouth", "Ink", lips + (0, 0, 0.128), 0.0042, 5))
    return parts


def smoke_pot(rng) -> list[Part]:
    """A glazed jar tied with cord under a pierced brass lid."""
    body = spline([(0.115, 0.024), (0.19, 0.055), (0.232, 0.13), (0.226, 0.21), (0.172, 0.305), (0.128, 0.345), (0.132, 0.38)], 15)
    face = lambda x, z: np.sqrt(np.maximum(np.interp(z, body[:, 1], body[:, 0]) ** 2 - np.asarray(x) ** 2, 1e-4))
    parts = [lathe("Smoke pot", "IndigoGlaze", [(0.0, 0.012), (0.1, 0.012), (0.106, 0.0), (0.124, 0.0), (0.126, 0.02), *body[1:], (0.0, 0.38)], 32),
             lathe("Pot lid", "Brass", [(0.0, 0.374), (0.138, 0.376), (0.148, 0.386), (0.142, 0.398), (0.112, 0.42), (0.06, 0.438), (0.03, 0.442), (0.0, 0.442)], 28),
             ball("Lid knob", "Brass", (0, 0, 0.448), (0.026, 0.026, 0.02), 12, 7)]
    for i in range(6):
        a = i * math.tau / 6
        hole = ball("Lid hole", "Ink", (0, 0, 0), (0.015, 0.015, 0.004), 10, 5).turned(_facing((0.5 * math.cos(a), 0.5 * math.sin(a), 0.86)))
        parts.append(hole.moved((0.093 * math.cos(a), 0.093 * math.sin(a), 0.4285)))
    a = np.arange(36) / 36 * math.tau
    for z in (0.334, 0.354):
        r = float(np.interp(z, body[:, 1], body[:, 0])) + 0.007
        parts.append(sweep("Pot band", "Coral", np.stack([r * np.cos(a), r * np.sin(a), 0 * a + z], axis=1), 0.0105, 6, closed=True, twist=True))
    knot = np.array([0.075, 0.12, 0.342])
    parts.append(ball("Band knot", "Coral", knot, (0.022, 0.018, 0.018), 8, 5))
    for dx, z in ((-0.012, 0.235), (0.05, 0.215)):
        x = knot[0] + dx
        end = np.array([x, float(face(x, z)) + 0.01, z])
        half = np.array([knot[0] + dx * 0.6, float(face(knot[0] + dx * 0.6, 0.29)) + 0.012, 0.29])
        parts += [sweep("Band end", "Coral", spline([knot, half, end], 8), 0.0075, 5, twist=True), ball("Band bead", "Brass", end - (0, -0.002, 0.006), 0.0135, 8, 5)]
    parts.append(moon_seal("Pot moon", (-0.045, 0.003, 0.165), 0.068, 0.011, face))
    return parts


def delivery_cart(rng) -> list[Part]:
    """A four-wheeled barrow with spoked wheels, slatted sides and a tarpaulin tied over the load."""
    parts = []
    for i in range(6):
        parts.append(board("Bed plank", "OakLight" if i % 2 else "Oak", (-0.49 + i * 0.196, 0, 0.535), (0.186, 1.62, 0.055), rng, 0.012))
    for x in (-0.36, 0.36):
        parts.append(board("Cart beam", "OakDark", (x, 0, 0.475), (0.09, 1.58, 0.075), rng, 0.014))
    for y in (-0.56, 0.56):
        parts.append(board("Axle block", "OakDark", (0, y, 0.4), (1.0, 0.11, 0.1), rng, 0.016))
        axle = lathe("Axle", "Brass", [(0.0, -0.705), (0.024, -0.7), (0.026, 0.7), (0.0, 0.705)], 10).turned(rot("y", 90)).moved((0, y, 0.31))
        parts.append(axle)
        for x in (-0.645, 0.645):
            parts += [p.moved((x, y, 0.31)) for p in _wheel(math.copysign(1, x))]
    for x in (-0.575, 0.575):
        for y in (-0.79, 0.79):
            parts += [board("Corner post", "OakDark", (x, y, 0.79), (0.085, 0.085, 0.6), rng, 0.014), ball("Post cap", "Brass", (x, y, 1.095), (0.05, 0.05, 0.034), 12, 6)]
        for k in range(3):
            parts.append(board("Side board", "OakLight" if k % 2 else "Oak", (x, 0, 0.655 + k * 0.168), (0.045, 1.52, 0.142), rng, 0.012))
        parts.append(board("Side stay", "OakDark", (x + math.copysign(0.03, x), 0, 0.81), (0.03, 0.07, 0.5), rng, 0.01))
        # Shafts rise to a comfortable grip.
        shaft = spline([(x * 0.92, 0.6, 0.47), (x * 0.94, 0.95, 0.485), (x * 0.96, 1.3, 0.55), (x * 0.96, 1.6, 0.66)], 13)
        parts += [sweep("Cart handle", "OakDark", shaft, np.interp(np.linspace(0, 1, 13), [0, 0.7, 1], [0.036, 0.032, 0.026]), 8), _sleeve("Handle grip", "Leather", shaft[-4:], 0.034),
                  ring("Handle ring", "Brass", shaft[4], 0.037, 0.008, 14, 5, axis=(0, 1, 0))]
    for y in (-0.79, 0.79):
        for k in range(3):
            parts.append(board("Tail board", "Oak" if k % 2 else "OakLight", (0, y, 0.655 + k * 0.168), (1.07, 0.045, 0.142), rng, 0.012))
    # Tarpaulin over boxes: three soft swells, tied down with cord.
    swell = lambda x, y: 0.05 + 0.085 * np.exp(-((x + 0.18) / 0.3) ** 2 - ((y + 0.38) / 0.3) ** 2) + 0.1 * np.exp(-((x - 0.2) / 0.28) ** 2 - ((y - 0.08) / 0.3) ** 2) + 0.06 * np.exp(-((x + 0.12) / 0.3) ** 2 - ((y - 0.5) / 0.24) ** 2)
    parts.append(drape("Cart Cloth", "Tint", (0.6, 0.815), 0.06, 1.085, 0.13, 84, lambda x, y: swell(x, y) * 0.95, 18, 7))
    for y in (-0.27, 0.27):
        x = np.linspace(-0.6, 0.6, 19)
        top = 1.095 + swell(x, 0 * x + y) * 0.95 * (1 - np.maximum(np.abs(x) / 0.6, abs(y) / 0.815) ** 4)
        line = np.concatenate([[(-0.632, y, 0.93), (-0.628, y, 1.03)], np.stack([x, 0 * x + y, top], axis=1), [(0.628, y, 1.03), (0.632, y, 0.93)]])
        parts.append(sweep("Cart rope", "Linen", line, 0.011, 6, twist=True))
        parts += [ball("Rope peg", "Brass", (s * 0.632, y, 0.915), 0.022, 8, 6) for s in (-1, 1)]
    t = np.arange(28) / 28 * math.tau
    plate = prism("Cart plate", "OakDark", np.stack([0.17 * np.cos(t), 0.17 * np.sin(t)], axis=1), 0.03, 0.008).moved((0, -0.822, 0.82))
    return parts + [plate, moon_seal("Cart moon", (0, -0.84, 0.82), 0.135, 0.016, back=True)]


def _sleeve(name, role, path, radius) -> Part:
    return sweep(name, role, path, radius, 8)


def _wheel(side) -> list[Part]:
    """A spoked wheel about the X axis."""
    lay = rot("y", 90)
    felloe = lathe("Wheel", "OakDark", [(0.228, -0.034), (0.29, -0.034), (0.29, 0.034), (0.228, 0.034), (0.228, -0.034)], 28)
    tyre = lathe("Wheel rim", "Brass", [(0.288, -0.04), (0.305, -0.04), (0.31, 0.0), (0.305, 0.04), (0.288, 0.04), (0.288, -0.04)], 28)
    hub = lathe("Wheel hub", "OakDark", [(0.0, -0.06), (0.05, -0.058), (0.066, -0.03), (0.066, 0.03), (0.05, 0.058), (0.0, 0.06)], 14)
    parts = [felloe, tyre, hub]
    for k in range(8):
        a = k * math.tau / 8
        spoke = sweep("Wheel spoke", "OakLight", [(0.05 * math.cos(a), 0.05 * math.sin(a), 0), (0.14 * math.cos(a), 0.14 * math.sin(a), 0), (0.235 * math.cos(a), 0.235 * math.sin(a), 0)], (0.021, 0.017, 0.019), 6)
        parts.append(spoke)
    parts.append(ball("Hub cap", "Brass", (0, 0, side * 0.06), (0.036, 0.036, 0.022), 12, 6))
    return [p.turned(lay) for p in parts]


PROPS = {"lantern_paper": lantern_paper, "lantern_bell": lantern_bell, "lantern_royal": lantern_royal, "lantern_cursed": lantern_cursed,
         "lantern_vault": lantern_vault, "moon_coffer": moon_coffer, "coin_pouch": coin_pouch, "delivery_cart": delivery_cart, "steamer": steamer,
         "teapot": teapot, "teacup": teacup, "silk_roll": silk_roll, "basket": basket, "crate": crate, "wind_chime": wind_chime, "key": key,
         "fish": fish, "smoke_pot": smoke_pot}

BUILDERS = {**PROPS, **market_figures.FIGURES, **market_street.STREET}
PIECES = tuple(BUILDERS)


def build(name: str, seed: int = 221022) -> list[Part]:
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    return BUILDERS[name](rng)
