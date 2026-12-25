"""Bring a generated mesh's base colour back to its input picture.

Image-to-3D models guess an albedo that is darker than the picture (wood by about 1.6 times, bare metal hardly at all).
The master is rendered without light from the input's own view, laid over the picture, and the ratio between the two is
learned per colour, so each material gets its own correction and the texture's detail stays. The result is a small colour
table that ``game_bake`` applies to the baked map. Only ``main`` needs Blender.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

Array = np.ndarray
GRID = 17              # nodes per channel of the table, evenly spaced in sRGB
SIDE = 192             # both pictures are cropped to the object and shrunk to this
SPREAD = 9.0           # reach of a sample in Lab units; lightness counts half
PRIOR = 40.0           # samples' worth of the overall ratio mixed in where few colours were seen
HUE = 6.0              # degrees two linear colours may turn apart and still be the same material
FLOOR = 0.02           # linear offset that keeps nearly black channels from exploding
GAIN = (0.6, 2.2)
MIN_OVERLAP = 0.85     # silhouettes that agree less than this are not compared


def linear(srgb: Array) -> Array:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def encoded(light: Array) -> Array:
    light = np.clip(light, 0, 1)
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)


def lab(light: Array) -> Array:
    matrix = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    x = light @ matrix.T / (0.95047, 1.0, 1.08883)
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def fitted(image) -> tuple[Array, Array]:
    """(linear colour, coverage) of the cut-out object, cropped to its box and shrunk to ``SIDE`` squared."""
    from PIL import Image
    data = np.asarray(image.convert("RGBA"), dtype=float) / 255
    ys, xs = np.nonzero(data[..., 3] > 0.5)
    data = data[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    layers = np.concatenate([linear(data[..., :3]) * data[..., 3:], data[..., 3:]], axis=-1).astype(np.float32)
    small = np.stack([np.asarray(Image.fromarray(layers[..., k]).resize((SIDE, SIDE), Image.Resampling.BOX)) for k in range(4)], axis=-1)
    return small[..., :3] / np.maximum(small[..., 3:], 1e-3), small[..., 3]


def pairs(render, picture) -> tuple[Array, Array]:
    """Linear colours of the same spots of the object in both pictures, the outline left out."""
    from scipy.ndimage import binary_erosion
    (a, inside_a), (b, inside_b) = fitted(render), fitted(picture)
    both = binary_erosion((inside_a > 0.99) & (inside_b > 0.99), iterations=3)
    return a[both], b[both]


def colour_table(mine: Array, wanted: Array, seed: int = 0) -> Array:
    """(GRID, GRID, GRID, 3) linear gains for sRGB nodes: the ratio seen around each colour, falling back to the overall one."""
    if len(mine) > 6000:
        chosen = np.random.default_rng(seed).choice(len(mine), 6000, replace=False)
        mine, wanted = mine[chosen], wanted[chosen]
    ratio = np.log((wanted + FLOOR) / (mine + FLOOR))
    # The model never lies exactly over the picture. A spot that is coral here and wood there teaches nothing about coral:
    # only spots of the same hue count, and a small part that found none keeps the overall gain.
    own, seen = (x + FLOOR for x in (mine, wanted))
    turn = np.degrees(np.arccos(np.clip((own * seen).sum(axis=1) / (np.linalg.norm(own, axis=1) * np.linalg.norm(seen, axis=1)), -1, 1)))
    same = np.exp(-0.5 * (turn / HUE) ** 2)
    kept = same > 0.5 if (same > 0.5).sum() > 100 else np.ones(len(same), dtype=bool)
    # The overall gain changes the light only; what tint a colour gets must come from that colour.
    overall = np.full(3, np.median(ratio[kept].mean(axis=1)))
    scale = np.array([0.5, 1.0, 1.0]) / SPREAD
    samples = lab(mine) * scale
    trust = same.copy()

    def around(points: Array) -> Array:
        found = np.empty_like(points)
        for start in range(0, len(points), 512):
            part = points[start:start + 512]
            weight = np.exp(-0.5 * ((part[:, None] - samples[None]) ** 2).sum(axis=-1)) * trust
            found[start:start + 512] = (weight @ ratio + PRIOR * overall) / (weight.sum(axis=1, keepdims=True) + PRIOR)
        return found

    # Highlights, shadows and misplaced edges in the picture are outliers of their own colour: they lose their say.
    for _ in range(4):
        miss = np.linalg.norm(ratio - around(samples), axis=1)
        trust = same / (1 + (miss / max(np.median(miss[kept]) * 0.7, 0.03)) ** 2)
    axis = np.linspace(0, 1, GRID)
    nodes = lab(linear(np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1))).reshape(-1, 3)
    return np.clip(np.exp(around(nodes * scale)), *GAIN).reshape(GRID, GRID, GRID, 3)


def corrected(srgb: Array, table: Array) -> Array:
    """sRGB colours (..., 3) with the table's gains, looked up between its nodes."""
    from scipy.ndimage import map_coordinates
    where = np.clip(srgb, 0, 1).reshape(-1, 3).T * (GRID - 1)
    gain = np.stack([map_coordinates(table[..., k], where, order=1, mode="nearest") for k in range(3)], axis=-1)
    return encoded(linear(srgb) * gain.reshape(srgb.shape)).astype(srgb.dtype)


def difference(mine: Array, wanted: Array) -> dict[str, float]:
    gap = lab(np.clip(mine, 0, 1)) - lab(wanted)
    return {"lightness": round(float(gap[:, 0].mean()), 2), "deltaE": round(float(np.linalg.norm(gap, axis=1).mean()), 2)}


def match(render, picture) -> tuple[Array, dict]:
    mine, wanted = pairs(render, picture)
    table = colour_table(mine, wanted)
    after = linear(corrected(encoded(mine), table))
    return table, {"samples": len(mine), "before": difference(mine, wanted), "after": difference(after, wanted)}


def main(argv: list[str] | None = None) -> int:
    from PIL import Image

    from . import mesh_review, progress_line

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--view", help="AZIMUTH,ELEVATION of the input camera when the generator knows it")
    parser.add_argument("--table", required=True, type=Path)
    parser.add_argument("--stats", required=True, type=Path)
    args = parser.parse_args(argv)
    view = tuple(float(v) for v in args.view.split(",")) if args.view else None
    print(progress_line(0, 2, "입력 그림의 시점 찾는 중"), flush=True)
    found = mesh_review.align_to_input(args.master, args.input, None, view) if mesh_review.has_cutout(args.input) else None
    stats = {"view": found, "applied": False}
    if found and found["silhouetteIoU"] >= MIN_OVERLAP:
        print(progress_line(1, 2, "입력 그림과 색 비교 중"), flush=True)
        mesh_review._load("master", args.master)
        scene, objects, _, _ = mesh_review._stage(768, mesh_review.view_direction(found["azimuth"], found["elevation"]))
        mesh_review._unlit(objects)
        scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0
        shot = Path(tempfile.mkdtemp(prefix="colour-match-")) / "unlit.png"
        mesh_review._render(scene, shot, standard=True)
        with Image.open(shot) as render, Image.open(args.input) as picture:
            table, measured = match(render, picture)
        np.save(args.table, table.astype(np.float32))
        stats |= {"applied": True, **measured}
    args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), "utf-8")
    print(progress_line(2, 2, "색 비교 완료"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
