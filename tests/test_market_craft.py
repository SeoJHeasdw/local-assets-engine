import colorsys
import subprocess
import sys

import numpy as np
import pytest

from local_assets_engine.tools import craft_maps, craft_shapes, market_craft as craft


def corners(part):
    return (part.verts[part.faces[:, k]] for k in range(3))


@pytest.fixture(scope="module")
def pieces():
    return {name: craft.build(name) for name in craft.PIECES}


@pytest.mark.parametrize("name", craft.PIECES)
def test_parts_face_outward_with_matching_normals(pieces, name):
    for part in pieces[name]:
        a, b, c = corners(part)
        cross = np.cross(b - a, c - a)
        assert np.isfinite(part.verts).all() and np.isfinite(part.uv).all(), part.name
        assert np.allclose(np.linalg.norm(part.normals, axis=1), 1, atol=1e-6), part.name
        agree = np.einsum("ij,ikj->ik", cross, part.normals[part.faces]).min(axis=1) > -1e-9
        # Tight folds (a bow, a scalloped hem, the worn corner of a stone) round a few normals past a face.
        assert agree.mean() > 0.9, part.name
        if not part.open:  # the design hides the edge of an open part inside another one
            assert np.einsum("ij,ij->i", a - part.verts[0], np.cross(b - part.verts[0], c - part.verts[0])).sum() > 0, f"{part.name} is inside out"
            _, weld = np.unique(part.verts.round(6), axis=0, return_inverse=True)
            f = weld.reshape(-1)[part.faces]
            edges = {(i, j) for k in range(3) for i, j in zip(f[:, k], f[:, (k + 1) % 3]) if i != j}
            assert all((j, i) in edges for i, j in edges), f"{part.name} has a hole or a turned face"


def test_build_repeats_and_keeps_the_game_contract(pieces):
    first, again = craft.build("stall", 5), craft.build("stall", 5)
    assert all(np.array_equal(a.verts, b.verts) and np.array_equal(a.uv, b.uv) for a, b in zip(first, again))
    names = {(p.name, p.role) for p in first}
    # Moonlight moves these with the wind, lights Paper and recolours Tint; its props stand on the cloth at 1.4075.
    assert {("Canopy", "Tint"), ("Valance", "Tint"), ("Scallop", "Brass"), ("Color Cloth", "Tint")} <= names
    assert next(p for p in first if p.name == "Color Cloth").verts[:, 2].max() == pytest.approx(1.4075)
    # The game writes on these two faces.
    assert max(p.verts[:, 1].max() for p in pieces["sign_frame"] if p.name == "Sign inset") == pytest.approx(0.1)
    assert min(p.verts[:, 1].min() for p in pieces["entry_arch"] if p.name == "Welcome sign") == pytest.approx(-0.58)
    for name, parts in pieces.items():
        assert {p.role for p in parts} <= set(craft_maps.MAKERS), name
        assert sum(len(p.faces) for p in parts) < 18_000, name
        if name.startswith("lantern"):
            assert {p.name for p in parts if p.role == "Paper"} == {"Light"}
    for name in ("delivery_cart", "screen", "silk_roll", "stall"):
        assert any(p.role == "Tint" for p in pieces[name]), name


def test_figures_keep_the_parts_a_game_animates(pieces):
    """Moonlight finds these by name among the root's children and moves them about their own pivots."""
    nodes = {name: {(p.name, p.pivot, p.parent) for p in pieces[name]} for name in ("player", "merchant", "cat")}
    count = lambda name, part: sum(n == part and parent is None for n, _, parent in nodes[name])
    pairs = {"Eye": 2, "Foot": 2, "Head": 1, "Body": 1}
    for name, more in (("player", {"Ear": 2, "Delivery Paw": 2, "Backpack": 1}), ("merchant", {"Delivery Paw": 2, "Apron": 1, "Merchant hat": 1}),
                       ("cat", {"Pointy Ear": 2, "Paw": 2, "Collar": 1})):
        assert {part: count(name, part) for part in {**pairs, **more}} == {**pairs, **more}
        roots = {(n, pivot) for n, pivot, parent in nodes[name] if parent is None}
        assert all(parent in roots for _, _, parent in nodes[name] if parent)
        assert all(pivot[1] > 0 for n, pivot, _ in nodes[name] if n == "Eye")  # +Y is the front
    # The game puts the paws here itself, first the left one, so they must be modelled about this point.
    assert [p.pivot for p in pieces["player"] if p.name == "Delivery Paw"] == [(-0.46, 0.02, 0.77), (0.46, 0.02, 0.77)]
    assert next(p.pivot for p in pieces["player"] if p.name == "Backpack")[1] < 0
    assert sum(p.role == "FurTint" for p in pieces["player"]) >= 4


def test_fbx_half_turn_leaves_animated_parts_unrotated():
    """A game that sets a part's rotation from zero must not turn its back to the front."""
    script = """
import numpy as np
from local_assets_engine.tools import market_build as mb
mb.crafted('cat', 1); mb.bpy.context.view_layer.update()
world = lambda o: np.array([(o.matrix_world @ v.co)[:] for v in o.data.vertices])
roots = [o for o in mb.PARTS if o.parent is None]; before = {o.name: world(o) for o in mb.PARTS}
still = [o for o in mb.PARTS if not o.name.startswith('Pointy Ear')]
mb.half_turned(roots, still); mb.bpy.context.view_layer.update()
for o in mb.PARTS:
    assert np.allclose(world(o), before[o.name] * (-1, -1, 1), atol=1e-5), o.name
    assert (abs(o.rotation_euler.z) > 3) == (o.name.startswith('Pointy Ear')), o.name
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


def test_wood_grain_keeps_one_scale_along_each_board():
    rng = np.random.default_rng(0)
    for size in ((2.0, 0.1, 0.1), (0.1, 0.1, 0.8)):
        part = craft_shapes.board("b", "Oak", (0, 0, 0), size, rng)
        length = max(size)
        assert np.ptp(part.uv[:, 0]) == pytest.approx(length / craft_maps.TILE["Oak"][0], rel=0.05)


@pytest.mark.parametrize("role", list(craft_maps.MAKERS))
def test_every_role_tiles_and_has_a_colour(role):
    assert role in craft_maps.TILE and role in craft_maps.ROLES
    maps = craft_maps.role_maps(role, (0.6, 0.5, 0.4), 0.6, 0.0, size=128)
    for kind, data in maps.items():
        assert np.isfinite(data).all() and 0 <= data.min() and data.max() <= 1, kind
        if role != "Leaf":  # one leaf per repeat across V
            for axis in (0, 1):
                gray = np.moveaxis(data[..., :3].mean(axis=2), axis, 0)
                step = np.abs(np.diff(gray, axis=0)).mean(axis=1)
                assert np.abs(gray[0] - gray[-1]).mean() <= step.max() * 1.5 + 0.01, (kind, axis)


@pytest.mark.parametrize("role", ["Oak", "Brass", "Tint", "Paper"])
def test_role_maps_tile_and_keep_the_palette_colour(role):
    color = {"Oak": (0.592, 0.392, 0.224), "Brass": (0.851, 0.675, 0.38), "Tint": (1, 1, 1), "Paper": (0.965, 0.82, 0.545)}[role]
    maps = craft_maps.role_maps(role, color, 0.7, 0.55 if role == "Brass" else 0.0, size=256)
    base, normal, mask = maps["basecolor"], maps["normal"], maps["metallicsmoothness"]
    for data in (base, normal, mask):
        assert data.shape[:2] == (256, 256) and 0 <= data.min() and data.max() <= 1
        gray = data[..., :3].mean(axis=2)
        inner = np.abs(np.diff(gray, axis=0)).mean(), np.abs(np.diff(gray, axis=1)).mean()
        seam = np.abs(gray[0] - gray[-1]).mean(), np.abs(gray[:, 0] - gray[:, -1]).mean()
        assert seam[0] <= inner[0] * 2 + 1e-3 and seam[1] <= inner[1] * 2 + 1e-3
    if role == "Tint":  # the game multiplies its own colour in
        assert base.mean() > 0.85 and np.ptp(base.reshape(-1, 3).mean(axis=0)) < 0.01
    else:
        assert np.allclose(base.reshape(-1, 3).mean(axis=0), color, atol=0.02)
        assert colorsys.rgb_to_hsv(*base.reshape(-1, 3).mean(axis=0))[0] == pytest.approx(colorsys.rgb_to_hsv(*color)[0], abs=0.02)
    assert (normal[..., 2] > 0.5).all()
    assert abs(1 - mask[..., 3].mean() - 0.7) < 0.03 and mask[..., 1].min() >= 0.55


def test_twisted_cord_closes_on_whole_weave_repeats():
    a = np.arange(24) / 24 * np.pi * 2
    cord = craft_shapes.sweep("Cord", "Linen", np.stack([np.cos(a), np.sin(a), 0 * a], axis=1) * 0.1, 0.01, 6, closed=True, twist=True)
    uv = cord.uv.reshape(25, 7, 2)
    repeats = (uv[:, -1] - uv[:, 0]) * craft_maps.THREADS / 2
    assert np.allclose(repeats, repeats.round(), atol=1e-9)
