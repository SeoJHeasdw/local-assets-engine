import numpy as np
import pytest

from local_assets_engine.presets import PresetError
from local_assets_engine.recipes.creature_kit import PIECES, prepare
from local_assets_engine.tools import creature_shapes as shapes
from local_assets_engine.tools.creature_texels import on_surface, paint_maps, sparse_grid, tangent_normal, texels
from local_assets_engine.tools.uv_charts import shared_texels, split_overlaps


def test_creature_pieces_reject_unknown_or_empty():
    for pieces in ([], ["../outside"], "lumbo"):
        with pytest.raises(PresetError):
            prepare({"pieces": pieces}, {}, None)


def test_creature_pieces_keep_kit_order_and_default_to_all():
    params, _ = prepare({"pieces": ["player", "lumbo", "player"]}, {}, None)
    assert params["pieces"] == ["lumbo", "player"]
    assert prepare({}, {}, None)[0]["pieces"] == list(PIECES)
    assert set(PIECES) == set(shapes.PIECES)


@pytest.mark.parametrize("name", list(shapes.PIECES))
def test_shapes_sit_on_the_ground_at_their_intended_height(name):
    spec = shapes.PIECES[name]()
    size = shapes.measure(spec)
    assert abs(size["height"] - spec.height) < 0.12 * spec.height
    assert size["bottom"] < 0.05
    assert all(prim.mat in spec.mats for prim in spec.prims if prim.op == "union")
    assert all(paint.mat in spec.mats for paint in spec.paints)


@pytest.mark.parametrize("name", list(shapes.PIECES))
def test_eyes_land_on_the_front_of_the_face(name):
    spec = shapes.PIECES[name]()
    assert len(spec.eyes) == 2
    for eye in spec.eyes:
        point, normal = shapes.raycast_front(spec, eye.x, eye.z)
        assert abs(spec.sdf(point[None])[0]) < 1e-3
        assert normal[1] < -0.3


def test_player_parts_name_humanoid_bones():
    spec = shapes.player()
    bones = set(shapes.PLAYER_BONES)
    assert {"Hips", "Spine", "Head", "LeftUpperArm", "RightHand", "LeftFoot"} <= bones
    assert all(prim.bone in bones for prim in spec.prims if prim.op == "union")
    for name, (_, _, parent) in shapes.PLAYER_BONES.items():
        assert parent == "" or parent in bones


def test_player_skeleton_has_two_chest_bones_for_humanoid_auto_map():
    bones = shapes.PLAYER_BONES
    assert bones["UpperChest"][2] == "Chest"
    assert bones["Neck"][2] == "UpperChest"
    assert bones["LeftShoulder"][2] == bones["RightShoulder"][2] == "UpperChest"
    assert bones["Chest"][1] == bones["UpperChest"][0]


def test_player_weight_splits_feed_the_unposed_bones_and_keep_each_family():
    names = list(shapes.PLAYER_BONES)
    col = names.index
    p = np.array([
        [0.13, 0.0, 1.38],     # top of the left shoulder
        [0.098, -0.15, 0.03],  # left boot front
        [0.0, -0.13, 1.20],    # middle of the chest
        [-0.13, 0.0, 1.38],    # right shoulder, already at four influences
    ])
    w = np.zeros((len(p), len(names)))
    w[0, col("Chest")] = 1.0
    w[1, col("LeftFoot")] = 1.0
    w[2, col("Chest")] = 1.0
    w[3, [col("Chest"), col("RightUpperArm"), col("Neck"), col("Spine")]] = [0.55, 0.25, 0.12, 0.08]
    out = shapes.split_player_weights(w, p)
    assert out[0, col("LeftShoulder")] > 0.9
    assert out[1, col("LeftToes")] == 1.0
    assert out[2, col("Chest")] == 1.0
    assert ((out > 0.01).sum(axis=1) <= 4).all()
    torso = [col(n) for n in ("Chest", "UpperChest", "LeftShoulder", "RightShoulder")]
    assert np.allclose(out[:, torso].sum(axis=1), w[:, torso].sum(axis=1))
    assert np.allclose(out.sum(axis=1), 1.0)
    assert out[3, col("RightUpperArm")] == 0.25 and out[3, col("Spine")] == 0.08


def test_surface_colours_are_linear_and_bounded():
    spec = shapes.lumbo()
    points = np.array([[0.0, -0.3, 0.3], [0.0, 0.0, 0.67], [0.0, 0.35, 0.45]])
    normals = shapes.sdf_normal(spec, points)
    attrs = shapes.surface(spec, points, normals, 1)
    assert attrs["color"].shape == (3, 3)
    assert (attrs["color"] >= 0).all() and (attrs["color"] <= 1).all()
    assert np.allclose(attrs["detail"].sum(axis=1), 1.0, atol=1e-6)


def test_inward_normals_are_counted_where_the_surface_uses_them():
    from local_assets_engine.tools.creature_build import inward_normal_share
    normal = np.zeros((64, 64, 3))
    normal[..., 2] = 1.0
    normal[:32, :, 2] = 0.1  # the top half of the map (V above 0.5) faces inward
    uv = np.array([[[0.1, 0.1], [0.9, 0.1], [0.5, 0.4]], [[0.1, 0.6], [0.9, 0.6], [0.5, 0.9]]])
    assert inward_normal_share(normal, uv, np.array([1.0, 0.0])) == 0.0
    assert inward_normal_share(normal, uv, np.array([0.0, 1.0])) == 1.0
    assert abs(inward_normal_share(normal, uv, np.array([3.0, 1.0])) - 0.25) < 0.01


@pytest.mark.parametrize("width, height", [(1.9, 1.74), (0.9, 0.8), (9.5, 2.6), (0.6, 1.5)])
def test_lineup_camera_keeps_one_piece_or_the_whole_row_in_frame(width, height):
    from local_assets_engine.tools.creature_build import lineup_view
    middle, distance = lineup_view(width, height, 0.2, 3.0)
    near = distance - 0.2  # the closest surface
    assert middle == height / 2
    assert near * 18 / 50 >= width / 2 and near * 18 / 50 / 3 >= height / 2


# ---------------------------------------------------------------- maps drawn per texel

def _plane(size=64, side=0.1):
    """Two triangles, ``side`` metres wide, that fill the map: U along +X, V along +Z, facing -Y."""
    uv = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], dtype=float)
    p = np.stack([uv[..., 0] * side, np.zeros((2, 3)), uv[..., 1] * side], axis=-1)
    same = lambda v: np.tile(np.array(v, dtype=float), (2, 3, 1))
    return texels(uv, {"p": p, "n": same([0, -1, 0]), "t": same([1, 0, 0]), "b": same([0, 0, 1])}, size)


def test_texels_cover_the_map_and_know_their_place():
    tx = _plane()
    assert len(tx.p) == 64 * 64
    top_left = np.flatnonzero((tx.at == 0).all(axis=1))[0]
    assert np.allclose(tx.p[top_left], [0.05 / 64, 0, 0.1 - 0.05 / 64])
    assert np.allclose(tx.metres, 0.1 / 64)


def test_a_slope_turns_the_normal_away_from_the_rise():
    tx = _plane()
    n = np.tile([0.0, -1.0, 0.0], (len(tx.p), 1))
    along_u = tangent_normal(tx, n, tx.p[:, 0] * 0.5)
    along_v = tangent_normal(tx, n, tx.p[:, 2] * 0.5)
    assert np.allclose(along_u, np.array([-0.5, 0, 1]) / np.sqrt(1.25), atol=1e-6)
    assert np.allclose(along_v, np.array([0, -0.5, 1]) / np.sqrt(1.25), atol=1e-6)


def test_the_sparse_grid_matches_the_field_next_to_the_surface():
    spec = shapes.glimmer()
    field, origin, h = sparse_grid(spec, 0.006)
    rng = np.random.default_rng(0)
    at = np.stack([rng.integers(0, n, 6000) for n in field.shape], axis=1)
    true = spec.sdf(origin + at * h)
    assert ((true > 0) == (field[tuple(at.T)] > 0)).all()
    near = np.abs(true) < 0.01
    assert near.sum() > 50 and np.abs(true - field[tuple(at.T)])[near].max() < 1e-5


def test_only_the_dungarees_take_the_player_colour():
    spec = shapes.player()
    seeds = np.array([
        [0.10, -0.12, 0.70], [0.0, -0.14, 1.20], [0.085, -0.11, 1.34], [0.0, 0.14, 1.15],                     # thigh, bib, strap, back panel
        [0.11, -0.03, 1.60], [0.0, 0.14, 1.60], [0.0, -0.13, 1.47], [0.13, -0.1, 1.25], [0.6, 0.0, 1.45], [0.1, -0.15, 0.06]])  # temple, hair, chin, shirt, arm, boot
    p, n = on_surface(spec, seeds, 0.05)
    outfit = shapes.surface(spec, p, n, 1)["outfit"]
    assert (outfit[:4] > 0.95).all()
    assert (outfit[4:] < 0.05).all()


def test_the_players_right_hand_leaves_room_for_a_handle():
    # maxmax holds tools along Y at x = -0.77, z = 1.40.
    spec = shapes.player()
    glove = [prim for prim in spec.prims if prim.bone == "RightHand"]
    angle = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = np.stack([-0.77 + 0.030 * np.cos(angle), np.zeros(12), 1.40 + 0.030 * np.sin(angle)], axis=1)
    fingers = np.min([prim.sdf(np.array([[-0.829, 0.0105, 1.41], [-0.80, 0.0105, 1.372]])) for prim in glove], axis=0)
    palm = np.min([prim.sdf(ring) for prim in glove], axis=0)
    assert (fingers < 0).all()       # closed below the handle
    assert palm[3] < 0               # the palm lies on it
    end = np.min([prim.sdf(np.array([[-0.77, 0.075, 1.40], [-0.77, -0.062, 1.40], [-0.77, -0.085, 1.40]])) for prim in glove], axis=0)
    assert (end > 0.015).all()       # and it comes out on both sides


def test_softer_shoulders_move_weight_only_between_arm_and_chest():
    names = list(shapes.PLAYER_BONES)
    p = np.array([[0.10, 0, 1.44], [0.17, 0, 1.44], [0.30, 0, 1.44], [-0.10, 0, 1.44]])
    w = np.zeros((4, len(names)))
    w[:3, names.index("LeftUpperArm")] = 1.0
    w[3, names.index("RightUpperArm")] = 1.0
    out = shapes.soften_shoulders(w, p)
    arm = out[:, names.index("LeftUpperArm")]
    assert arm[0] == 0 and 0.2 < arm[1] < 0.8 and arm[2] == 1
    assert out[3, names.index("Chest")] == 1
    assert np.allclose(out.sum(axis=1), 1)


def test_every_map_of_a_painted_piece_stays_in_range():
    spec = shapes.peeper()
    tx = _plane(48, 0.12)
    p, n = on_surface(spec, tx.p + [-0.06, -0.16, 0.17], 0.1)
    tx.p, tx.n = p, n
    tx.t = np.cross([0.0, 0.0, 1.0], n)
    tx.t /= np.linalg.norm(tx.t, axis=1, keepdims=True)
    tx.b = np.cross(n, tx.t)
    maps = paint_maps(spec, tx, 7, np.zeros(len(p), dtype=bool), np.ones(len(p)))
    assert set(maps) == {"color", "gloss", "metal", "normal", "outfit", "ao"}
    for data in maps.values():
        assert data.shape[:2] == (48, 48) and np.isfinite(data).all() and data.min() >= 0 and data.max() <= 1
    assert maps["color"].std() > 0.02            # feathers, not flat paint
    assert (maps["normal"][..., 2] > 0.5).mean() > 0.98


def test_two_surfaces_of_one_island_get_their_own_charts():
    # A strip that folds back over itself, the way a projection lays an arm over the chest behind it.
    grid = lambda x0, x1: np.array([[[x0, 0.1], [x1, 0.1], [x1, 0.4]], [[x0, 0.1], [x1, 0.4], [x0, 0.4]]])
    uv = np.concatenate([grid(0.1, 0.3), grid(0.3, 0.5), grid(0.5, 0.2), grid(0.7, 0.9)])
    vertices = np.array([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2], [4, 6, 7], [4, 7, 5], [8, 9, 10], [8, 10, 11]])
    assert shared_texels(uv, 256) > 0
    chart, twice = split_overlaps(uv, vertices, 256)
    assert twice > 0
    assert chart[0] == chart[1] and chart[6] == chart[7]
    apart = uv + np.stack([chart * 2.0, np.zeros(8)], axis=1)[:, None]
    for k in np.unique(chart):
        assert shared_texels(apart[chart == k] - [k * 2.0, 0], 256) == 0
    assert chart.max() <= 3


def test_drawn_eyes_curve_the_way_the_expression_says():
    build = pytest.importorskip("local_assets_engine.tools.creature_build")
    middle = lambda name, side=1.0: build.eye_line(name, side)[5]
    ends = lambda name, side=1.0: build.eye_line(name, side)[[0, -1]]
    assert middle("shut")[1] < ends("shut")[:, 1].min()        # hangs like a closed lid
    assert middle("happy")[1] > ends("happy")[:, 1].max()      # arches
    # Hurt eyes point at the nose: the creature's left eye (+X) has its tip on the -X side, the right eye mirrored.
    assert middle("hurt", 1.0)[0] < ends("hurt", 1.0)[:, 0].min()
    assert middle("hurt", -1.0)[0] > ends("hurt", -1.0)[:, 0].max()


def test_outfit_ships_grey_once_with_a_mask_and_halved_tints(tmp_path):
    from PIL import Image
    build = pytest.importorskip("local_assets_engine.tools.creature_build")
    size, grey = 8, 0xC8 / 255
    mask = np.zeros((size, size, 1))
    mask[:, :4] = 1
    maps = {"color": np.full((size, size, 3), grey), "outfit": mask, "ao": np.ones((size, size, 1)), "normal": np.full((size, size, 3), 0.5),
            "metal": np.zeros((size, size, 1)), "gloss": np.full((size, size, 1), 0.2)}
    files = build.write_maps(maps, tmp_path, "player", shapes.PLAYER_OUTFITS)
    assert sorted(k for k in files if k.startswith("tint_")) == [f"tint_{k}" for k in "abcd"]
    base = np.asarray(Image.open(tmp_path / files["basecolor"]), dtype=float) / 255
    assert base.shape[2] == 4 and (base[:, :4, 3] == 1).all() and (base[:, 4:, 3] == 0).all()
    for key, hexcode in shapes.PLAYER_OUTFITS.items():
        tint = np.asarray(Image.open(tmp_path / files[f"tint_{key}"]), dtype=float)[0, 0] / 255
        # What URP Lit does: colour x lerp(1, 2 x detail, mask).
        shown = shapes.srgb_to_linear(base[0, 0, :3]) * 2 * shapes.srgb_to_linear(tint)
        assert np.allclose(shown, shapes.hex_color(hexcode), atol=0.012), key


def test_tinted_cloth_ends_sharply_and_keeps_its_own_shading():
    spec = shapes.player()
    x, z = np.meshgrid(np.linspace(-0.12, 0.12, 60), np.linspace(0.7, 1.3, 90))
    p = np.stack([x.ravel(), np.full(x.size, -0.14), z.ravel()], axis=1)
    part = shapes.surface(spec, p, np.tile([0.0, -1.0, 0.0], (len(p), 1)), 3)
    cloth = part["outfit"] > 0
    assert set(np.unique(part["outfit"])) == {0.0, 1.0}
    grey = part["color"][cloth]
    assert np.allclose(grey, grey[:, :1]) and grey.std() > 0 and np.median(grey) == pytest.approx(shapes.hex_color("#c8c8c8")[0], rel=0.08)
