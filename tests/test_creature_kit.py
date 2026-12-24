import numpy as np
import pytest

from local_assets_engine.presets import PresetError
from local_assets_engine.recipes.creature_kit import PIECES, prepare
from local_assets_engine.tools import creature_shapes as shapes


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
