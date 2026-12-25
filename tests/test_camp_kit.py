import json
import subprocess
import sys

import numpy as np
import pytest

from local_assets_engine.presets import PresetError
from local_assets_engine.recipes import camp_kit
from local_assets_engine.tools import camp_craft, camp_leaf, camp_maps, camp_stone

# Unity size (width, height, depth) of the primitives each model stands in for, from maxmax's IslandSceneBuilder.
STANDS_IN_FOR = {"big_chest": (1.78, 1.06, 1.02), "workbench": (1.7, 0.92, 0.9), "wood_table": (1.5, 0.8, 0.95), "wood_chair": (0.55, 1.1, 0.55),
                 "fiber_rug": (1.8, 0.03, 1.2), "thorn_fence": (4.25, 1.1, 0.5), "straw_nest": (1.5, 0.27, 1.5)}


@pytest.fixture(scope="module")
def pieces():
    return {name: camp_craft.build(name) for name in camp_craft.PIECES}


def test_params_reject_unknown_or_empty_pieces(monkeypatch):
    from local_assets_engine.presets import load_presets
    monkeypatch.setattr(camp_kit, "missing", lambda _presets: [])
    monkeypatch.setattr(camp_kit, "missing_files", lambda _source: [])
    presets = load_presets()
    for pieces in ([], ["../outside"], "lantern"):
        with pytest.raises(PresetError):
            camp_kit.prepare({"pieces": pieces}, presets, None)
    params, _ = camp_kit.prepare({"pieces": ["stone_wall", "lantern", "lantern"]}, presets, None)
    assert params["pieces"] == ["lantern", "stone_wall"] and params["atlasSize"] == 4096
    monkeypatch.setattr(camp_kit, "missing_files", lambda _source: ["rock_face_03/diff"])
    with pytest.raises(PresetError, match="rock_face_03"):
        camp_kit.prepare({}, presets, None)


def test_every_piece_has_a_shape():
    assert set(camp_craft.PIECES) | {"stone_wall"} == set(camp_kit.PIECES)


@pytest.mark.parametrize("name", camp_craft.PIECES)
def test_parts_wind_the_way_their_normals_point(pieces, name):
    for part in pieces[name]:
        a, b, c = (part.verts[part.faces[:, k]] for k in range(3))
        cross = np.cross(b - a, c - a)
        assert np.isfinite(part.verts).all() and np.isfinite(part.uv).all(), part.name
        assert np.allclose(np.linalg.norm(part.normals, axis=1), 1, atol=1e-6), part.name
        assert part.role in camp_maps.TILE or part.role == "Sprig", part.role
        if part.role != "Sprig":  # cards carry the normals of the whole plant and are drawn from both sides
            agree = np.einsum("ij,ij->i", cross, part.normals[part.faces].mean(axis=1)) > -1e-9
            assert agree.mean() > 0.97, part.name


@pytest.mark.parametrize("name", STANDS_IN_FOR)
def test_models_keep_the_size_the_game_collides_with(pieces, name):
    points = np.concatenate([p.verts for p in pieces[name] if p.role != "Sprig"])
    size = np.ptp(points, axis=0)[[0, 2, 1]]
    assert np.abs(points[:, 2].min()) < 0.03
    assert np.all(np.abs(size - STANDS_IN_FOR[name]) < 0.16), size


def test_what_the_game_switches_off_is_apart(pieces):
    glowing = {name for name, parts in pieces.items() if any(p.role in camp_maps.GLOW for p in parts)}
    assert glowing == {"campfire", "lantern", "clear_lantern", "glow_lantern"}
    assert {p.role for p in pieces["berry_bush"] if p.name == "Berries"} == {"Berry"}
    # ContinentSceneBuilder hangs the plate on the -Z side of the post.
    assert np.mean([p.verts[:, 1].mean() for p in pieces["signpost"] if p.name == "Board"]) == pytest.approx(-0.09, abs=0.01)


def test_worker_tools_stand_on_their_handle_with_the_head_up(pieces):
    for name in ("work_axe", "work_pick", "work_hammer"):
        points = np.concatenate([p.verts for p in pieces[name]])
        head = np.concatenate([p.verts for p in pieces[name] if p.name == "Head"])
        grip = np.concatenate([p.verts for p in pieces[name] if p.name == "Grip"])
        # Nothing under the ground: camp_build drops faces only the ground could see.
        assert abs(points[:, 2].min()) < 0.004 and 0.33 < points[:, 2].max() < 0.42, name
        assert grip[:, 2].mean() == pytest.approx(camp_craft.HOLD, abs=0.005) and head[:, 2].mean() > 0.28, name
    edge = np.concatenate([p.verts for p in pieces["work_axe"] if p.name == "Head"])
    # The edge looks to the front and is thinner than the back of the head.
    front, back = edge[edge[:, 1] > 0.09], edge[edge[:, 1] < -0.02]
    assert np.ptp(front[:, 0]) < 0.45 * np.ptp(back[:, 0])
    log = np.concatenate([p.verts for p in pieces["carry_log"] if p.name == "Log"])
    assert abs(log[:, 2].min()) < 0.01 and np.ptp(log[:, 0]) == pytest.approx(0.56, abs=0.02)


def test_door_leaf_hangs_at_its_hinge_and_fits_the_frame(pieces):
    points = np.concatenate([p.verts for p in pieces["door_leaf"]])
    low, high = points.min(axis=0), points.max(axis=0)
    # maxmax: hinge at x = 0, opening 1.6 x 2.4 m, leaf to Unity +X (-X here).
    assert -1.6 < low[0] < -1.5 and -0.06 < high[0] < 0 and 0 < low[2] < 0.05 and 2.33 < high[2] < 2.4
    assert max(-low[1], high[1]) < 0.06


def test_leaf_atlas_and_cards(pieces):
    leaf = camp_maps.Maps(np.full((64, 64, 3), 0.4), np.full((64, 64, 3), (0.5, 0.5, 1.0)), np.full((64, 64), 0.6), np.zeros((64, 64)))
    atlas = camp_leaf.atlas(leaf, 3)
    alpha = atlas["basecolor"][..., 3]
    assert 0.15 < (alpha > 0.5).mean() < 0.6
    half = camp_leaf.SIZE // 2
    for k in range(4):  # only a stem may reach the edge of its cell
        cell = alpha[k // 2 * half:(k // 2 + 1) * half, k % 2 * half:(k % 2 + 1) * half]
        assert max(cell[0].max(), cell[:, 0].max(), cell[:, -1].max()) < 0.05
    cards = [p for p in pieces["berry_bush"] if p.role == "Sprig"]
    middle = np.array([0.1, 0.05, 0.3])
    assert all((p.verts.mean(axis=0) - middle) @ p.normals.mean(axis=0) > -0.05 for p in cards)
    far = camp_leaf.thinned(cards)
    assert len(far) == (len(cards) + 1) // 2


@pytest.fixture(scope="module")
def wall():
    rng = np.random.default_rng(5)
    flat = camp_maps.Maps(np.full((128, 128, 3), 0.5), np.full((128, 128, 3), (0.5, 0.5, 1.0)), np.full((128, 128), 0.8), np.zeros((128, 128)))
    return camp_stone.fields(flat, rng.random((128, 128)), 5)


def test_wall_faces_meet_along_their_edges(wall):
    front, back, left, right, top = [(p, camp_stone.smooth_normals(p.reshape(-1, 3), n).reshape(p.shape)) for p, _, n in camp_stone.sheets(wall)]
    ends = {"left": left, "right": right}
    # +X corner of the front and the start of the +X end: the same line, the same normals.
    for (points, normals), column, (other, theirs), row in ((front, 0, left, -1), (back, -1, left, 0), (front, -1, right, 0), (back, 0, right, -1)):
        assert np.allclose(points[column], other[row], atol=1e-6)
        assert np.allclose(normals[column], theirs[row], atol=1e-6)
    assert np.allclose(front[0][::-1, -1, 1:], top[0][:, -1, 1:], atol=1e-6)
    box = np.concatenate([p.reshape(-1, 3) for p, _ in (front, back, top, *ends.values())])
    assert np.all(np.abs(box[:, 0]) <= camp_stone.LENGTH / 2 + 0.03) and np.all(np.abs(box[:, 1]) <= camp_stone.THICK / 2 + 0.03)
    assert box[:, 2].min() == pytest.approx(0) and box[:, 2].max() <= camp_stone.HEIGHT + 0.03


def test_walls_in_a_row_share_their_stones(wall):
    # Neighbours stand 4 m apart and lap over by 0.25 m: there, both have to show the same stone.
    for key in ("front", "top"):
        f = wall[key]
        repeat = camp_stone.REPEAT
        lap = slice(8, f.height.shape[1] - repeat - 8)
        assert lap.stop - lap.start > 90
        near, far = f.height[:, lap], f.height[:, lap.start + repeat:lap.stop + repeat]
        assert np.abs(near - far).mean() < 0.0015
        assert np.abs(f.maps.base[:, lap] - f.maps.base[:, lap.start + repeat:lap.stop + repeat]).mean() < 0.02


def test_moss_on_a_wall_end_stays_in_patches(wall):
    # Green share of any half-metre stretch: moss tufts, never a whole green block.
    for f in wall.values():
        green = f.maps.base[..., 1] - f.maps.base[..., 0] > 0.02
        for part in np.array_split(green, max(1, round(f.size[1] / 0.5)), axis=0):
            assert part.mean() < 0.6


def test_wall_atlas_holds_every_face(wall):
    atlas = camp_stone.atlas(wall)
    for data in atlas.values():
        assert data.shape[:2] == (camp_stone.SIZE, camp_stone.SIZE) and np.isfinite(data).all()
    last = wall["end"]
    assert last.at[0] + last.height.shape[1] <= camp_stone.SIZE  # it lies on its side
    for _, uv, _ in camp_stone.sheets(wall):
        assert uv.min() >= 0 and uv.max() <= 1


def test_small_build_exports_what_it_made(tmp_path):
    """Two pieces at a tiny atlas through Blender: files, LODs, separate glow, matching FBX."""
    from local_assets_engine.materials import MATERIALS_DIR
    folders = {"--planks": "raw_plank_wall", "--timber": "rough_wood", "--rock": camp_kit.ROCK}
    if not all((MATERIALS_DIR / name).is_dir() for name in folders.values()):
        pytest.skip("CC0 scans are not on this machine")
    done = subprocess.run([sys.executable, "-m", "local_assets_engine.tools.camp_build", "--output", tmp_path, "--pieces", "glow_lantern,berry_bush",
                           "--atlas", "256", *(x for key, name in folders.items() for x in (key, MATERIALS_DIR / name))], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads((tmp_path / "camp.json").read_text())
    assert set(report["pieces"]["glow_lantern"]["meshes"]) == {f"SM_glow_lantern_{part}" for part in ("LOD0", "LOD1", "glow")}
    assert {"SM_berry_bush_berries", "SM_berry_bush_leaves", "SM_berry_bush_leaves_LOD1"} <= set(report["pieces"]["berry_bush"]["meshes"])
    for item in report["pieces"].values():
        assert item["exportProblems"] == [] and (tmp_path / item["files"]["fbx"]).is_file()
        assert item["boundsUnity"]["min"][1] == pytest.approx(0, abs=0.06)
