import hashlib

import numpy as np
import pytest
from PIL import Image

from local_assets_engine.jobs import JobStore
from local_assets_engine.presets import PresetError, load_presets
from local_assets_engine.recipes.game_asset import GAME_ASSET, prepare
from local_assets_engine.runner import Runner
from local_assets_engine.tools import colour_match
from local_assets_engine.tools.flatten import flatten


def master_job(tmp_path, *, variant="master"):
    """A finished job whose mesh is a textured sphere of about 20,000 triangles."""
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from trimesh.visual.texture import TextureVisuals

    store = JobStore(tmp_path / "jobs")
    job = store.create("image-to-3d", {"subject": "striped ball"}, "fixture")
    root = store.job_dir(job["id"]) / "mesh"
    root.mkdir()
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=0.5)
    sphere.apply_translation([0, 0, 0.5])
    direction = sphere.vertices - [0, 0, 0.5]
    uv = np.stack((0.5 + np.arctan2(direction[:, 1], direction[:, 0]) / (2 * np.pi),
                   0.5 + np.arcsin(np.clip(direction[:, 2] / 0.5, -1, 1)) / np.pi), axis=1)
    stripes = np.zeros((256, 256, 3), dtype=np.uint8)
    stripes[(np.arange(256) // 32) % 2 == 0] = (200, 40, 30)
    stripes[(np.arange(256) // 32) % 2 == 1] = (30, 60, 200)
    material = PBRMaterial(baseColorTexture=Image.fromarray(stripes), metallicFactor=0.0, roughnessFactor=0.6)
    sphere.visual = TextureVisuals(uv=uv, material=material)
    sphere.export(root / "asset.glb")
    asset = {"id": "a01", "kind": "mesh", "role": "final", "file": "mesh/asset.glb", "review": "approved",
             "meta": {"variant": variant, "sizeMeters": 1.0}}
    store.update(job["id"], lambda value: value.update(state="done", assets=[asset]))
    return store, job["id"], {"source": {"jobId": job["id"], "assetId": "a01"}}


def test_prepare_applies_defaults_and_refuses_what_it_cannot_bake(tmp_path):
    store, job_id, request = master_job(tmp_path)
    presets = load_presets()
    params, title = prepare(request, presets, store)
    defaults = presets["mesh"]["gameAsset"]
    assert params["targetFaces"] == defaults["targetFaces"] and params["textureSize"] == defaults["textureSize"]
    assert params["name"] == defaults["name"] and params["ao"] is True and "striped ball" in title
    assert params["sizeMeters"] == 1.0 and params["resize"] is False
    resized, _ = prepare({**request, "sizeMeters": 1.5}, presets, store)
    assert resized["sizeMeters"] == 1.5 and resized["resize"] is True
    for bad in (0, -1, "big", True):
        with pytest.raises(PresetError, match="sizeMeters"):
            prepare({**request, "sizeMeters": bad}, presets, store)
    for bad in ("Chest", "_chest", "chest-01", "a" * 41):
        with pytest.raises(PresetError, match="name"):
            prepare({**request, "name": bad}, presets, store)
    with pytest.raises(PresetError, match="source"):
        prepare({}, presets, store)
    store.update(job_id, lambda j: j["assets"][0]["meta"].update(variant="game-asset"))
    with pytest.raises(PresetError, match="품질본"):
        prepare(request, presets, store)
    store.update(job_id, lambda j: j.update(state="failed"))
    with pytest.raises(PresetError, match="완료된"):
        prepare(request, presets, store)


def test_bakes_a_measured_game_mesh_with_maps_and_keeps_the_master(tmp_path):
    store, source_id, request = master_job(tmp_path)
    source = store.job_dir(source_id)
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}
    runner = Runner(store, recipes={GAME_ASSET.id: GAME_ASSET})
    job = runner.run_job(runner.create("game-asset", {
        **request, "targetFaces": 500, "textureSize": 512, "name": "striped_ball"})["id"])
    assert job["state"] == "done", job["error"]
    (asset,) = job["assets"]
    meta = asset["meta"]
    assert asset["review"] == "pending" and meta["variant"] == "game-asset"
    stats = meta["stats"]
    assert stats["sourceTriangles"] == 20480 and stats["triangles"] <= 520
    assert stats["surfaceError"]["maxRelative"] < 0.05
    assert stats["bake"]["metallicConstant"] is True
    error = stats["surfaceError"]
    assert error["lostFraction"] == 0 and error["unfiltered"]["maxMeters"] >= error["maxMeters"] * 0.5
    assert stats["bake"]["missFraction"] < 0.01 and stats["bake"]["exportCheck"]["problems"] == []
    # Nothing on a ball is hidden, so its normals are left as baked.
    assert stats["bake"]["softenedNormalFraction"] < 0.01
    for key in ("reviewFile", "distanceFile", "compareFile"):
        assert store.resolve_file(job["id"], meta[key]).stat().st_size > 0, key
    root = store.job_dir(job["id"]) / "game"
    for name in ("SM_striped_ball.glb", "SM_striped_ball.fbx", "T_striped_ball_basecolor.png",
                 "T_striped_ball_normal.png", "T_striped_ball_roughness.png", "T_striped_ball_occlusion.png",
                 "T_striped_ball_metallicsmoothness.png", "compare.png", "inspection/game-contact.png"):
        assert (root / name).stat().st_size > 0, name
    assert not (root / "T_striped_ball_metallic.png").exists()
    assert not (root / "low.glb").exists()
    # The stripes were carried over from the master texture, not a flat fill.
    with Image.open(root / "T_striped_ball_basecolor.png") as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    covered = pixels[pixels.sum(axis=2) > 30]
    assert covered[:, 0].max() > 150 and covered[:, 2].max() > 150
    # Outside the islands every texel carries its nearest island's color, so mip levels stay clean.
    assert len(covered) == pixels.shape[0] * pixels.shape[1]
    assert abs(stats["bottomOffsetMeters"]) < 0.001
    with Image.open(root / "T_striped_ball_occlusion.png") as image:
        occlusion = np.asarray(image.convert("L"), dtype=np.int16)
    with Image.open(root / "T_striped_ball_metallicsmoothness.png") as image:
        packed = np.asarray(image.convert("RGBA"), dtype=np.int16)
    assert occlusion.min() > 100
    # R metallic, G occlusion (URP's Occlusion Map slot), A smoothness 1 - 0.6, also outside the islands.
    assert packed[..., 0].max() == 0 and np.abs(packed[..., 1] - occlusion).max() <= 1
    assert np.abs(packed[..., 3] - 102).max() <= 3
    with Image.open(root / "T_striped_ball_normal.png") as image:
        normal = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    # Tangent-space normals of a smooth surface point mostly straight out (blue).
    assert np.median(normal[..., 2]) > 0.8
    for stage in job["stages"]:
        if stage["state"] == "done" and stage["name"].startswith("game-"):
            assert stage["seconds"] > 0 and stage["peakMemoryBytes"] > 0
    assert before == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}


def test_a_game_size_scales_the_same_bake_without_a_new_master(tmp_path):
    store, _source_id, request = master_job(tmp_path)
    runner = Runner(store, recipes={GAME_ASSET.id: GAME_ASSET})
    job = runner.run_job(runner.create("game-asset", {
        **request, "targetFaces": 300, "textureSize": 512, "name": "big_ball", "sizeMeters": 1.5, "lods": 3,
        "flatten": True})["id"])
    assert job["state"] == "done", job["error"]
    meta = job["assets"][0]["meta"]
    bake = meta["stats"]["bake"]
    assert meta["sizeMeters"] == 1.5
    # The ball's longest side goes from 1.0 to 1.5 m, its bottom stays on the ground, and the
    # rays still land on the scaled master.
    assert max(bake["exportCheck"]["glb"]["dimensionsMeters"]) == pytest.approx(1.5, abs=0.02)
    assert bake["exportCheck"]["problems"] == [] and bake["missFraction"] < 0.01
    assert abs(meta["stats"]["bottomOffsetMeters"]) < 0.001
    # A ball has no boards to iron.
    assert meta["stats"]["flatten"]["movedMaxMeters"] == 0
    # The FBX holds three levels that read the same maps, each with about 40% of the one before; the GLB only the first.
    faces = [level["triangles"] for level in bake["lods"]]
    assert faces[0] == meta["stats"]["triangles"] == bake["exportCheck"]["glb"]["triangles"]
    assert sum(faces) == bake["exportCheck"]["fbx"]["triangles"]
    assert faces[1] == pytest.approx(faces[0] * 0.4, abs=4) and faces[2] == pytest.approx(faces[0] * 0.16, abs=4)
    # Welded along the UV seams: a closed ball stays closed.
    assert [level["openEdgeMeters"] for level in bake["lods"]] == [0, 0, 0]
    assert 0 < bake["lods"][1]["p95Meters"] < bake["lods"][2]["p95Meters"] < 0.3


def ball_picture(gains, size=400):
    """The striped ball seen from the side, every stripe's light multiplied by its own gain, on a clear ground."""
    y, x = np.mgrid[size - 1:-1:-1, 0:size] / (size - 1) * 2 - 1
    inside = x ** 2 + y ** 2 < 0.96
    stripe = (((0.5 - np.arcsin(np.clip(y / 0.98, -1, 1)) / np.pi) * 256).astype(int) // 32) % 2
    colours = np.array([(200, 40, 30), (30, 60, 200)]) / 255
    light = colour_match.linear(colours) * np.array(gains)[:, None]
    picture = np.zeros((size, size, 4))
    picture[inside, :3] = colour_match.encoded(light)[stripe[inside]]
    picture[inside, 3] = 1
    return Image.fromarray((picture * 255).round().astype(np.uint8))


def test_each_material_gets_its_own_colour_correction():
    # Red is guessed too dark, blue is right: only red may change.
    table, report = colour_match.match(ball_picture((1, 1)), ball_picture((1.6, 1)))
    assert report["before"]["lightness"] < -2 and abs(report["after"]["lightness"]) < 0.6
    red, blue = colour_match.corrected(np.array([[200, 40, 30], [30, 60, 200]]) / 255, table)
    assert colour_match.linear(red)[0] / colour_match.linear(np.array(200 / 255)) == pytest.approx(1.6, abs=0.12)
    assert np.abs(blue - np.array([30, 60, 200]) / 255).max() < 0.02
    same, _ = colour_match.match(ball_picture((1, 1)), ball_picture((1, 1)))
    assert np.abs(same - 1).max() < 0.02


def test_a_part_does_not_learn_the_colour_it_is_laid_over():
    # The model never lies exactly over the picture: most of the teal part falls on wood there.
    wood, teal = (colour_match.linear(np.array(c) / 255) for c in ((150, 90, 60), (60, 140, 120)))
    mine = np.concatenate([np.tile(wood, (4000, 1)), np.tile(teal, (1500, 1))])
    wanted = np.concatenate([np.tile(wood * 1.6, (5100, 1)), np.tile(teal * 1.3, (400, 1))])
    wanted = wanted * np.random.default_rng(1).lognormal(0, 0.2, (len(wanted), 1))
    table = colour_match.colour_table(mine, wanted)
    board, part = (colour_match.linear(colour_match.corrected(colour_match.encoded(c), table)) / c for c in (wood, teal))
    assert board == pytest.approx(1.5, abs=0.15)
    assert part == pytest.approx(1.3, abs=0.15) and np.ptp(part) < 0.1


def test_match_input_corrects_the_baked_map_or_says_why_not(tmp_path):
    store, source_id, request = master_job(tmp_path)
    assert prepare(request, load_presets(), store)[0]["matchInput"] is False
    with pytest.raises(PresetError, match="matchInput"):
        prepare({**request, "matchInput": True}, load_presets(), store)
    picture = store.job_dir(source_id) / "mesh" / "input.png"
    # Blender reads the fixture with its stripes across Y, so from +X they run from left to right.
    ball_picture((1.6, 1)).rotate(90).save(picture)
    # The generator knew its camera.
    store.update(source_id, lambda j: j["assets"][0]["meta"].update(upright={"matrix": [[0, -1, 0], [1, 0, 0], [0, 0, 1]]}))
    params, _ = prepare(request, load_presets(), store)
    assert params["matchInput"] and params["inputView"] == (90.0, 0.0)
    runner = Runner(store, recipes={GAME_ASSET.id: GAME_ASSET})
    run = lambda name: runner.run_job(runner.create("game-asset", {
        **request, "targetFaces": 300, "textureSize": 512, "ao": False, "matchInput": True, "name": name})["id"])
    job = run("matched")
    assert job["state"] == "done", job["error"]
    colour = job["assets"][0]["meta"]["stats"]["colour"]
    assert colour["applied"] and abs(colour["after"]["lightness"]) < 1 < -colour["before"]["lightness"]
    with Image.open(store.job_dir(job["id"]) / "game" / "T_matched_basecolor.png") as image:
        pixels = np.asarray(image.convert("RGB"), dtype=float)
    red = np.median(pixels[pixels[..., 0] > pixels[..., 2]], axis=0)
    assert red[0] > 235
    # A picture of something else is not used.
    Image.fromarray(np.pad(np.full((40, 300, 4), 255, dtype=np.uint8), ((180, 180), (50, 50), (0, 0)))).save(picture)
    job = run("unmatched")
    assert job["state"] == "done", job["error"]
    assert job["assets"][0]["meta"]["stats"]["colour"]["applied"] is False
    assert "mesh.game_colour_unmatched" in [f["code"] for f in job["findings"]]


def test_outer_hull_is_closed_consistently_wound_and_fills_a_ground_opening():
    from local_assets_engine.tools.game_bake import occupancy, outer_surface

    # An open-bottomed box: four walls and a lid, nothing underneath, hollow inside.
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (1, 5, 7, 3)]  # no z=0 face
    triangles = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    for ground, solid in ((0.0, True), (None, False)):
        field, origin = occupancy(corners, triangles, 1 / 32, ground)
        vertices, faces = outer_surface(field, origin, 1 / 32)
        edges = np.concatenate([faces[:, [i, (i + 1) % 3]] for i in range(3)])
        directed = {tuple(edge) for edge in edges}
        # Every edge is shared by exactly two faces that walk it in opposite directions.
        assert len(directed) == len(edges) and all((b, a) in directed for a, b in directed)
        a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
        assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() > 0
        # Sealed against the ground the hollow box becomes one solid; open, inner walls remain.
        center = tuple(int(v) for v in np.round((np.array([0.5, 0.5, 0.5]) - origin) / (1 / 32)))
        assert bool(field[center] > 0.5) is solid
        # Sealed, the bottom stays on the ground plane, not one eroded voxel above it.
        assert ground is None or abs(vertices[:, 2].min()) < 1e-3 / 32


def test_upright_stands_a_lying_tool_on_its_handle_with_the_head_on_top():
    from local_assets_engine.tools.game_bake import upright_matrix

    rng = np.random.default_rng(0)
    # A handle 0.5 m long and a 0.15 m wide head at one end, lying at 45° in the x-z plane, 2 cm thick.
    handle = np.c_[rng.uniform(0, 0.5, 4000), rng.uniform(-0.01, 0.01, 4000), rng.uniform(-0.015, 0.015, 4000)]
    head = np.c_[rng.uniform(0.42, 0.5, 3000), rng.uniform(-0.01, 0.01, 3000), rng.uniform(-0.12, 0.03, 3000)]
    tool = np.r_[handle, head]
    turn = np.array([[np.cos(np.pi / 4), 0, -np.sin(np.pi / 4)], [0, 1, 0], [np.sin(np.pi / 4), 0, np.cos(np.pi / 4)]])
    lying = tool @ turn.T + [0.3, -0.2, 0.1]
    rotation, offset = upright_matrix(lying)
    standing = lying @ rotation.T + offset
    size = np.ptp(standing, axis=0)
    assert size[2] == pytest.approx(0.5, abs=0.02) and size[1] < 0.03
    assert standing[:, 2].min() == pytest.approx(0.0, abs=1e-9)
    assert abs(standing[:, 0].min() + standing[:, 0].max()) < 1e-9
    assert np.allclose(rotation @ rotation.T, np.eye(3)) and np.linalg.det(rotation) == pytest.approx(1.0)
    # The head (the wide end) is on top.
    top = standing[standing[:, 2] > 0.4]
    bottom = standing[standing[:, 2] < 0.1]
    assert np.ptp(top[:, 0]) > 2 * np.ptp(bottom[:, 0])


def test_fill_outside_copies_the_nearest_valid_texel_to_the_edge():
    from local_assets_engine.tools.game_bake import fill_outside, nearest_valid

    valid = np.zeros((8, 8), dtype=bool)
    valid[1:3, 1:3] = valid[5:7, 5:7] = True
    pixels = np.zeros((8, 8, 4), dtype=np.float32)
    pixels[1:3, 1:3] = (1, 0, 0, 1)
    pixels[5:7, 5:7] = (0, 0, 1, 1)
    islands = pixels[valid].copy()
    fill_outside(pixels, nearest_valid(valid))
    assert (pixels[valid] == islands).all()
    assert (pixels[0, 0] == (1, 0, 0, 1)).all() and (pixels[7, 7] == (0, 0, 1, 1)).all()
    assert (pixels[..., :3].sum(axis=2) > 0).all()
    assert nearest_valid(np.ones((4, 4), dtype=bool)) is None and nearest_valid(np.zeros((4, 4), dtype=bool)) is None


def test_soften_hidden_normals_flattens_occluded_tilts_and_keeps_exposed_ones():
    from local_assets_engine.tools.game_bake import NORMAL_Z_FLOOR, soften_hidden_normals

    def encode(*vectors):
        n = np.array(vectors, dtype=np.float32)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return np.concatenate(((n + 1) / 2, np.ones((len(n), 1), dtype=np.float32)), axis=1)[None]

    # A face inside a filled gap (tilted down, AO 0.05); the same tilt on an exposed latch side; an
    # exposed normal pointing into the surface; an exposed 63° tilt; a flat texel.
    normal = encode((0, -0.9, 0.2), (0, -0.9, 0.2), (0.8, 0, -0.3), (0, 0.89, 0.45), (0, 0, 1))
    occlusion = np.array([[0.05, 0.9, 0.9, 0.9, 0.9]], dtype=np.float32)
    before = normal.copy()
    share = soften_hidden_normals(normal, occlusion)
    n = normal[0, :, :3] * 2 - 1
    assert n[0, 2] > 0.99
    assert abs(n[1, 2] - NORMAL_Z_FLOOR) < 1e-5 and n[1, 1] < -0.9
    assert abs(n[2, 2] - NORMAL_Z_FLOOR) < 1e-5 and n[2, 0] > 0.9
    assert (normal[0, 3:] == before[0, 3:]).all()
    assert share == 3 / 5


def test_hull_keeps_large_flat_triangles_and_thin_fins():
    import trimesh

    from local_assets_engine.tools.game_bake import occupancy, outer_surface

    # A closed cube of only twelve triangles must still be sampled densely at the default resolution.
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    triangles = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    field, origin = occupancy(corners, triangles, 1 / 192, 0.0)
    vertices, faces = outer_surface(field, origin, 1 / 192)
    assert len(faces) and np.ptp(vertices, axis=0).min() > 0.95
    # A 0.5 mm fin on top of a ball is thinner than the erosion; it must survive at hull thickness.
    ball = trimesh.creation.icosphere(subdivisions=3, radius=0.4)
    ball.apply_translation((0, 0, 0.4))
    fin = trimesh.creation.box(extents=(0.3, 0.0005, 0.35))
    fin.apply_translation((0, 0, 0.925))
    master = trimesh.util.concatenate((ball, fin.subdivide().subdivide()))
    field, origin = occupancy(np.asarray(master.vertices), np.asarray(master.faces), 1.1 / 192, 0.0)
    vertices, _ = outer_surface(field, origin, 1.1 / 192)
    assert vertices[:, 2].max() > 1.08


def test_a_groove_the_hull_filled_counts_as_lost_shape_not_hidden(tmp_path):
    import json
    import subprocess
    import sys

    import trimesh

    # A closed block with a slot 1 cm wide, 20 cm long and 30 cm deep cut into its top.
    outer = [(0, 0), (1, 0), (1, 1), (0, 1)]
    inner = [(.495, .4), (.505, .4), (.505, .6), (.495, .6)]
    vertices = np.array([(x, y, 0) for x, y in outer] + [(x, y, 1) for x, y in outer]
                        + [(x, y, 1) for x, y in inner] + [(x, y, .7) for x, y in inner], float)
    quads = [(3, 2, 1, 0), (12, 13, 14, 15)]
    for i in range(4):
        j = (i + 1) % 4
        quads += [(i, j, 4 + j, 4 + i), (4 + i, 4 + j, 8 + j, 8 + i), (8 + i, 8 + j, 12 + j, 12 + i)]
    triangles = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    master = trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)
    for _ in range(4):
        master = master.subdivide()
    # glTF is Y-up; the block's Z-up height becomes Y. The change of axes is a rotation, so the winding stays.
    master.vertices = master.vertices[:, [0, 2, 1]] * [1, 1, -1]
    master.export(tmp_path / "master.glb")
    subprocess.run([sys.executable, "-m", "local_assets_engine.tools.game_bake", "reduce",
                    "--master", str(tmp_path / "master.glb"), "--output", str(tmp_path / "low.glb"),
                    "--stats", str(tmp_path / "reduce.json"), "--target-faces", "500"], check=True)
    error = json.loads((tmp_path / "reduce.json").read_text())["surfaceError"]
    # The slot's walls near its mouth saw outside; they are lost shape, not hidden walls, and raise the warning.
    assert error["lostFraction"] >= 0.001 and error["lostMaxMeters"] > 0.02, error
    # Deeper down they see nothing, but the unfiltered distance still shows the whole 30 cm the hull filled.
    assert error["unfiltered"]["maxMeters"] > 0.25, error


def dented_board(steps=300):
    """A 1 m plate whose upper half is a second plank 12 mm further out; facets up to 9 mm lean in and out of both."""
    x, z = np.meshgrid(np.linspace(0, 1, steps), np.linspace(0, 1, steps))
    plank = np.where(z > 0.5, 0.012, 0.0)
    dent = 0.009 * np.maximum(0, 1 - np.abs(x - 0.4) / 0.2 - np.abs(z - 0.25) / 0.2) - 0.007 * np.maximum(0, 1 - np.abs(x - 0.6) / 0.25 - np.abs(z - 0.8) / 0.15)
    grain = 0.0006 * np.sin(z * 400)
    k = np.arange(steps * steps).reshape(steps, steps)
    a, b, c, d = (q.ravel() for q in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]))
    faces = np.concatenate([np.stack([a, c, b], axis=1), np.stack([a, d, c], axis=1)])
    return np.stack([x, plank + dent + grain, z], axis=-1).reshape(-1, 3), faces, (plank + grain).ravel()


def test_flatten_irons_boards_but_keeps_their_step_and_grain():
    verts, faces, wanted = dented_board()
    out, report = flatten(verts, faces)
    assert report["boards"] in (2, 3)   # the ledge between them may count
    inside = (np.abs(verts[:, 2] - 0.5) > 0.03) & (np.abs(verts[:, 0] - 0.5) < 0.47) & (np.abs(verts[:, 2] - 0.5) < 0.47)
    before, after = np.abs(verts[:, 1] - wanted)[inside], np.abs(out[:, 1] - wanted)[inside]
    assert before.max() > 0.008 and after.max() < 0.004 and np.percentile(after, 95) < 0.0005
    low, high = out[inside & (verts[:, 2] < 0.5), 1], out[inside & (verts[:, 2] > 0.5), 1]
    assert high.mean() - low.mean() == pytest.approx(0.012, abs=0.001)
    assert np.std(low) > 0.0003   # the grain is still there


def test_flatten_leaves_curved_surfaces_alone():
    a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 160), np.linspace(0, 1, 80))
    verts = np.stack([0.35 * np.cos(a), 0.35 * np.sin(a), z], axis=-1).reshape(-1, 3)
    k = np.arange(verts.shape[0]).reshape(80, 160)
    p, q, r, t = (x.ravel() for x in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]))
    faces = np.concatenate([np.stack([p, q, r], axis=1), np.stack([p, r, t], axis=1)])
    out, report = flatten(verts, faces)
    assert report["boards"] == 0 and np.abs(out - verts).max() == 0
