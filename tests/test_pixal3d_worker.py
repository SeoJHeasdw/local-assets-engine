"""Pixal3D's output enters the TRELLIS.2 quality stages in TRELLIS.2's frame and camera."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from local_assets_engine.presets import load_presets
from local_assets_engine.recipes import mesh as mesh_recipe

WORKER = Path(__file__).resolve().parents[1] / "src/local_assets_engine/workers/pixal3d_infer.py"
spec = importlib.util.spec_from_file_location("pixal3d_infer", WORKER)
pixal3d_infer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pixal3d_infer)


def test_frame_rotation_keeps_each_vertex_in_its_own_voxel():
    resolution = 8
    rng = np.random.default_rng(3)
    coords = rng.integers(0, resolution, size=(50, 3)).astype(np.int32)
    inside = rng.uniform(0.1, 0.9, size=(50, 3))
    vertices = (-0.5 + (coords + inside) / resolution).astype(np.float32)
    turned, cells = pixal3d_infer.to_engine_frame(vertices, coords, resolution)
    assert cells.dtype == coords.dtype and cells.min() >= 0 and cells.max() < resolution
    # Every vertex still lies inside the voxel its attributes come from.
    np.testing.assert_array_equal(np.floor((turned + 0.5) * resolution).astype(np.int32), cells)
    # Pixal3D's grid has Y up and the input camera on +Z; TRELLIS.2 has Z up and the front at -Y.
    up, toward_camera = np.array([[0.0, 0.4, 0.0]]), np.array([[0.0, 0.0, 0.4]])
    assert pixal3d_infer.to_engine_frame(up, np.zeros((1, 3), int), resolution)[0][0, 2] == pytest.approx(0.4)
    assert pixal3d_infer.to_engine_frame(toward_camera, np.zeros((1, 3), int), resolution)[0][0, 1] == pytest.approx(-0.4)


def test_rotation_is_proper_so_face_winding_survives():
    triangle = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]])
    turned, _ = pixal3d_infer.to_engine_frame(triangle, np.zeros((3, 3), int), 4)
    before = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    after = np.cross(turned[1] - turned[0], turned[2] - turned[0])
    # The normal turns with the rotation instead of flipping.
    assert np.allclose(after, [before[0], -before[2], before[1]])


def test_camera_matches_pixal3d_inference_formula():
    torch = pytest.importorskip("torch")
    camera = pixal3d_infer.camera_for_fov(20.0)
    angle = math.radians(20.0)
    f_pixels = (16.0 / math.tan(angle / 2)) * 512 / 32.0
    # inference.py distance_from_fov: grid point (-1, 0, 0) at pixel x = 0 of a 512 image.
    assert camera["distance"] == pytest.approx(f_pixels * (-0.5) / (-256.0))
    assert camera["camera_angle_x"] == pytest.approx(angle) and camera["mesh_scale"] == 1.0
    assert torch is not None


def test_pixal3d_command_pins_everything_it_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(mesh_recipe, "PIXAL3D_DIR", tmp_path / "pixal3d")
    monkeypatch.setattr(mesh_recipe, "NAF_DIR", tmp_path / "naf")
    model = next(m for m in load_presets()["meshModels"] if m["id"] == "pixal3d")
    params = {"meshSeed": 42, "pipelineType": "1536_cascade", "fovDegrees": 20.0}
    with pytest.raises(RuntimeError, match="setup_pixal3d"):
        mesh_recipe.pixal3d_command(Path("python"), model, Path("in.png"), tmp_path, params)
    (tmp_path / "pixal3d").mkdir()
    (tmp_path / "pixal3d/inference.py").write_text("")
    (tmp_path / "naf/weights").mkdir(parents=True)
    (tmp_path / "naf/weights/naf_release.pth").write_bytes(b"")
    command = [str(part) for part in mesh_recipe.pixal3d_command(Path("python"), model, Path("in.png"), tmp_path, params)]
    flag = lambda name: command[command.index(name) + 1]  # noqa: E731
    assert flag("--model-revision") == model["revision"]
    assert flag("--naf-sha256") == model["naf"]["weightsSha256"]
    assert json.loads(flag("--model-pins")) == model["dependencies"]
    assert command[command.index("--") + 1:] == ["in.png", "--seed", "42", "--pipeline-type", "1536_cascade",
                                                 "--fov", "20.0"]
    assert "--moge-root" not in command


def test_fov_zero_runs_the_pinned_camera_estimator(tmp_path, monkeypatch):
    for name in ("PIXAL3D_DIR", "NAF_DIR", "MOGE_DIR", "UTILS3D_MOGE_DIR"):
        monkeypatch.setattr(mesh_recipe, name, tmp_path / name.lower())
    (tmp_path / "pixal3d_dir").mkdir()
    (tmp_path / "pixal3d_dir/inference.py").write_text("")
    (tmp_path / "naf_dir/weights").mkdir(parents=True)
    (tmp_path / "naf_dir/weights/naf_release.pth").write_bytes(b"")
    model = next(m for m in load_presets()["meshModels"] if m["id"] == "pixal3d")
    params = {"meshSeed": 42, "pipelineType": "1536_cascade", "fovDegrees": 0.0}
    with pytest.raises(RuntimeError, match="MoGe-1"):
        mesh_recipe.pixal3d_command(Path("python"), model, Path("in.png"), tmp_path, params)
    (tmp_path / "moge_dir/moge/model").mkdir(parents=True)
    (tmp_path / "moge_dir/moge/model/v1.py").write_text("")
    (tmp_path / "utils3d_moge_dir/utils3d_moge").mkdir(parents=True)
    command = [str(part) for part in mesh_recipe.pixal3d_command(Path("python"), model, Path("in.png"), tmp_path, params)]
    flag = lambda name: command[command.index(name) + 1]  # noqa: E731
    estimator = model["cameraEstimator"]
    assert (flag("--moge-repo"), flag("--moge-revision")) == (estimator["repo"], estimator["revision"])
    assert flag("--moge-root") == str(tmp_path / "moge_dir")
    # Estimator options go to the outer parser, before the run's own arguments.
    assert command.index("--moge-root") < command.index("--") and flag("--fov") == "0.0"


def test_worker_refuses_an_estimate_without_the_estimator(monkeypatch, tmp_path):
    base = ["pixal3d_infer.py", "--pixal3d-root", str(tmp_path), "--naf-root", str(tmp_path), "--naf-weights", "w",
            "--naf-sha256", "0" * 64, "--trellis-mac", str(tmp_path), "--model-revision", "r", "--model-pins", "{}",
            "--state-output", str(tmp_path / "s.npz"), "--", "in.png", "--seed", "1", "--pipeline-type", "1536_cascade"]
    for fov in ("0", "0.5", "130"):
        monkeypatch.setattr("sys.argv", [*base, "--fov", fov])
        with pytest.raises(SystemExit):
            pixal3d_infer.main()


def test_meta_records_the_field_of_view_that_was_used(tmp_path):
    (tmp_path / "source.json").write_text(json.dumps({"camera": {"fovDegrees": 23.917, "fovSource": "moge-1"}}))
    assert mesh_recipe.source_camera(tmp_path) == {"fovDegrees": 23.917, "fovSource": "moge-1"}
    assert mesh_recipe.source_camera(tmp_path / "missing") == {}
