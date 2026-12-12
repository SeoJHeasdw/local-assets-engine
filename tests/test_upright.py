import numpy as np
import pytest

from local_assets_engine.recipes.mesh import input_view
from local_assets_engine.workers.upright import estimate


def camera_frame(points, elevation, azimuth):
    """What a camera at ``elevation`` above, turned ``azimuth`` around the object, reconstructs."""
    e, a = np.radians(elevation), np.radians(azimuth)
    tilt = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return points @ (tilt @ turn).T, tilt @ turn


def surface(mesh, count=60_000):
    import trimesh

    return trimesh.sample.sample_surface_even(mesh, count, seed=0)[0]


@pytest.mark.parametrize("extents, elevation, azimuth", [
    ((0.8, 0.5, 0.45), 25, 30),   # a chest seen in three-quarter view
    ((0.6, 0.4, 1.8), 40, -12),   # a tall wardrobe from high up: its big front is not its base
    ((0.8, 0.5, 0.45), -10, 5),   # seen from slightly below
])
def test_camera_posed_boxes_stand_back_on_their_base(extents, elevation, azimuth):
    import trimesh

    points, pose = camera_frame(surface(trimesh.creation.box(extents=extents)), elevation, azimuth)
    rotation, report = estimate(points)
    assert report["tiltApplied"] and report["turnApplied"]
    assert report["tiltDegrees"] == pytest.approx(abs(elevation), abs=0.5)
    np.testing.assert_allclose(rotation @ pose, np.eye(3), atol=0.01)
    np.testing.assert_allclose(np.ptp(points @ rotation.T, axis=0), extents, atol=0.01)
    # The review board looks at the standing asset from where the camera was.
    seen_azimuth, seen_elevation = input_view({"matrix": rotation.tolist()})
    assert seen_elevation == pytest.approx(elevation, abs=0.5)
    assert (seen_azimuth + azimuth + 180) % 360 - 180 == pytest.approx(0, abs=0.5)


def test_upright_axis_aligned_mesh_is_left_alone():
    import trimesh

    rotation, report = estimate(surface(trimesh.creation.box(extents=(0.8, 0.5, 0.45))))
    assert not report["turnApplied"] and report["tiltDegrees"] < 0.5
    np.testing.assert_allclose(rotation, np.eye(3), atol=0.01)


def test_round_bottom_is_not_guessed():
    import trimesh

    points, _ = camera_frame(surface(trimesh.creation.icosphere(subdivisions=5)), 25, 30)
    rotation, report = estimate(points)
    assert not report["tiltApplied"] and not report["turnApplied"]
    assert report["baseShare"] < 0.05
    np.testing.assert_array_equal(rotation, np.eye(3))
