"""Upright pose for a mesh made in the input camera's frame (runs without the engine imports).

Pixal3D reconstructs what the camera saw, so the object keeps the camera's elevation as a
tilt and its azimuth as a turn. A game asset must rest on its base with its sides on the
axes. Engine frame: +Z is the camera's up and the camera looks from -Y.

Tilt: among convex hull facets facing down within 45 degrees of the camera's down (the
model trains on elevations up to 45 degrees, so the base is there and a side is not),
facets grouped by normal within 3 degrees; the group with the most area is the plane the
object rests on. Turn: the smallest turn about the new up that gives the top-view
footprint its smallest bounding rectangle, the input-facing side becoming the front (-Y).
Each correction is skipped when its evidence is weak, and the report says which ran.
"""

from __future__ import annotations

import numpy as np

CONE_DEGREES = 45.0
GROUP_DEGREES = 3.0
MIN_SUPPORT_SHARE = 0.05  # base plane area / footprint area; a rounded bottom gives under 1%
MAX_FOOTPRINT_RATIO = 0.97  # turn only when the rectangle shrinks by at least 3%
SAMPLES = 300_000


def _rotation_to(a, b):
    """Rotation taking unit vector ``a`` onto unit vector ``b`` (not opposite)."""
    v = np.cross(a, b)
    c = float(a @ b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def _turn(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _support(points):
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    normals = hull.equations[:, :3]
    corners = points[hull.simplices]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    candidates = np.nonzero(-normals[:, 2] > np.cos(np.radians(CONE_DEGREES)))[0]
    if not len(candidates):
        return None, 0.0
    close = np.cos(np.radians(GROUP_DEGREES))
    group_area = [(area[normals @ normals[i] > close].sum(), i) for i in candidates]
    best_area, best = max(group_area)
    group = normals @ normals[best] > close
    normal = (normals[group] * area[group, None]).sum(axis=0)
    return normal / np.linalg.norm(normal), float(best_area)


def _footprint(points):
    """Hull area of the top view, and the turn in [-45, 45) degrees with the smallest rectangle."""
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points[:, :2])
    ring = points[hull.vertices, :2]
    edges = np.roll(ring, -1, axis=0) - ring
    # The smallest bounding rectangle has a side along a hull edge (rotating calipers).
    angles = (np.arctan2(edges[:, 1], edges[:, 0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4

    def rectangle(angle):
        turned = ring @ _turn(-angle)[:2, :2].T
        return float(np.ptp(turned[:, 0]) * np.ptp(turned[:, 1]))

    areas = [rectangle(angle) for angle in angles]
    best = int(np.argmin(areas))
    return float(hull.volume), float(angles[best]), areas[best] / rectangle(0.0)


def estimate(vertices, *, seed=0):
    """Rotation (3x3, applied as ``R @ v``) that stands the mesh up, and what it found."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(vertices) > SAMPLES:
        vertices = vertices[np.random.default_rng(seed).choice(len(vertices), SAMPLES, replace=False)]
    normal, base_area = _support(vertices)
    footprint_area = _footprint(vertices)[0]
    share = base_area / footprint_area if footprint_area > 0 else 0.0
    level = np.eye(3)
    tilt = 0.0
    tilt_applied = normal is not None and share >= MIN_SUPPORT_SHARE
    if tilt_applied:
        level = _rotation_to(-normal, np.array([0.0, 0.0, 1.0]))
        tilt = float(np.degrees(np.arccos(np.clip(-normal[2], -1, 1))))
    _, angle, ratio = _footprint(vertices @ level.T)
    turn_applied = ratio <= MAX_FOOTPRINT_RATIO
    rotation = (_turn(-angle) if turn_applied else np.eye(3)) @ level
    return rotation, {
        "method": "convex-hull base plane + smallest footprint rectangle",
        "matrix": rotation.round(9).tolist(),
        "tiltDegrees": round(tilt, 3), "tiltApplied": bool(tilt_applied), "baseShare": round(share, 4),
        "turnDegrees": round(float(np.degrees(angle)), 3) if turn_applied else 0.0,
        "turnApplied": bool(turn_applied), "footprintRatio": round(ratio, 4),
    }
