"""UV layouts without shared texels, in plain numpy: Blender's projection and packer both leave a few."""
from __future__ import annotations

from collections import deque

import numpy as np

Array = np.ndarray


def covered(uv: Array, size: int, slack: float = 1e-3) -> tuple[Array, Array]:
    """(texel index, triangle) of every texel centre inside a triangle, ``slack`` (barycentric) away from its edges."""
    px = uv * size - 0.5
    lo = np.clip(np.ceil(px.min(axis=1)).astype(int), 0, size - 1)
    hi = np.clip(np.floor(px.max(axis=1)).astype(int), 0, size - 1)
    a, e1, e2 = px[:, 0], px[:, 1] - px[:, 0], px[:, 2] - px[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    cells, owners = [], []
    for f in np.flatnonzero((np.abs(area) > 1e-9) & (hi >= lo).all(axis=1)):
        x, y = np.meshgrid(np.arange(lo[f, 0], hi[f, 0] + 1), np.arange(lo[f, 1], hi[f, 1] + 1))
        dx, dy = x - a[f, 0], y - a[f, 1]
        v = (dx * e2[f, 1] - dy * e2[f, 0]) / area[f]
        w = (dy * e1[f, 0] - dx * e1[f, 1]) / area[f]
        inside = (v > slack) & (w > slack) & (v + w < 1 - slack)
        cells.append((y * size + x)[inside])
        owners.append(np.full(len(cells[-1]), f))
    return np.concatenate(cells), np.concatenate(owners)


def split_overlaps(uv: Array, vertices: Array, size: int = 1024) -> tuple[Array, int]:
    """Chart number per triangle such that no chart covers a texel twice, and how many texels were covered twice.

    A projection lays an arm over the chest behind it when both face the same way: one island, two surfaces, one
    set of texels. Each island is regrown face by face; a face that would land on the chart already grown starts
    the next one. ``uv`` (triangles, 3, 2) and ``vertices`` (triangles, 3) of one packed layout.
    """
    count = len(uv)
    cell, face = covered(uv, size)
    order = np.lexsort((face, cell))
    cell, face = cell[order], face[order]
    clashes: list[set[int]] = [set() for _ in range(count)]
    twice = 0
    for step in (1, 2, 3):
        same = cell[step:] == cell[:-step]
        twice = max(twice, int(same.sum()))
        for i, j in {(int(i), int(j)) for i, j in zip(face[:-step][same], face[step:][same])}:
            clashes[i].add(j)
            clashes[j].add(i)
    # Neighbours share an edge of the mesh and of the layout.
    edges: dict[tuple, list[int]] = {}
    corner = np.round(uv * 1e5).astype(int)
    for f in range(count):
        for k in range(3):
            ends = sorted((int(vertices[f, c]), int(corner[f, c, 0]), int(corner[f, c, 1])) for c in (k, (k + 1) % 3))
            edges.setdefault((ends[0], ends[1]), []).append(f)
    beside: list[list[int]] = [[] for _ in range(count)]
    for faces in edges.values():
        for i in faces:
            beside[i] += [j for j in faces if j != i]
    chart, charts = np.full(count, -1), 0
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    size_of = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    for start in np.argsort(-size_of):
        if chart[start] >= 0:
            continue
        queue, taken = deque([int(start)]), set()
        while queue:
            f = queue.popleft()
            if chart[f] >= 0 or clashes[f] & taken:
                continue
            chart[f] = charts
            taken.add(f)
            queue.extend(j for j in beside[f] if chart[j] < 0)
        charts += 1
    return chart, twice


def shared_texels(uv: Array, size: int) -> int:
    """Texels that more than one triangle claims."""
    return int((np.bincount(covered(uv, size)[0]) > 1).sum())


def separate_charts(obj) -> None:
    """Blender mesh object: give surfaces that the projection laid over each other their own islands. Pack afterwards."""
    me = obj.data
    me.calc_loop_triangles()
    count = len(me.loop_triangles)
    loops, vertex, face = (np.empty(count * k, dtype=np.int32) for k in (3, 3, 1))
    me.loop_triangles.foreach_get("loops", loops)
    me.loop_triangles.foreach_get("vertices", vertex)
    me.loop_triangles.foreach_get("polygon_index", face)
    uv = np.empty(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    chart, _ = split_overlaps(uv[loops].reshape(count, 3, 2).astype(float), vertex.reshape(count, 3))
    # A polygon stays whole: its first triangle decides.
    first = np.unique(face, return_index=True)[1]
    of_face = np.zeros(len(me.polygons), dtype=int)
    of_face[face[first]] = chart[first]
    # Kept near the origin: single precision is too coarse for a texel a few hundred units out.
    column, row = np.divmod(of_face[face], 24)
    uv[loops] += 1.5 * np.repeat(np.stack([column, row], axis=1), 3, axis=0)
    me.uv_layers.active.data.foreach_set("uv", uv.reshape(-1))
