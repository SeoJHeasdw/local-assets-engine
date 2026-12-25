"""Creature kit stage: SDF shapes (creature_shapes) -> clay mesh -> game mesh, maps drawn per texel (creature_texels), FBX.

Blender +Z up, the creature faces -Y. Unity's default FBX import (Bake Axis Conversion off) reads it as
Unity (x, y, z) = Blender (-x, z, -y), so in Unity the creature faces +Z, its pivot is the bottom centre and
the root has identity rotation. Bake Axis Conversion would add a half turn about Y.
Body textures follow the game's map contract: T_<name>_basecolor (sRGB), _normal (OpenGL),
_metallicsmoothness (R metallic, G AO, A smoothness). Creatures: slots 0 Body, 1 Glow, and the eyes apart, one mesh per
expression (SM_<name>_eyes_open/_shut/_happy/_hurt) on the two-tone T_creature_eyes. The player: slots 0 Body, 1 Eye.
The player is a Humanoid-named skeleton with Idle/Walk/Run/Swing/CrouchIdle/CrouchWalk takes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from PIL import Image
from skimage.measure import marching_cubes

from . import progress_line
from .creature_shapes import (PIECES, PLAYER_BONES, PLAYER_OUTFITS, Spec, hex_color, raycast_front, relief,
                              soften_shoulders, split_player_weights, srgb_to_linear)
from .creature_texels import local_surface, on_surface, paint_maps, sparse_grid, texels
from .uv_charts import separate_charts

EXPRESSIONS = ("open", "shut", "happy", "hurt")
EYE_TONES = ("#1d1716", "#ffffff")   # left and right half of T_creature_eyes: the eye and its catchlight
FPS = 30
# Occlusion rays start this far outside the game mesh, as a share of the height. The clay lies within 0.4% of it;
# from 1.5% (2.6 cm on the player) rays started beyond the other leg and took its outside.
CAGE = 0.005


# ---------------------------------------------------------------- scene helpers

def reset() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.render.engine = "CYCLES"
    scene.render.fps = FPS
    scene.cycles.device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        devices = [d for d in prefs.devices if d.type == "METAL"]
        for device in devices:
            device.use = True
        if devices:
            scene.cycles.device = "GPU"
    except (KeyError, TypeError, AttributeError):
        pass
    world = bpy.data.worlds.new("World")
    scene.world = world


def activate(obj, *others) -> None:
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    for o in (obj, *others):
        o.select_set(True)
    bpy.context.view_layer.objects.active = obj


def mesh_object(name: str, verts, faces) -> bpy.types.Object:
    me = bpy.data.meshes.new(name)
    faces = faces.tolist() if isinstance(faces, np.ndarray) else [list(f) for f in faces]
    me.from_pydata(np.asarray(verts, dtype=float).tolist(), [], faces)
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    return obj


def verts_of(obj) -> np.ndarray:
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def ellipsoid_mesh(name, center, axes, radii, segments=16, rings=8, front=False):
    """UV-sphere ellipsoid with semi-axes radii along the given unit axes (columns: right, up, out).

    ``front``: leave out the half that is sunk into the skin.
    """
    verts, faces = [], []
    verts.append((0, 0, -1))
    for i in range(1, rings):
        theta = math.pi * i / rings
        for j in range(segments):
            phi = 2 * math.pi * j / segments
            verts.append((math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), -math.cos(theta)))
    verts.append((0, 0, 1))
    top = len(verts) - 1
    for j in range(segments):
        faces.append((0, 1 + (j + 1) % segments, 1 + j))
    for i in range(rings - 2):
        a, b = 1 + i * segments, 1 + (i + 1) * segments
        for j in range(segments):
            j2 = (j + 1) % segments
            faces.append((a + j, a + j2, b + j2, b + j))
    last = 1 + (rings - 2) * segments
    for j in range(segments):
        faces.append((last + j, last + (j + 1) % segments, top))
    if front:
        faces = [f for f in faces if max(verts[i][2] for i in f) > -0.2]
        kept = sorted({i for f in faces for i in f})
        index = {old: new for new, old in enumerate(kept)}
        verts, faces = [verts[i] for i in kept], [tuple(index[i] for i in f) for f in faces]
    local = np.array(verts) * np.asarray(radii)
    world = np.asarray(center) + local @ np.asarray(axes).T
    return mesh_object(name, world, faces)


def join(objects, name):
    activate(objects[0], *objects[1:])
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = name
    obj.data.name = name
    return obj


def triangles(obj) -> int:
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def apply_modifier(obj, mod) -> None:
    activate(obj)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def duplicate(obj, name):
    copy = obj.copy()
    copy.data = obj.data.copy()
    copy.name = name
    copy.data.name = name
    bpy.context.scene.collection.objects.link(copy)
    return copy


# ---------------------------------------------------------------- geometry

def eye_frame(spec: Spec, eye):
    p, n = raycast_front(spec, eye.x, eye.z)
    up = np.array([0.0, 0.0, 1.0]) - n * n[2]
    up /= np.linalg.norm(up)
    right = np.cross(up, n)
    a = math.radians(eye.tilt * (1 if eye.x >= 0 else -1))
    right, up = right * math.cos(a) + up * math.sin(a), -right * math.sin(a) + up * math.cos(a)
    return p, n, right, up


def eye_parts(spec: Spec):
    """Eye meshes (Eye slot) and their catchlights (body texture, white)."""
    eyes, glints = [], []
    for k, eye in enumerate(spec.eyes):
        p, n, right, up = eye_frame(spec, eye)
        depth = eye.depth or 0.35 * eye.w
        center = p - n * depth * 0.45
        axes = np.stack([right, up, n], axis=1)
        eyes.append((ellipsoid_mesh(f"eye{k}", center, axes, (eye.w / 2, eye.h / 2, depth), 18, 10, front=True), eye))
        if not eye.glint:
            continue
        # Catchlights keep one light direction (upper left as seen from the front) on both eyes.
        world_right = np.array([1.0, 0.0, 0.0])
        for (u, v, size) in ((-0.26, 0.24, 0.2), (0.2, -0.22, 0.09)):
            du, dv = u * eye.w, v * eye.h
            r_axis = world_right - n * (world_right @ n)
            r_axis /= np.linalg.norm(r_axis)
            u_axis = np.cross(n, r_axis)
            s = (du / (eye.w / 2)) ** 2 + (dv / (eye.h / 2)) ** 2
            out = depth * math.sqrt(max(1 - s, 0.05))
            c = center + r_axis * du + u_axis * dv + n * (out - depth * 0.08)
            g_axes = np.stack([r_axis, u_axis, n], axis=1)
            glints.append((ellipsoid_mesh(f"glint{k}", c, g_axes, (eye.w * size * 0.5, eye.w * size * 0.55, depth * 0.2), 8, 5, front=True), eye))
    return eyes, glints


def eye_line(expression: str, side: float, steps: int = 11) -> np.ndarray:
    """(across, up) points of a drawn eye in half eye sizes: ``shut`` hangs down, ``happy`` arches, ``hurt`` is > or <.

    ``side`` is +1 for the eye on the creature's left (+X): the hurt eye points to the nose.
    """
    t = np.linspace(-1, 1, steps)
    if expression == "shut":
        return np.stack([1.1 * t, 0.42 * t ** 2 - 0.3], axis=1)
    if expression == "happy":
        return np.stack([1.1 * t, 0.42 - 0.85 * t ** 2], axis=1)
    return np.stack([side * (1.7 * np.abs(t) - 0.85), 0.72 * t], axis=1)


def line_eye(spec: Spec, eye, expression: str, name: str, sides: int = 6):
    """A dark line lying on the face where the eye was: a tube with pointed ends."""
    p, _, right, up = eye_frame(spec, eye)
    line = eye_line(expression, 1.0 if eye.x >= 0 else -1.0)
    thick = 0.105 * max(eye.w, eye.h)
    points, outs = [], []
    for u, v in line:
        at = p + right * u * eye.w / 2 + up * v * eye.h / 2
        spot, n = raycast_front(spec, at[0], at[2])
        points.append(spot)
        outs.append(n)
    points, outs = np.array(points), np.array(outs)
    along = np.gradient(points, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    across = np.cross(outs, along)
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    ends = np.linspace(-1, 1, len(line))
    radius = thick * (0.35 + 0.65 * np.sqrt(1 - ends ** 2))
    angle = 2 * np.pi * np.arange(sides) / sides
    # Flatter than wide, with its middle a little above the skin so the coarser game mesh cannot swallow it.
    ring = (across[:, None] * np.cos(angle)[None, :, None] + outs[:, None] * 0.6 * np.sin(angle)[None, :, None]) * radius[:, None, None]
    verts = (points[:, None] + outs[:, None] * thick * 0.2 + ring).reshape(-1, 3)
    faces = []
    for i in range(len(line) - 1):
        for j in range(sides):
            k = (j + 1) % sides
            faces.append((i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j))
    faces += [tuple(range(sides))[::-1], tuple(range((len(line) - 1) * sides, len(line) * sides))]
    obj = mesh_object(name, verts, faces)
    me = obj.data
    if sum((f.center - Vector(points.mean(axis=0))).dot(f.normal) * f.area for f in me.polygons) < 0:
        me.flip_normals()
    return obj


def paint_tone(obj, tone: int) -> None:
    """All of the mesh on one half of the two-tone eye texture."""
    layer = obj.data.uv_layers.active or obj.data.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", np.tile([0.25 + 0.5 * tone, 0.5], len(obj.data.loops)).astype(np.float32))


def expression_meshes(spec: Spec, eyes, glints, name: str, material) -> dict:
    """One mesh per expression, the open eyes with their catchlights."""
    made = {}
    for expression in EXPRESSIONS:
        if expression == "open":
            parts = [e for e, _ in eyes]
        else:
            parts = [line_eye(spec, eye, expression, f"{expression}{k}") for k, eye in enumerate(spec.eyes)]
        for part in parts:
            paint_tone(part, 0)
        if expression == "open":
            for glint, _ in glints:
                paint_tone(glint, 1)
                parts.append(glint)
        obj = join(parts, f"SM_{name}_eyes_{expression}")
        obj.data.materials.clear()
        obj.data.materials.append(material)
        obj.data.polygons.foreach_set("material_index", np.zeros(len(obj.data.polygons), dtype=np.int32))
        made[expression] = obj
    return made


def write_eye_tones(folder: Path) -> str:
    image = Image.new("RGB", (8, 4), EYE_TONES[0])
    image.paste(EYE_TONES[1], (4, 0, 8, 4))
    image.save(folder / "T_creature_eyes.png")
    return "T_creature_eyes.png"


def high_mesh(spec: Spec, seed: int):
    """The clay: the distance surface with its mid-scale relief. Colours and fine detail are drawn per texel later."""
    field, origin, h = sparse_grid(spec, spec.voxel or spec.height / 330)
    verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=(h, h, h), allow_degenerate=False)
    verts = verts + origin
    # marching_cubes winds faces so their normals follow the field's gradient: outward for an SDF.
    verts, n = on_surface(spec, verts, h)
    detail = local_surface(spec, verts, n, seed)["detail"]
    verts = verts + n * relief(spec, verts, detail, seed, n)[:, None]
    return mesh_object(f"{spec.name}_high", verts, faces)


def decimate_to(obj, faces: int) -> None:
    mod = obj.modifiers.new("decimate", "DECIMATE")
    mod.ratio = min(1.0, faces / max(triangles(obj), 1))
    mod.use_collapse_triangulate = True
    apply_modifier(obj, mod)


def unwrap(obj) -> None:
    activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(62), island_margin=0.004, area_weight=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    separate_charts(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, margin=0.004)
    bpy.ops.object.mode_set(mode="OBJECT")


# ---------------------------------------------------------------- baking

def bake_occlusion(spec: Spec, high, low, size: int) -> np.ndarray:
    """Occlusion of the clay on the game mesh's UVs, top row first."""
    scene = bpy.context.scene
    mat = bpy.data.materials.new("BakeTarget")
    low.data.materials.clear()
    low.data.materials.append(mat)
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    mat.node_tree.nodes.active = tex
    high.data.materials.clear()
    high.data.materials.append(bpy.data.materials.new("BakeSource"))
    image = bpy.data.images.new("ao", size, size, alpha=False, float_buffer=False)
    image.colorspace_settings.name = "Non-Color"
    tex.image = image
    scene.cycles.samples = 96
    scene.world.light_settings.distance = 0.22 * spec.height
    activate(low, high)
    bpy.ops.object.bake(type="AO", use_selected_to_active=True, cage_extrusion=CAGE * spec.height, max_ray_distance=0.05 * spec.height,
                        margin=max(8, size // 64), use_clear=True)
    px = np.empty(size * size * 4, dtype=np.float32)
    image.pixels.foreach_get(px)
    return px.reshape(size, size, 4)[::-1, :, 0].copy()


def corner_data(obj) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """UVs, (position, normal, tangent, bitangent) of every triangle corner as the game's shader gets them, and the face of each triangle."""
    me = obj.data
    me.calc_loop_triangles()
    me.calc_tangents(uvmap=me.uv_layers.active.name)
    count = len(me.loop_triangles)
    loops, face = np.empty(count * 3, dtype=np.int32), np.empty(count, dtype=np.int32)
    me.loop_triangles.foreach_get("loops", loops)
    me.loop_triangles.foreach_get("polygon_index", face)

    def read(key, width, kind=np.float32):
        data = np.empty(len(me.loops) * width, dtype=kind)
        me.loops.foreach_get(key, data)
        return data.reshape(-1, width)[loops].reshape(count, 3, width).astype(float)
    normal, tangent, sign = read("normal", 3), read("tangent", 3), read("bitangent_sign", 1)
    vertex = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", vertex)
    corners = {"p": verts_of(obj)[vertex[loops]].reshape(count, 3, 3), "n": normal, "t": tangent, "b": np.cross(normal, tangent) * sign}
    return triangle_uvs(obj)[0].astype(float), corners, face


def make_maps(spec: Spec, high, low, body_faces: int, seed: int) -> dict[str, np.ndarray]:
    size = spec.texture
    ao = bake_occlusion(spec, high, low, size)
    print(progress_line(0, 0, f"{spec.name} 가림"), flush=True)
    uv, corners, face = corner_data(low)
    tx = texels(uv, corners, size)
    maps = paint_maps(spec, tx, seed, face[tx.face] >= body_faces, ao[tx.at[:, 0], tx.at[:, 1]])
    maps["color"] = linear_to_srgb(maps["color"])
    print(progress_line(0, 0, f"{spec.name} 질감"), flush=True)
    return maps


def save_png(path: Path, rgb: np.ndarray, alpha: np.ndarray | None = None) -> None:
    data = np.clip(rgb, 0, 1)
    if alpha is not None:
        data = np.concatenate([data, np.clip(alpha, 0, 1)[..., None]], axis=2)
    Image.fromarray((data * 255 + 0.5).astype(np.uint8), "RGBA" if alpha is not None else "RGB").save(path)


def inward_normal_share(normal: np.ndarray, uv: np.ndarray, area: np.ndarray, samples: int = 200_000) -> float:
    """Share of the surface whose tangent-space normal points into the mesh: a bake ray hit the wrong surface.

    ``normal`` holds the map top row first, ``uv`` the three corners of every triangle (V up), ``area`` their weight.
    """
    rng = np.random.default_rng(0)
    face = rng.choice(len(area), samples, p=area / area.sum())
    at = (uv[face] * rng.dirichlet((1, 1, 1), samples)[..., None]).sum(axis=1)
    height, width = normal.shape[:2]
    row = np.clip(((1 - at[:, 1]) * height).astype(int), 0, height - 1)
    column = np.clip((at[:, 0] * width).astype(int), 0, width - 1)
    return float((normal[row, column, 2] < 0.5).mean())


def triangle_uvs(obj) -> tuple[np.ndarray, np.ndarray]:
    """UV corners and area of every triangle."""
    me = obj.data
    me.calc_loop_triangles()
    count = len(me.loop_triangles)
    loops, area = np.empty(count * 3, dtype=np.int32), np.empty(count, dtype=np.float32)
    me.loop_triangles.foreach_get("loops", loops)
    me.loop_triangles.foreach_get("area", area)
    uv = np.empty(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    return uv.reshape(-1, 2)[loops].reshape(count, 3, 2), area.astype(np.float64)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def tint_of(hexcode: str) -> np.ndarray:
    """What the grey cloth (#c8c8c8) is multiplied by to become ``hexcode``, linear."""
    return hex_color(hexcode) / srgb_to_linear(np.array([0xC8 / 255] * 3))


def write_maps(maps, folder: Path, name: str, outfits: dict[str, str] | None) -> dict[str, str]:
    """``outfits``: the cloth stays grey in one colour map whose alpha says where to tint, plus a tiny tint map per colour.

    They fit URP Lit's detail inputs: colour x lerp(1, 2 x detail albedo, detail mask alpha), so a tint is stored halved.
    """
    ao = maps["ao"][..., 0]
    color = maps["color"][..., :3]
    # A little occlusion in the colour keeps creases readable under direct sun (URP AO only darkens ambient).
    shade = (0.8 + 0.2 * ao)[..., None]
    files = {}
    if outfits:
        lin = srgb_to_linear(color) * shade
        mask = maps["outfit"][..., 0:1]
        files["basecolor"] = f"T_{name}_basecolor.png"
        save_png(folder / files["basecolor"], linear_to_srgb(lin), mask[..., 0])
        for key, hexcode in outfits.items():
            files[f"tint_{key}"] = f"T_{name}_tint_{key}.png"
            save_png(folder / files[f"tint_{key}"], np.broadcast_to(linear_to_srgb(tint_of(hexcode) / 2), (4, 4, 3)))
        # Only for the GLB and the review renders, which know no tint.
        files["previewcolor"] = "preview_basecolor.png"
        save_png(folder / files["previewcolor"], linear_to_srgb(lin * (1 - mask + mask * tint_of(next(iter(outfits.values()))))))
    else:
        files["basecolor"] = f"T_{name}_basecolor.png"
        save_png(folder / files["basecolor"], color * shade)
    files["normal"] = f"T_{name}_normal.png"
    save_png(folder / files["normal"], maps["normal"][..., :3])
    zeros = np.zeros_like(ao)
    files["metallicsmoothness"] = f"T_{name}_metallicsmoothness.png"
    save_png(folder / files["metallicsmoothness"], np.stack([maps["metal"][..., 0], ao, zeros], axis=2), maps["gloss"][..., 0])
    return files


# ---------------------------------------------------------------- materials for export and review

def preview_material(name, folder: Path, files: dict, base_key="basecolor"):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    def image(key, colorspace):
        img = bpy.data.images.load(str(folder / files[key]), check_existing=True)
        img.colorspace_settings.name = colorspace
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        return node

    base = image(base_key, "sRGB")
    nt.links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    normal = image("normal", "Non-Color")
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(normal.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    ms = image("metallicsmoothness", "Non-Color")
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(ms.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Red"], bsdf.inputs["Metallic"])
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(ms.outputs["Alpha"], inv.inputs[1])
    nt.links.new(inv.outputs[0], bsdf.inputs["Roughness"])
    return mat


def flat_material(name, color_hex, roughness=0.15, emission=None, strength=0.0):
    mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*hex_color(color_hex), 1)
    bsdf.inputs["Roughness"].default_value = roughness
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*hex_color(emission), 1)
        bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def eye_material(spec: Spec, tones: Path | None) -> bpy.types.Material:
    if spec.template == "floater":
        return flat_material("Eye", "#ffe3a0", 0.4, "#ffd580", 6.0)
    eye = flat_material("Eye", EYE_TONES[0], 0.12)
    if tones:
        tree = eye.node_tree
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(tones), check_existing=True)
        node.interpolation = "Closest"
        tree.links.new(node.outputs["Color"], tree.nodes.get("Principled BSDF").inputs["Base Color"])
    return eye


def slot_materials(spec: Spec, folder: Path, files: dict, base_key="basecolor", tones: Path | None = None):
    body = preview_material("Body", folder, files, base_key)
    eye = eye_material(spec, tones)
    glow = flat_material("Glow", "#f2f7a8", 0.4, "#e9ff7a", 5.0)
    return {"Body": body, "Eye": eye, "Glow": glow}


def assign_slots(obj, slot_of_face: np.ndarray, mats: dict, used: list[str]) -> None:
    obj.data.materials.clear()
    for slot in used:
        obj.data.materials.append(mats[slot])
    obj.data.polygons.foreach_set("material_index", slot_of_face.astype(np.int32))


# ---------------------------------------------------------------- building one piece

def build_piece(spec: Spec, out: Path, seed: int) -> dict:
    reset()
    player = spec.name == "player"
    name = "player" if player else f"creature_{spec.name}"
    folder = out / spec.name
    folder.mkdir(parents=True, exist_ok=True)

    high = high_mesh(spec, seed)
    eyes, glints = eye_parts(spec)
    blobs = [(ellipsoid_mesh(f"blob{i}", b.c, np.eye(3), b.radii, 20, 10), b) for i, b in enumerate(spec.blobs)]

    low = duplicate(high, f"{spec.name}_low")
    decimate_to(low, spec.faces)
    clay_faces = len(low.data.polygons)
    if player and glints:
        # The player's catchlights are part of its body; creatures keep them with their eyes, which change.
        high = join([high, *[duplicate(g, g.name + "_hi") for g, _ in glints]], high.name)
        low = join([low, *[g for g, _ in glints]], low.name)
    unwrap(low)

    if not player:
        # A creature's eyes close: their shadow must not be baked into the face behind them.
        for part, _ in (*eyes, *glints):
            part.hide_render = True
    maps = make_maps(spec, high, low, clay_faces, seed)
    for part, _ in eyes:
        part.hide_render = False
    inward = inward_normal_share(maps["normal"], *triangle_uvs(low))
    files = write_maps(maps, folder, name, PLAYER_OUTFITS if player else None)
    if not player:
        files["eyes"] = write_eye_tones(folder)
    mats = slot_materials(spec, folder, files, "previewcolor" if player else "basecolor", None if player else folder / files["eyes"])

    # Body faces first, then the player's eyes or the glowing blobs, each in their own slot.
    body_faces = len(low.data.polygons)
    extras = [(e, eye.bone) for e, eye in eyes] if player else [(b, blob.bone) for b, blob in blobs]
    parts = [low] + [part for part, _ in extras]
    slots = [0] + [1] * len(extras)
    counts = [len(p.data.polygons) for p in parts]
    bones = [""] + [bone for _, bone in extras]
    used = ["Body"] + ([("Eye" if player else "Glow")] if extras else [])
    face_slots = np.concatenate([np.full(c, s) for c, s in zip(counts, slots)])
    # Remember which vertices belong to which part (the player needs this for skinning).
    part_vertex = np.concatenate([np.full(len(p.data.vertices), i) for i, p in enumerate(parts)])
    final = join(parts, f"SM_{name}_LOD0" if spec.name != "player" else f"SK_{name}_LOD0")
    assign_slots(final, face_slots, mats, used)

    for attr in list(final.data.color_attributes):
        final.data.color_attributes.remove(attr)
    faces_shown = {}
    if not player:
        faces_shown = expression_meshes(spec, eyes, glints, name, mats["Eye"])
        # Pivot at the bottom centre. The player's soles already sit on z = 0 and its bones assume so.
        lift = verts_of(final)[:, 2].min()
        for obj in (final, *faces_shown.values()):
            obj.data.transform(Matrix.Translation((0, 0, -lift)))

    lod1 = duplicate(final, final.name.replace("LOD0", "LOD1"))
    body_ratio = 0.45
    mod = lod1.modifiers.new("decimate", "DECIMATE")
    mod.ratio = body_ratio
    apply_modifier(lod1, mod)

    result = {"name": name, "template": spec.template, "note": spec.note, "heightTarget": spec.height,
              "lod0Triangles": triangles(final) + (triangles(faces_shown["open"]) if faces_shown else 0),
              "lod1Triangles": triangles(lod1) + (triangles(faces_shown["open"]) if faces_shown else 0), "bodyFaces": body_faces,
              "expressions": {key: triangles(obj) for key, obj in faces_shown.items()},
              "texture": spec.texture, "slots": used, "inwardNormalShare": round(inward, 6), "files": files}
    bpy.data.objects.remove(high, do_unlink=True)

    if spec.name == "player":
        rig = build_rig()
        for obj in (final, lod1):
            skin(spec, obj, rig, part_vertex if obj is final else None, bones)
        animate(rig)
        objects = [rig, final, lod1]
        result["animations"] = [a.name for a in bpy.data.actions]
        result["outfits"] = PLAYER_OUTFITS
        stem = f"SK_{name}"
    else:
        objects = [final, lod1, *faces_shown.values()]
        stem = f"SM_{name}"

    lod1.hide_render = True
    if spec.name == "player":
        rest_pose(objects[0])
    result.update(export(objects, folder, stem, rigged=player,
                         shown=None if player else [final, faces_shown["open"]]))
    result["files"]["fbx"] = f"{stem}.fbx"
    result["files"]["glb"] = f"{stem}.glb"
    result["files"]["preview"] = "preview.png"
    for key, obj in faces_shown.items():
        obj.hide_render = key != "open"
    render_piece(spec, [final] + ([faces_shown["open"]] if faces_shown else []), folder / "preview.png")
    if faces_shown:
        render_expressions(spec, faces_shown, folder / "expressions.png")
        result["files"]["expressions"] = "expressions.png"
    if spec.name == "player":
        render_poses(objects[0], final, folder / "poses.png")
        result["files"]["poses"] = "poses.png"
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "piece.blend"), copy=True)
    with open(folder / "piece.json", "w") as handle:
        json.dump(result, handle, indent=1)
    return result


# ---------------------------------------------------------------- player rig and animation

def build_rig():
    arm = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", arm)
    bpy.context.scene.collection.objects.link(rig)
    activate(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (head, tail, parent) in PLAYER_BONES.items():
        bone = arm.edit_bones.new(name)
        bone.head = head
        bone.tail = tail
        bone.roll = 0.0
        if parent:
            bone.parent = arm.edit_bones[parent]
            bone.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def skin(spec: Spec, obj, rig, part_vertex, part_bones) -> None:
    """Weights from the SDF parts: each bone's parts compete by distance, blended over about a centimetre."""
    p = verts_of(obj)
    bones = list(PLAYER_BONES)
    union = [prim for prim in spec.prims if prim.op == "union"]
    dist = np.full((len(p), len(bones)), 9.0)
    for prim in union:
        j = bones.index(prim.bone)
        dist[:, j] = np.minimum(dist[:, j], prim.sdf(p))
    w = np.exp(-(dist - dist.min(axis=1, keepdims=True)) / 0.011)
    if part_vertex is not None:
        # Eyes (and anything else that is not the body) follow their own bone rigidly.
        for i, bone in enumerate(part_bones):
            if i and bone:
                rows = part_vertex == i
                w[rows] = 0
                w[rows, bones.index(bone)] = 1
    order = np.argsort(-w, axis=1)[:, :4]
    top = np.take_along_axis(w, order, axis=1)
    top /= top.sum(axis=1, keepdims=True)
    w = np.zeros_like(w)
    np.put_along_axis(w, order, top, axis=1)
    w = split_player_weights(soften_shoulders(w, p), p, limit=4, floor=0.01)
    groups = {name: obj.vertex_groups.new(name=name) for name in bones}
    for vi, bi in zip(*np.nonzero(w > 0.01)):
        groups[bones[bi]].add([int(vi)], float(w[vi, bi]), "REPLACE")
    obj.parent = rig
    mod = obj.modifiers.new("Rig", "ARMATURE")
    mod.object = rig


def frame_rot(a0, b0, a1, b1) -> Matrix:
    """Rotation taking the frame (a0, b0) to (a1, b1); b is made orthogonal to a."""
    def frame(a, b):
        a = Vector(a).normalized()
        b = Vector(b)
        b = (b - a * a.dot(b)).normalized()
        return Matrix((a, b, a.cross(b))).transposed()
    return frame(a1, b1) @ frame(a0, b0).transposed()


def euler(x=0.0, y=0.0, z=0.0) -> Matrix:
    from mathutils import Euler
    return Euler((math.radians(x), math.radians(y), math.radians(z)), "XYZ").to_matrix()


def rest_dir(name) -> Vector:
    head, tail, _ = PLAYER_BONES[name]
    return (Vector(tail) - Vector(head)).normalized()


ARM_ANCHOR = "Chest"
LEG_ANCHOR = "Hips"


def pose_rotations(rig, pose: dict) -> dict[str, Quaternion]:
    """pose: bone -> ('rot', Matrix) relative to parent, or ('aim', dir, secondary) in the anchor's frame."""
    absolute: dict[str, Matrix] = {}
    local: dict[str, Quaternion] = {}
    for name, (_, _, parent) in PLAYER_BONES.items():
        parent_abs = absolute[parent] if parent else Matrix.Identity(3)
        spec = pose.get(name)
        if spec is None:
            q_abs = parent_abs
        elif spec[0] == "rot":
            q_abs = parent_abs @ spec[1]
        else:
            anchor = ARM_ANCHOR if ("Arm" in name or "Hand" in name) else LEG_ANCHOR
            secondary_rest = Vector((0, -1, 0)) if "Foot" not in name and "Toes" not in name else Vector((0, 0, 1))
            q_abs = absolute[anchor] @ frame_rot(rest_dir(name), secondary_rest, spec[1], spec[2])
        absolute[name] = q_abs
        rest = rig.data.bones[name].matrix_local.to_3x3()
        local[name] = (rest.inverted() @ parent_abs.inverted() @ q_abs @ rest).to_quaternion()
    return local


def rx(v, deg):
    a = math.radians(deg)
    x, y, z = v
    return (x, y * math.cos(a) - z * math.sin(a), y * math.sin(a) + z * math.cos(a))


def leg_pose(pose, side, thigh, knee, foot_pitch=0.0, spread=0.0):
    """thigh: degrees forward from vertical; knee: degrees of bend."""
    s = 1 if side == "Left" else -1
    down = (s * spread, 0.0, -1.0)
    up_dir = rx(down, -thigh)
    low_dir = rx(down, -(thigh - knee))
    foot = rx((0.0, -0.86, -0.51), -foot_pitch)
    pose[f"{side}UpperLeg"] = ("aim", Vector(up_dir), Vector((0, -1, 0)))
    pose[f"{side}LowerLeg"] = ("aim", Vector(low_dir), Vector((0, -1, 0)))
    pose[f"{side}Foot"] = ("aim", Vector(foot), Vector((0, 0, 1)))


def arm_pose(pose, side, swing, elbow, out=0.17, hand_dir=None, handle=(0, -1, 0)):
    """swing: degrees forward from hanging; elbow: extra bend of the forearm forward."""
    s = 1 if side == "Left" else -1
    hang = (s * out, 0.0, -1.0)
    up_dir = rx(hang, -swing)
    low_dir = rx((s * out * 0.5, 0.0, -1.0), -(swing + elbow))
    pose[f"{side}UpperArm"] = ("aim", Vector(up_dir), Vector(handle))
    pose[f"{side}LowerArm"] = ("aim", Vector(low_dir), Vector(handle))
    pose[f"{side}Hand"] = ("aim", Vector(hand_dir or low_dir), Vector(handle))


def base_pose(crouch=0.0):
    pose = {}
    if crouch:
        pose["Hips"] = ("rot", euler(x=8 * crouch))
        pose["Spine"] = ("rot", euler(x=12 * crouch))
    for side in ("Left", "Right"):
        leg_pose(pose, side, 58 * crouch, 100 * crouch, 8 * crouch, spread=0.06)
        arm_pose(pose, side, 8 + 30 * crouch, 18 + 30 * crouch, out=0.12)
    return pose


def cycle_pose(t, *, stride, knee, arm, elbow, bob, lean, crouch=0.0, drop=0.0):
    pose = base_pose(crouch)
    c = math.cos(2 * math.pi * t)
    pose["Hips"] = ("rot", euler(x=8 * crouch, z=-5 * c))
    pose["Spine"] = ("rot", euler(x=lean + 12 * crouch))
    pose["Chest"] = ("rot", euler(z=7 * c))
    pose["Neck"] = ("rot", euler(x=-lean * 0.5, z=-3 * c))
    for side, phase in (("Left", 0.0), ("Right", 0.5)):
        a = 2 * math.pi * (t + phase)
        thigh = stride * math.cos(a) + 58 * crouch
        lift = max(0.0, -math.sin(a)) ** 1.3
        bend = 8 + knee * lift + 100 * crouch
        relative = (thigh - 58 * crouch) - (bend - 100 * crouch)
        leg_pose(pose, side, thigh, bend, foot_pitch=0.35 * relative + 8 * crouch - 10 * lift, spread=0.04)
        arm_pose(pose, side, arm * math.cos(a + math.pi) + 10 + 20 * crouch, elbow)
    height = -bob * math.cos(4 * math.pi * t) - drop
    return pose, height


def key_pose(rig, frame, pose, height=0.0):
    rotations = pose_rotations(rig, pose)
    hips = rig.pose.bones["Hips"]
    rest = rig.data.bones["Hips"].matrix_local.to_3x3()
    hips.location = rest.inverted() @ Vector((0, 0, height))
    hips.keyframe_insert("location", frame=frame)
    for name, q in rotations.items():
        pb = rig.pose.bones[name]
        previous = pb.rotation_quaternion.copy()
        if previous.dot(q) < 0:
            q = -q
        pb.rotation_quaternion = q
        pb.keyframe_insert("rotation_quaternion", frame=frame)


def crouch_drop(crouch: float) -> float:
    """How far the hips sink so the feet stay on the ground in the crouched leg pose."""
    thigh, knee = 0.43, 0.395
    a = math.radians(58 * crouch)
    b = math.radians(58 * crouch - 100 * crouch)
    return thigh + knee - (thigh * math.cos(a) + knee * math.cos(b))


def swing_pose(stage: str):
    pose = base_pose()
    if stage == "rest":
        return pose
    if stage == "windup":
        pose["Spine"] = ("rot", euler(x=-6, z=-10))
        pose["Chest"] = ("rot", euler(x=-6, z=-10))
        pose["RightUpperArm"] = ("aim", Vector((-0.5, 0.12, 0.86)), Vector((0, 1, 0)))
        pose["RightLowerArm"] = ("aim", Vector((-0.1, 0.8, 0.45)), Vector((0, -0.3, 0.95)))
        pose["RightHand"] = ("aim", Vector((-0.1, 0.8, 0.45)), Vector((0, -0.3, 0.95)))
        arm_pose(pose, "Left", 35, 40)
    elif stage == "strike":
        pose["Spine"] = ("rot", euler(x=14, z=10))
        pose["Chest"] = ("rot", euler(x=8, z=8))
        pose["RightUpperArm"] = ("aim", Vector((-0.12, -0.92, -0.3)), Vector((0, -0.2, -1)))
        pose["RightLowerArm"] = ("aim", Vector((-0.05, -0.99, -0.1)), Vector((0, -0.1, -1)))
        pose["RightHand"] = ("aim", Vector((-0.05, -0.99, -0.1)), Vector((0, -0.1, -1)))
        arm_pose(pose, "Left", -15, 25)
    return pose


def rest_pose(rig) -> None:
    """The FBX default pose must be the T-pose: Unity builds the Humanoid avatar from it."""
    rig.animation_data.action = None
    for pb in rig.pose.bones:
        pb.rotation_quaternion = Quaternion()
        pb.location = Vector()
    bpy.context.view_layer.update()


def new_action(rig, name):
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    rig.animation_data_create()
    rig.animation_data.action = action
    for pb in rig.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion()
        pb.location = Vector()
    return action


def animate(rig) -> None:
    activate(rig)
    # Idle: breathing.
    new_action(rig, "Idle")
    for f in range(0, 61, 10):
        t = f / 60
        pose = base_pose()
        pose["Chest"] = ("rot", euler(x=-1.5 * math.sin(2 * math.pi * t)))
        pose["Head"] = ("rot", euler(x=1.0 * math.sin(2 * math.pi * t)))
        key_pose(rig, f, pose, 0.004 * math.sin(2 * math.pi * t))
    clips = (("Walk", 20, dict(stride=32, knee=55, arm=28, elbow=35, bob=0.018, lean=6)),
             ("Run", 18, dict(stride=48, knee=100, arm=45, elbow=85, bob=0.035, lean=14)),
             ("CrouchWalk", 28, dict(stride=20, knee=30, arm=12, elbow=30, bob=0.01, lean=14, crouch=1.0,
                                     drop=crouch_drop(1.0))))
    for name, frames, args in clips:
        new_action(rig, name)
        for f in range(frames + 1):
            pose, height = cycle_pose(f / frames, **args)
            key_pose(rig, f, pose, height)
    new_action(rig, "CrouchIdle")
    for f in range(0, 61, 15):
        t = f / 60
        pose = base_pose(1.0)
        pose["Chest"] = ("rot", euler(x=-1.5 * math.sin(2 * math.pi * t)))
        key_pose(rig, f, pose, -crouch_drop(1.0) + 0.004 * math.sin(2 * math.pi * t))
    new_action(rig, "Swing")
    for f, stage in ((0, "rest"), (3, "windup"), (5, "windup"), (8, "strike"), (12, "rest")):
        key_pose(rig, f, swing_pose(stage))
    # Unity takes the model's default pose from the first take in the FBX (actions export in name order), and builds
    # the Humanoid avatar from that pose. A T-pose take whose name sorts first keeps the default pose a T-pose.
    new_action(rig, "0_TPose")
    for f in (0, 1):
        key_pose(rig, f, {})
    rig.animation_data.action = bpy.data.actions["Idle"]


# ---------------------------------------------------------------- export and review

def unity_bounds(objects) -> dict:
    pts = np.concatenate([np.array([o.matrix_world @ Vector(c) for c in o.bound_box]) for o in objects if o.type == "MESH"])
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    # Unity (x, y, z) = Blender (-x, z, -y) for this export.
    return {"min": [float(-mx[0]), float(mn[2]), float(-mx[1])], "max": [float(-mn[0]), float(mx[2]), float(-mn[1])]}


def export(objects, folder: Path, stem: str, rigged: bool, shown=None) -> dict:
    """The FBX holds every object; the GLB, which only the app's viewer reads, just ``shown``."""
    activate(objects[0], *objects[1:])
    bounds = unity_bounds(objects)
    if rigged:
        bpy.ops.export_scene.fbx(filepath=str(folder / f"{stem}.fbx"), use_selection=True,
                                 object_types={"ARMATURE", "MESH"}, add_leaf_bones=False, axis_forward="-Z", axis_up="Y",
                                 apply_unit_scale=True, apply_scale_options="FBX_SCALE_ALL", bake_space_transform=False,
                                 mesh_smooth_type="FACE", use_tspace=True, use_armature_deform_only=True,
                                 bake_anim=True, bake_anim_use_all_actions=True, bake_anim_use_nla_strips=False,
                                 bake_anim_force_startend_keying=True, bake_anim_simplify_factor=0.0,
                                 primary_bone_axis="Y", secondary_bone_axis="X")
    else:
        # Same reading as the rigged export in Unity's default import: the -Y front lands on +Z (eye positions, 2026-12-12).
        bpy.ops.export_scene.fbx(filepath=str(folder / f"{stem}.fbx"), use_selection=True, object_types={"MESH"},
                                 add_leaf_bones=False, axis_forward="-Z", axis_up="Y", apply_unit_scale=True,
                                 apply_scale_options="FBX_SCALE_UNITS", bake_space_transform=True,
                                 mesh_smooth_type="FACE", use_tspace=True, bake_anim=False)
    if shown:
        activate(shown[0], *shown[1:])
    bpy.ops.export_scene.gltf(filepath=str(folder / f"{stem}.glb"), export_format="GLB", use_selection=True,
                              export_yup=True, export_animations=rigged)
    return {"boundsUnity": bounds}


def studio(scene, transparent=False) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.film_transparent = transparent
    scene.view_settings.view_transform = "AgX"
    world = scene.world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.62, 0.68, 0.76, 1)
    bg.inputs["Strength"].default_value = 0.9
    if "Key" not in bpy.data.objects:
        sun = bpy.data.lights.new("Key", "SUN")
        sun.energy = 3.2
        sun.angle = math.radians(6)
        key = bpy.data.objects.new("Key", sun)
        key.rotation_euler = (math.radians(50), 0, math.radians(-35))
        bpy.context.scene.collection.objects.link(key)


def camera(scene, target, distance, yaw, pitch, lens=50.0):
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = lens
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    yaw_r, pitch_r = math.radians(yaw), math.radians(pitch)
    offset = Vector((math.sin(yaw_r) * math.cos(pitch_r), -math.cos(yaw_r) * math.cos(pitch_r), math.sin(pitch_r)))
    cam.location = Vector(target) + offset * distance
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    return cam


def render(scene, path: Path, width=512, height=512) -> None:
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def render_expressions(spec: Spec, faces: dict, path: Path) -> None:
    """The face from the front and from the side with every expression."""
    scene = bpy.context.scene
    studio(scene)
    points = [raycast_front(spec, eye.x, eye.z)[0] for eye in spec.eyes]
    target = np.mean(points, axis=0) + [0, 0, float(verts_of(faces["open"])[:, 2].mean()) - np.mean([p[2] for p in points])]
    sheet = Image.new("RGB", (400 * len(faces), 800))
    for column, key in enumerate(faces):
        for other, obj in faces.items():
            obj.hide_render = other != key
        for row, yaw in enumerate((0, -40)):
            cam = camera(scene, target, spec.height * 1.5, yaw, 6, 50)
            shot = path.with_name("_face.png")
            render(scene, shot, 400, 400)
            sheet.paste(Image.open(shot).convert("RGB"), (400 * column, 400 * row))
            shot.unlink()
            bpy.data.objects.remove(cam, do_unlink=True)
    for key, obj in faces.items():
        obj.hide_render = key != "open"
    sheet.save(path)


def render_piece(spec: Spec, objects, path: Path) -> None:
    scene = bpy.context.scene
    studio(scene)
    h = spec.height
    target = (0, 0, h * 0.5)
    shots = []
    for i, (yaw, pitch) in enumerate(((-35, 12), (90, 5), (180 + 35, 15), (0, 4))):
        cam = camera(scene, target, h * 2.6 + 0.3, yaw, pitch, 50)
        shot = path.with_name(f"_view{i}.png")
        render(scene, shot, 512, 512)
        shots.append(shot)
        bpy.data.objects.remove(cam, do_unlink=True)
    # Black silhouette from the front three-quarter view.
    black = flat_material("Silhouette", "#000000", 1.0)
    saved = {obj.name: list(obj.data.materials) for obj in objects}
    for obj in objects:
        for i in range(len(obj.data.materials)):
            obj.data.materials[i] = black
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    bpy.data.objects["Key"].hide_render = True
    cam = camera(scene, target, h * 2.6 + 0.3, -35, 12, 50)
    shot = path.with_name("_view_sil.png")
    render(scene, shot, 512, 512)
    shots.append(shot)
    bpy.data.objects.remove(cam, do_unlink=True)
    bpy.data.objects["Key"].hide_render = False
    for obj in objects:
        for i, m in enumerate(saved[obj.name]):
            obj.data.materials[i] = m
    sheet = Image.new("RGB", (512 * len(shots), 512), (40, 40, 40))
    for i, shot in enumerate(shots):
        sheet.paste(Image.open(shot).convert("RGB"), (512 * i, 0))
        shot.unlink()
    sheet.save(path)


def render_poses(rig, body, path: Path) -> None:
    scene = bpy.context.scene
    studio(scene)
    shots = []
    for action, frame in (("Idle", 0), ("Walk", 5), ("Run", 4), ("Swing", 4), ("Swing", 8), ("CrouchWalk", 7)):
        rig.animation_data.action = bpy.data.actions[action]
        scene.frame_set(frame)
        cam = camera(scene, (0, 0, 0.85), 4.2, -60, 8, 50)
        shot = path.with_name(f"_pose_{action}_{frame}.png")
        render(scene, shot, 384, 512)
        shots.append(shot)
        bpy.data.objects.remove(cam, do_unlink=True)
    rig.animation_data.action = bpy.data.actions["Idle"]
    scene.frame_set(0)
    sheet = Image.new("RGB", (384 * len(shots), 512))
    for i, shot in enumerate(shots):
        sheet.paste(Image.open(shot).convert("RGB"), (384 * i, 0))
        shot.unlink()
    sheet.save(path)


def lineup_view(width: float, height: float, depth: float, aspect: float, lens: float = 50.0) -> tuple[float, float]:
    """Target height and camera distance that keep the whole row in a 36 mm wide frame."""
    half = 18.0 / lens
    distance = max(width / 2 / half, height / 2 / (half / aspect)) * 1.08 + depth
    return height / 2, distance


def lineup(out: Path, results: dict) -> Path:
    """Every built piece side by side at true scale, in colour and as silhouettes."""
    reset()
    scene = bpy.context.scene
    studio(scene)
    x = top = front = 0.0
    placed = []
    for name, info in results.items():
        stem = info["name"]
        with bpy.data.libraries.load(str(out / name / "piece.blend")) as (src, dst):
            dst.objects = [n for n in src.objects if n.endswith(("LOD0", "_eyes_open")) or n == "Rig"]
        objs = [o for o in dst.objects if o is not None]
        for o in objs:
            scene.collection.objects.link(o)
        meshes = [o for o in objs if o.type == "MESH"]
        bpy.context.view_layer.update()
        pts = np.concatenate([np.array([o.matrix_world @ Vector(c) for c in o.bound_box]) for o in meshes])
        width = pts[:, 0].max() - pts[:, 0].min()
        x += width / 2 + 0.12
        shift = x - (pts[:, 0].max() + pts[:, 0].min()) / 2
        for o in objs:
            if o.parent is None:
                o.location.x += shift
        x += width / 2 + 0.12
        top, front = max(top, pts[:, 2].max()), max(front, -pts[:, 1].min())
        placed += meshes
    middle, distance = lineup_view(x, top, front, 1800 / 600)
    camera(scene, (x / 2, 0, middle), distance, 0, 4)
    path = out / "lineup.png"
    render(scene, path, 1800, 600)
    black = flat_material("Silhouette", "#000000", 1.0)
    for o in placed:
        for i in range(len(o.data.materials)):
            o.data.materials[i] = black
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    bpy.data.objects["Key"].hide_render = True
    render(scene, out / "lineup_silhouette.png", 1800, 600)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pieces", required=True)
    parser.add_argument("--seed", type=int, default=2210)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    names = [n for n in args.pieces.split(",") if n]
    results = {}
    for i, name in enumerate(names):
        print(progress_line(i, len(names) + 1, name), flush=True)
        results[name] = build_piece(PIECES[name](), args.output, args.seed + i)
    print(progress_line(len(names), len(names) + 1, "lineup"), flush=True)
    lineup(args.output, results)
    report = {"pieces": results, "lineup": "lineup.png", "silhouettes": "lineup_silhouette.png",
              "unityAxes": "Unity default import (Bake Axis Conversion off): Unity (x, y, z) = Blender (-x, z, -y); faces +Z; pivot at bottom centre"}
    (args.output / "creatures.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(progress_line(len(names) + 1, len(names) + 1, "done"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
