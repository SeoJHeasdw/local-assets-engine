"""Camp kit stage: camp_craft parts -> one shared atlas (colour, normal, metallic-smoothness) -> LODs, FBX, GLB, previews.

Every piece samples the same atlas, so a camp full of furniture draws with one body material. What a snuffed light has
to hide (panes, pods, flames) is a second mesh, ``<piece>_glow``, on the same atlas: the game gives it a copy of the
material whose emission map is the base colour.
Blender +Z up; the finished piece faces -Y, which Unity's default FBX import reads as +Z (Unity (x, y, z) = (-x, z, -y)).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from PIL import Image, ImageDraw

from . import camp_craft, camp_leaf, camp_maps, camp_stone, progress_line
from .craft_shapes import merge, rot
from .creature_build import (activate, apply_modifier, camera, duplicate, join, render, reset, studio, triangles, unity_bounds, verts_of)
from .uv_charts import separate_charts, shared_texels

KIT, STONE, LEAF = "camp_kit", "camp_stone", "camp_leaf"
WALL = "stone_wall"  # has an atlas of its own: its 13 m2 would starve the furniture
WALL_FACES = {"LOD0": (410, 80, 90), "LOD1": (150, 26, 34)}  # triangles of a long side, an end and the top
# Share of the kit's texel density a piece gets; long hedges and hidden undersides need less than what players stand next to.
DENSITY = {"thorn_fence": 0.62, "big_chest": 0.9, "alarm_bell": 0.85, "straw_nest": 0.95, "clear_lantern": 1.1, "lantern": 1.1,
           "signpost": 0.95, "wood_chair": 1.1, "flower_pot": 1.05, "work_axe": 1.35, "work_pick": 1.35, "work_hammer": 1.35, "carry_log": 1.15, "door_leaf": 0.9}
GLOW_DENSITY = 0.8
# LOD1 share of the triangles; pieces under LOD_FROM stay single.
LOD1, LOD_FROM = 0.42, 700
# Rounding of modelled edges in the normal map, and how far worn edges reach (m).
BEVEL, WEAR = 0.005, 0.011


# ---------------------------------------------------------------- geometry

def seen(verts: np.ndarray, faces: np.ndarray, rays: int = 220) -> np.ndarray:
    """Which triangles a player can see at all: from some point on them a ray leaves the piece without going underground."""
    tree = BVHTree.FromPolygons([Vector(v) for v in verts], faces.tolist(), epsilon=0.0)
    a, b, c = (verts[faces[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    k = np.arange(rays) + 0.5
    z, turn = 1 - 2 * k / rays, np.pi * (1 + 5 ** 0.5) * k
    ways = np.stack([np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z], axis=1)
    ways = ways[ways[:, 2] > -0.12]
    corners = np.array([(1, 1, 1), (4, 1, 1), (1, 4, 1), (1, 1, 4), (3, 3, 0.4), (0.4, 3, 3), (3, 0.4, 3)], dtype=float)
    corners /= corners.sum(axis=1, keepdims=True)
    out = np.zeros(len(faces), dtype=bool)
    for i in range(len(faces)):
        facing = ways[ways @ normal[i] > 0.02]
        facing = facing[np.argsort(-(facing @ (normal[i] + (0, 0, 0.6))))]  # the likely way out first
        for u, v, w in corners:
            start = a[i] * u + b[i] * v + c[i] * w + normal[i] * 0.0008
            if start[2] < 0:
                continue
            if any(tree.ray_cast(Vector(start), Vector(way))[0] is None for way in facing):
                out[i] = True
                break
    return out


def layer_of(part) -> str:
    """The game switches glow and berries off on their own."""
    return "leaves" if part.role == "Sprig" else "glow" if part.role in camp_maps.GLOW else "berries" if part.name == "Berries" else "body"


def part_objects(name: str, seed: int, rows, mats) -> dict[str, bpy.types.Object]:
    """Body and glow meshes of one piece with the tile UVs in ``Role`` and one material per role."""
    parts = [p for p in camp_craft.build(name, seed, rows) if p.role != "Sprig"]
    everything = merge(name, parts)
    visible = np.split(seen(everything.verts, everything.faces), np.cumsum([len(p.faces) for p in parts])[:-1])
    parts = [replace(p, faces=p.faces[v]) for p, v in zip(parts, visible) if v.any()]
    out = {}
    for layer in ("body", "glow", "berries"):
        chosen = [p for p in parts if layer_of(p) == layer]
        if not chosen:
            continue
        roles = list(dict.fromkeys(p.role for p in chosen))
        whole = merge(name, chosen).turned(rot("z", 180))
        me = bpy.data.meshes.new(f"{name}_{layer}")
        me.from_pydata(whole.verts.tolist(), [], whole.faces.tolist())
        uv = me.uv_layers.new(name="Role")
        uv.data.foreach_set("uv", whole.uv[whole.faces.reshape(-1)].astype("f4").ravel())
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
        me.polygons.foreach_set("material_index", np.concatenate([np.full(len(p.faces), roles.index(p.role), dtype=np.int32) for p in chosen]))
        for role in roles:
            me.materials.append(mats[role])
        me.normals_split_custom_set_from_vertices(whole.normals.tolist())
        me.update()
        obj = bpy.data.objects.new(f"{name}_{layer}", me)
        bpy.context.scene.collection.objects.link(obj)
        out[layer] = obj
    return out


def leaf_objects(name: str, seed: int, rows, mat) -> list[bpy.types.Object]:
    """The leaf cards of a piece, near and far. They have their own cut-out atlas, so nothing is baked."""
    cards = [p for p in camp_craft.build(name, seed, rows) if p.role == "Sprig"]
    out = []
    for label, chosen in (("leaves", cards), ("leaves_LOD1", camp_leaf.thinned(cards))) if cards else ():
        whole = camp_leaf.whole(chosen).turned(rot("z", 180))
        me = bpy.data.meshes.new(f"SM_{name}_{label}")
        me.from_pydata(whole.verts.tolist(), [], whole.faces.tolist())
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", whole.uv[whole.faces.reshape(-1)].astype("f4").ravel())
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
        me.normals_split_custom_set_from_vertices(whole.normals.tolist())
        me.materials.append(mat)
        obj = bpy.data.objects.new(me.name, me)
        bpy.context.scene.collection.objects.link(obj)
        out.append(obj)
    return out


def lay_out(objects: dict[str, dict[str, bpy.types.Object]], size: int) -> None:
    """One atlas layout over every mesh of the kit, texel density shared by surface area and ``DENSITY``."""
    flat = [(name, layer, obj) for name, layers in objects.items() for layer, obj in layers.items()]
    for _, _, obj in flat:
        obj.data.uv_layers.new(name="Atlas")
        obj.data.uv_layers.active = obj.data.uv_layers["Atlas"]
        obj.data.uv_layers["Atlas"].active_render = True
        activate(obj)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.0, area_weight=0.0)
        bpy.ops.object.mode_set(mode="OBJECT")
        separate_charts(obj)
    activate(flat[0][2], *[o for _, _, o in flat[1:]])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode="OBJECT")
    for name, layer, obj in flat:
        weight = DENSITY.get(name, 1.0) * (GLOW_DENSITY if layer == "glow" else 1.0)
        uv = atlas_uv(obj)
        obj.data.uv_layers["Atlas"].data.foreach_set("uv", (uv * weight).astype("f4").ravel())
    activate(flat[0][2], *[o for _, _, o in flat[1:]])
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    # The packer now and then drops an island onto another inside a concave outline. Convex outlines are safe but looser.
    # A few dozen texels where a sliver folds over its neighbour stay whatever the packing.
    for shape, margin in (("CONCAVE", 2.0), ("CONVEX", 2.0), ("CONVEX", 2.5), ("CONVEX", 3.0)):
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.uv.pack_islands(rotate=True, rotate_method="CARDINAL", margin_method="ADD", margin=margin / size, shape_method=shape)
        bpy.ops.object.mode_set(mode="OBJECT")
        if shared_texels(np.concatenate([atlas_triangles(obj) for _, _, obj in flat]), size) <= size * size // 250_000:
            break


def atlas_uv(obj) -> np.ndarray:
    uv = np.empty(len(obj.data.loops) * 2, dtype=np.float32)
    obj.data.uv_layers["Atlas"].data.foreach_get("uv", uv)
    return uv.reshape(-1, 2)


def atlas_triangles(obj) -> np.ndarray:
    me = obj.data
    me.calc_loop_triangles()
    loops = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("loops", loops)
    return atlas_uv(obj)[loops].reshape(-1, 3, 2).astype(float)


def texel_density(obj, size: int) -> float:
    """Pixels per metre of the atlas on this mesh."""
    a, b, c = atlas_triangles(obj).transpose(1, 0, 2)
    me = obj.data
    area = np.empty(len(me.loop_triangles), dtype=np.float32)
    me.loop_triangles.foreach_get("area", area)
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    return float(np.sqrt(np.abs(cross).sum() / 2 / max(area.sum(), 1e-9)) * size)


# ---------------------------------------------------------------- baking

def image_of(name: str, data: np.ndarray, colour: bool) -> bpy.types.Image:
    data = data if data.ndim == 3 else np.repeat(data[..., None], 3, axis=2)
    rows, columns = data.shape[:2]
    image = bpy.data.images.new(name, columns, rows, alpha=False, float_buffer=False)
    image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    rgba = np.ones((rows, columns, 4), dtype=np.float32)
    rgba[..., :3] = data[::-1]
    image.pixels.foreach_set(rgba.ravel())
    image.pack()
    return image


def role_material(role: str, maps: camp_maps.Maps) -> bpy.types.Material:
    """Emission of colour, roughness or metal, and a BSDF whose normal carries the tile's relief on rounded edges."""
    mat = bpy.data.materials.new(role)
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    new = lambda kind, **values: _node(nodes, kind, values)
    out = new("ShaderNodeOutputMaterial")
    out.name = "Out"
    uv = new("ShaderNodeUVMap")
    uv.uv_map = "Role"

    def texture(key, colour):
        tex = new("ShaderNodeTexImage")
        tex.image = image_of(f"{role}_{key}", getattr(maps, key), colour)
        links.new(uv.outputs["UV"], tex.inputs["Vector"])
        return tex.outputs["Color"]

    def math_node(op, a, b=None, clamp=False):
        node = new("ShaderNodeMath")
        node.operation, node.use_clamp = op, clamp
        for slot, value in zip(node.inputs, (a, b)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                slot.default_value = value
            else:
                links.new(value, slot)
        return node.outputs["Value"]

    def mix(factor, a, b, blend="MIX"):
        node = new("ShaderNodeMix")
        node.data_type, node.blend_type = "RGBA", blend
        for key, value in ((0, factor), (6, a), (7, b)):
            if isinstance(value, (int, float)):
                node.inputs[key].default_value = value
            elif isinstance(value, tuple):
                node.inputs[key].default_value = value
            else:
                links.new(value, node.inputs[key])
        return node.outputs[2]

    glow, metal = role in camp_maps.GLOW, camp_maps.ROLES.get(role, ("", 0, 0))[2] > 0.5
    base = texture("base", True)
    geometry = new("ShaderNodeNewGeometry")
    # Broad stains and sun-bleached patches in object space hide the tile's repeat and set neighbours apart.
    coords = new("ShaderNodeTexCoord")
    stain = new("ShaderNodeTexNoise")
    stain.inputs["Scale"].default_value, stain.inputs["Detail"].default_value = 3.2, 5.0
    links.new(coords.outputs["Object"], stain.inputs["Vector"])
    tone = math_node("ADD", math_node("MULTIPLY", stain.outputs["Fac"], 0.0 if glow else 0.42), 1.0 if glow else 0.79)
    color = mix(1.0, base, _grey(nodes, links, tone), "MULTIPLY")
    if not glow:
        occlusion = new("ShaderNodeAmbientOcclusion")
        occlusion.samples, occlusion.inputs["Distance"].default_value = 12, 0.16
        grime = math_node("ADD", math_node("MULTIPLY", math_node("POWER", occlusion.outputs["AO"], 1.4), 0.5), 0.5)
        color = mix(1.0, color, _grey(nodes, links, grime), "MULTIPLY")
        if role not in ("Foliage", "Shade", "Berry", "Petal", "Moss", "Earth", "Rug", "Straw"):
            # Worn edges: where a wide bevel turns away from the surface, broken up by fine noise.
            wide = new("ShaderNodeBevel")
            wide.samples, wide.inputs["Radius"].default_value = 8, WEAR
            turn = new("ShaderNodeVectorMath")
            turn.operation = "DOT_PRODUCT"
            links.new(wide.outputs["Normal"], turn.inputs[0])
            links.new(geometry.outputs["Normal"], turn.inputs[1])
            chips = new("ShaderNodeTexNoise")
            chips.inputs["Scale"].default_value, chips.inputs["Detail"].default_value = 26.0, 6.0
            links.new(coords.outputs["Object"], chips.inputs["Vector"])
            edge = math_node("MULTIPLY", math_node("SUBTRACT", 1.0, turn.outputs["Value"]), 7.0, True)
            worn = math_node("MULTIPLY", edge, math_node("MULTIPLY", math_node("SUBTRACT", chips.outputs["Fac"], 0.36), 3.2, True), True)
            amount = math_node("MULTIPLY", worn, 0.75 if metal else 0.5)
            lift = 1.9 if metal else 1.55
            color = mix(amount, color, mix(1.0, color, (lift, lift * 0.985, lift * 0.95, 1.0), "MULTIPLY"))
    emit = new("ShaderNodeEmission")
    emit.name = "Emit"
    links.new(color, emit.inputs["Color"])
    data = new("ShaderNodeCombineColor")
    links.new(texture("rough", False), data.inputs["Red"])
    links.new(texture("metal", False), data.inputs["Green"])
    pack = new("ShaderNodeEmission")
    pack.name = "Pack"
    links.new(data.outputs["Color"], pack.inputs["Color"])
    relief = new("ShaderNodeNormalMap")
    relief.uv_map = "Role"
    links.new(texture("normal", False), relief.inputs["Color"])
    bsdf = new("ShaderNodeBsdfPrincipled")
    bsdf.name = "Surface"
    if role in ("Foliage", "Shade", "Berry", "Petal", "Rug", "Straw", "Flame", "Firefly"):
        links.new(relief.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        soft = new("ShaderNodeBevel")
        soft.samples, soft.inputs["Radius"].default_value = 8, BEVEL
        links.new(relief.outputs["Normal"], soft.inputs["Normal"])
        links.new(soft.outputs["Normal"], bsdf.inputs["Normal"])
    target = new("ShaderNodeTexImage")
    target.name = "Target"
    return mat


def _node(nodes, kind, values):
    node = nodes.new(kind)
    for key, value in values.items():
        setattr(node, key, value)
    return node


def _grey(nodes, links, value):
    node = nodes.new("ShaderNodeCombineColor")
    for channel in ("Red", "Green", "Blue"):
        links.new(value, node.inputs[channel])
    return node.outputs["Color"]


def bake_atlas(objects: dict, mats: dict, size: int) -> dict[str, np.ndarray]:
    """Colour, normal, roughness-metal and occlusion of the whole kit; one piece at a time so pieces do not shade each other."""
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, -0.002))
    ground = bpy.context.view_layer.objects.active
    everything = [obj for layers in objects.values() for obj in layers.values()]
    images = {}
    passes = (("color", "EMIT", "Emit", True, 24), ("normal", "NORMAL", "Surface", False, 24),
              ("pack", "EMIT", "Pack", False, 1), ("ao", "AO", "Surface", False, 128))
    for key, kind, source, colour, samples in passes:
        image = bpy.data.images.new(f"atlas_{key}", size, size, alpha=False, float_buffer=False)
        image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        for mat in mats.values():
            nt = mat.node_tree
            nt.links.new(nt.nodes[source].outputs[0], nt.nodes["Out"].inputs["Surface"])
            nt.nodes["Target"].image = image
            nt.nodes.active = nt.nodes["Target"]
        scene.cycles.samples = samples
        scene.world.light_settings.distance = 0.45
        for name, layers in objects.items():
            for obj in everything:
                obj.hide_render = obj not in layers.values()
            for layer, obj in layers.items():
                # Flames and panes light their surroundings; they must not darken the logs or the frame.
                for other in layers.values():
                    other.visible_diffuse = other is obj or other is layers.get("body")
                activate(obj)
                # No margin here: a later piece's margin would run over its neighbours' islands. write_atlas widens them all.
                common = dict(margin=0, use_clear=False, use_selected_to_active=False)
                if kind == "NORMAL":
                    bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", uv_layer="Atlas", **common)
                else:
                    bpy.ops.object.bake(type=kind, uv_layer="Atlas", **common)
        px = np.empty(size * size * 4, dtype=np.float32)
        image.pixels.foreach_get(px)
        images[key] = px.reshape(size, size, 4)[::-1, :, :3].copy()
        print(progress_line(0, 0, f"{key} 굽기"), flush=True)
    bpy.data.objects.remove(ground, do_unlink=True)
    for obj in everything:
        obj.hide_render = False
    return images


def write_atlas(images: dict[str, np.ndarray], used: np.ndarray, folder: Path) -> dict[str, str]:
    """The game's map contract: basecolor, normal (OpenGL), metallicsmoothness (R metal, G occlusion, A smoothness)."""
    save = lambda name, data: Image.fromarray((np.clip(data, 0, 1) * 255 + 0.5).astype(np.uint8)).save(folder / name)
    files = {key: f"T_{KIT}_{key}.png" for key in ("basecolor", "normal", "metallicsmoothness")}
    # Every free texel repeats the nearest island, so mips never pull in a foreign colour.
    from scipy.ndimage import distance_transform_edt
    near = tuple(distance_transform_edt(~used, return_distances=False, return_indices=True))
    rough, metal = images["pack"][..., 0], images["pack"][..., 1]
    save(files["basecolor"], images["color"][near])
    save(files["normal"], images["normal"][near])
    save(files["metallicsmoothness"], np.dstack([metal, images["ao"][..., 0], 0 * metal, 1 - rough])[near])
    return files


def covered(images) -> np.ndarray:
    return images["pack"].sum(axis=2) > 0


# ---------------------------------------------------------------- game meshes

def game_material(name: str, folder: Path, files: dict[str, str], glow: bool = False) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    def texture(key, colour):
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(folder / files[key]), check_existing=True)
        node.image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        node.image.alpha_mode = "CHANNEL_PACKED"
        return node
    base = texture("basecolor", True)
    nt.links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(texture("normal", False).outputs["Color"], bump.inputs["Color"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    pack = texture("metallicsmoothness", False)
    split = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(pack.outputs["Color"], split.inputs["Color"])
    nt.links.new(split.outputs["Red"], bsdf.inputs["Metallic"])
    invert = nt.nodes.new("ShaderNodeMath")
    invert.operation, invert.inputs[0].default_value = "SUBTRACT", 1.0
    nt.links.new(pack.outputs["Alpha"], invert.inputs[1])
    nt.links.new(invert.outputs[0], bsdf.inputs["Roughness"])
    if glow:
        nt.links.new(base.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.6
    return mat


def leaf_material(folder: Path, files: dict[str, str]) -> bpy.types.Material:
    """Cut-out, seen from both sides."""
    mat = bpy.data.materials.new(f"M_{LEAF}")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    base, bump, slope = nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeNormalMap")
    base.image = bpy.data.images.load(str(folder / files["basecolor"]), check_existing=True)
    bump.image = bpy.data.images.load(str(folder / files["normal"]), check_existing=True)
    bump.image.colorspace_settings.name = "Non-Color"
    cut = nt.nodes.new("ShaderNodeMath")
    cut.operation, cut.inputs[1].default_value = "GREATER_THAN", 0.4
    nt.links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(base.outputs["Alpha"], cut.inputs[0])
    nt.links.new(cut.outputs[0], bsdf.inputs["Alpha"])
    nt.links.new(bump.outputs["Color"], slope.inputs["Color"])
    nt.links.new(slope.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = 0.62
    return mat


def hide_backs(mat) -> None:
    """Draw back faces clear, as the game does, so a face turned the wrong way shows as a hole in the previews."""
    nt = mat.node_tree
    out = nt.nodes.get("Material Output")
    mix, clear, side = (nt.nodes.new(k) for k in ("ShaderNodeMixShader", "ShaderNodeBsdfTransparent", "ShaderNodeNewGeometry"))
    nt.links.new(side.outputs["Backfacing"], mix.inputs[0])
    nt.links.new(nt.nodes.get("Principled BSDF").outputs[0], mix.inputs[1])
    nt.links.new(clear.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])


def stone_wall(parts: dict[str, camp_stone.Field], mat) -> list[bpy.types.Object]:
    """LOD0 and LOD1 of the wall: every face thinned on its own, then given back its flat normals."""
    out = []
    for lod, budget in WALL_FACES.items():
        made, normals = [], []
        for k, (points, uv, facing) in enumerate(camp_stone.sheets(parts)):
            rows, columns = points.shape[:2]
            index = np.arange(rows * columns).reshape(rows, columns)
            a, b, c, d = index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()
            faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
            flat = points.reshape(-1, 3)
            cross = np.cross(flat[faces[:, 1]] - flat[faces[:, 0]], flat[faces[:, 2]] - flat[faces[:, 0]]).sum(axis=0)
            if cross @ facing < 0:
                faces = faces[:, ::-1]
            me = bpy.data.meshes.new(f"wall{k}")
            me.from_pydata(flat.tolist(), [], faces.tolist())
            me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.reshape(-1, 2)[faces.reshape(-1)].astype("f4").ravel())
            obj = bpy.data.objects.new(me.name, me)
            bpy.context.scene.collection.objects.link(obj)
            mod = obj.modifiers.new("decimate", "DECIMATE")
            mod.ratio = budget[0 if k < 2 else 1 if k < 4 else 2] / len(faces)
            apply_modifier(obj, mod)
            loops = np.empty(len(obj.data.loops), dtype=np.int32)
            obj.data.loops.foreach_get("vertex_index", loops)
            normals.append(camp_stone.smooth_normals(verts_of(obj)[loops], facing))
            made.append(obj)
        normals = np.concatenate(normals)
        whole = join(made, f"SM_{WALL}_{lod}")
        whole.data.polygons.foreach_set("use_smooth", np.ones(len(whole.data.polygons), dtype=bool))
        whole.data.normals_split_custom_set(normals.tolist())
        whole.data.transform(Matrix.Rotation(math.pi, 4, "Z"))  # the piece faces -Y
        whole.data.materials.clear()
        whole.data.materials.append(mat)
        out.append(whole)
    return out


def finish(name: str, layers: dict, mats: dict) -> list[bpy.types.Object]:
    """Drop the baking UVs and roles, add LOD1, name the meshes for the game."""
    out = []
    for layer, obj in layers.items():
        me = obj.data
        me.uv_layers.remove(me.uv_layers["Role"])
        me.uv_layers["Atlas"].name = "UVMap"
        me.materials.clear()
        me.materials.append(mats["glow" if layer == "glow" else "body"])
        me.polygons.foreach_set("material_index", np.zeros(len(me.polygons), dtype=np.int32))
        obj.name = me.name = f"SM_{name}_LOD0" if layer == "body" else f"SM_{name}_{layer}"
        out.append(obj)
        if layer == "body" and triangles(obj) >= LOD_FROM:
            low = duplicate(obj, f"SM_{name}_LOD1")
            mod = low.modifiers.new("decimate", "DECIMATE")
            mod.ratio, mod.delimit = LOD1, {"UV"}
            apply_modifier(low, mod)
            out.append(low)
    return out


def gpu_vertices(obj) -> int:
    """Vertices a GPU sees: position, normal and UV splits."""
    me = obj.data
    vert = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", vert)
    normal = np.empty(len(me.loops) * 3, dtype=np.float32)
    me.corner_normals.foreach_get("vector", normal)
    uv = np.empty(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    table = np.column_stack([verts_of(obj)[vert].round(5), normal.reshape(-1, 3).round(2), uv.reshape(-1, 2).round(5)])
    return len(np.unique(table, axis=0))


def export(objects, folder: Path, name: str) -> dict:
    activate(objects[0], *objects[1:])
    stem = f"SM_{name}"
    before = unity_bounds(objects)
    count = sum(triangles(o) for o in objects)
    bpy.ops.export_scene.fbx(filepath=str(folder / f"{stem}.fbx"), use_selection=True, object_types={"MESH"}, add_leaf_bones=False,
                             axis_forward="-Z", axis_up="Y", apply_unit_scale=True, apply_scale_options="FBX_SCALE_UNITS",
                             bake_space_transform=True, mesh_smooth_type="FACE", use_tspace=True, bake_anim=False)
    shown = [o for o in objects if not o.name.endswith("LOD1")]
    activate(shown[0], *shown[1:])
    bpy.ops.export_scene.gltf(filepath=str(folder / f"{stem}.glb"), export_format="GLB", use_selection=True, export_yup=True)
    # Read the FBX back and compare what the game will get.
    known = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(folder / f"{stem}.fbx"), use_anim=False)
    back = [o for o in bpy.data.objects if o not in known]
    problems = []
    if sum(triangles(o) for o in back if o.type == "MESH") != count:
        problems.append("FBX triangle count changed")
    bpy.context.view_layer.update()
    after = unity_bounds(back)
    if max(abs(a - b) for key in ("min", "max") for a, b in zip(before[key], after[key])) > 0.002:
        problems.append("FBX bounds changed")
    for o in back:
        bpy.data.objects.remove(o, do_unlink=True)
    return {"boundsUnity": before, "exportProblems": problems, "files": {"fbx": f"{stem}.fbx", "glb": f"{stem}.glb"}}


def preview(objects, path: Path, size: int = 640) -> None:
    """Front three-quarter view of LOD0 on a pale ground."""
    scene = bpy.context.scene
    studio(scene)
    pts = np.concatenate([verts_of(o) for o in objects])
    low, high = pts.min(axis=0), pts.max(axis=0)
    middle, span = (low + high) / 2, float(np.linalg.norm(high - low))
    cam = camera(scene, middle, span * 1.62, -32, 20, 50)
    render(scene, path, size, size)
    bpy.data.objects.remove(cam, do_unlink=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pieces", required=True)
    parser.add_argument("--planks", type=Path, required=True)
    parser.add_argument("--timber", type=Path, required=True)
    parser.add_argument("--rock", type=Path, required=True)
    parser.add_argument("--atlas", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1225)
    args = parser.parse_args(argv)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    names = args.pieces.split(",")
    steps = 6 + len(names)
    print(progress_line(0, steps, "재질 원본 준비"), flush=True)
    maps, rows = camp_maps.make_all(args.planks, args.timber, args.rock)
    reset()
    report = {"pieces": {}, "atlases": {},
              "unityAxes": "Unity default import (Bake Axis Conversion off): Unity (x, y, z) = Blender (-x, z, -y); faces +Z; pivot at the ground centre"}
    finished, density, game = {}, {}, []
    furniture = [name for name in names if name != WALL]
    if furniture:
        mats = {role: role_material(role, m) for role, m in maps.items()}
        print(progress_line(1, steps, "형상 만들기"), flush=True)
        objects = {name: part_objects(name, args.seed, rows, mats) for name in furniture}
        print(progress_line(2, steps, "아틀라스 배치"), flush=True)
        lay_out(objects, args.atlas)
        density = {name: round(texel_density(layers["body"], args.atlas)) for name, layers in objects.items()}
        images = bake_atlas(objects, mats, args.atlas)
        used = covered(images)
        files = write_atlas(images, used, out)
        report["atlases"][KIT] = {"size": args.atlas, "files": files, "coverage": round(float(used.mean()), 4)}
        print(progress_line(4, steps, "게임용 메시"), flush=True)
        game = [game_material(f"M_{KIT}", out, files), game_material(f"M_{KIT}_glow", out, files, True)]
        finished = {name: finish(name, layers, dict(zip(("body", "glow"), game))) for name, layers in objects.items()}
        if any(p.role == "Sprig" for name in furniture for p in camp_craft.build(name, args.seed, rows)):
            files = {key: f"T_{LEAF}_{key}.png" for key in ("basecolor", "normal")}
            for key, data in camp_leaf.atlas(maps["Foliage"], args.seed).items():
                Image.fromarray((np.clip(data, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out / files[key])
            report["atlases"][LEAF] = {"size": camp_leaf.SIZE, "files": files}
            leaves = leaf_material(out, files)
            for name in furniture:
                finished[name] += leaf_objects(name, args.seed, rows, leaves)
    if WALL in names:
        print(progress_line(5, steps, "돌벽"), flush=True)
        stones = camp_stone.fields(maps["Rock"], camp_stone.scan_relief(args.rock, 2048), args.seed)
        files = {}
        for key, data in camp_stone.atlas(stones).items():
            files[key] = f"T_{STONE}_{key}.png"
            Image.fromarray((np.clip(data, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out / files[key])
        report["atlases"][STONE] = {"size": camp_stone.SIZE, "files": files}
        game.append(game_material(f"M_{STONE}", out, files))
        finished[WALL] = stone_wall(stones, game[-1])
        density[WALL] = round(camp_stone.SIZE / camp_stone.LENGTH)
    finished = {name: finished[name] for name in names}
    for name, made in finished.items():
        stats = export(made, out, name)
        shown = [o for o in made if not o.name.endswith("LOD1")]
        stats["files"]["preview"] = f"preview_{name}.png"
        stats["meshes"] = {o.name: {"triangles": triangles(o), "gpuVertices": gpu_vertices(o)} for o in made}
        stats["triangles"] = sum(triangles(o) for o in shown)
        stats["texelsPerMeter"] = density[name]
        stats["atlases"] = [STONE] if name == WALL else [KIT] + [LEAF] * any("leaves" in o.name for o in made)
        report["pieces"][name] = stats
        for o in made:
            o.hide_render = True
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "camp.blend"), copy=True, compress=True)
    for mat in game:
        hide_backs(mat)
    for i, (name, made) in enumerate(finished.items()):
        shown = [o for o in made if not o.name.endswith("LOD1")]
        for o in shown:
            o.hide_render = False
        preview(shown, out / f"preview_{name}.png")
        for o in shown:
            o.hide_render = True
        print(progress_line(6 + i, steps, f"{name} {report['pieces'][name]['triangles']}면"), flush=True)
    tile = 480
    columns = min(5, len(names))
    board = Image.new("RGB", (columns * tile, math.ceil(len(names) / columns) * tile), (32, 35, 40))
    for i, name in enumerate(names):
        picture = Image.open(out / f"preview_{name}.png").convert("RGB").resize((tile, tile), Image.LANCZOS)
        ImageDraw.Draw(picture).text((12, 10), f"{name}  {report['pieces'][name]['triangles']}", fill=(20, 24, 30))
        board.paste(picture, (i % columns * tile, i // columns * tile))
    board.save(out / "review.png")
    report["review"] = "review.png"
    (out / "camp.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(progress_line(steps, steps, "완료"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
