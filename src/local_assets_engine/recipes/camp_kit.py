"""Camp furniture for maxmax: every piece on one baked atlas, glow and leaves on meshes of their own."""
from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING, Any

from ..materials import material_dir, missing, missing_files, scan_library
from ..presets import PresetError
from .base import Recipe, choice_param, int_param

if TYPE_CHECKING:
    from ..jobs import JobStore
    from ..runner import JobContext

PIECES = ("straw_nest", "big_chest", "campfire", "workbench", "wood_chair", "wood_table", "lantern", "clear_lantern",
          "glow_lantern", "alarm_bell", "thorn_fence", "flower_pot", "fiber_rug", "signpost", "berry_bush", "work_axe", "work_pick",
          "work_hammer", "carry_log", "door_leaf", "stone_wall")
ATLAS_SIZES = (1024, 2048, 4096)
ROCK = "rock_face_03"
# maxmax ART_AND_AI: furniture has 300-2,000 triangles. The margin covers glow and leaves. Findings only; nothing is rejected.
TRIANGLE_WARN = 2_000


def prepare(params: dict[str, Any], presets: dict[str, Any], store: "JobStore") -> tuple[dict[str, Any], str]:
    pieces = params.get("pieces", list(PIECES))
    if not isinstance(pieces, list) or not pieces or any(p not in PIECES for p in pieces):
        raise PresetError(f"pieces는 {', '.join(PIECES)} 중에서 고릅니다.")
    wood = presets["buildingKit"]["materials"]
    gone = missing(presets) + missing_files(scan_library(presets)[ROCK])
    if gone:
        raise PresetError("야영 키트 재질이 없습니다. `python -m local_assets_engine.materials fetch`로 받으세요 "
                          f"(없음: {', '.join(gone[:3])}).")
    return {"pieces": [p for p in PIECES if p in pieces],
            "seed": int_param(params, "seed", 1225, 0, 2**31 - 1),
            "atlasSize": choice_param(params, "atlasSize", 4096, ATLAS_SIZES),
            "materials": {"planks": str(material_dir(wood["planks"])), "timber": str(material_dir(wood["timber"])),
                          "rock": str(material_dir(scan_library(presets)[ROCK]))}}, "maxmax 야영 키트"


def run(ctx: "JobContext") -> None:
    p, folder = ctx.params, ctx.dir / "camp"
    with ctx.stage("camp-build", "형상·아틀라스 굽기·내보내기·검수 렌더") as stage:
        stage.run([sys.executable, "-m", "local_assets_engine.tools.camp_build", "--output", folder,
                   "--pieces", ",".join(p["pieces"]), "--seed", str(p["seed"]), "--atlas", str(p["atlasSize"]),
                   "--planks", p["materials"]["planks"], "--timber", p["materials"]["timber"], "--rock", p["materials"]["rock"]])
    report = json.loads((folder / "camp.json").read_text("utf-8"))
    for name in p["pieces"]:
        item = report["pieces"][name]
        asset = ctx.add_asset(kind="mesh", role="final", file=folder / item["files"]["glb"],
                              preview=folder / item["files"]["preview"], meta={
                                  "variant": "camp-kit", "name": name,
                                  "stats": {key: item[key] for key in ("triangles", "meshes", "boundsUnity", "texelsPerMeter")},
                                  "textures": [ctx.rel(folder / file) for atlas in item["atlases"] for file in report["atlases"][atlas]["files"].values()],
                                  "fbx": ctx.rel(folder / item["files"]["fbx"]),
                                  "manifest": ctx.rel(folder / "camp.json"),
                                  "reviewFile": ctx.rel(folder / report["review"]),
                                  "processingVersion": 1})
        if item["triangles"] > TRIANGLE_WARN:
            ctx.add_finding(severity="warn", code="mesh.camp_triangles", where=name, asset_id=asset["id"],
                            params={"triangles": item["triangles"], "budget": TRIANGLE_WARN}, evidence=[folder / "camp.json"])
        if item["exportProblems"]:
            ctx.add_finding(severity="fail", code="mesh.game_export_mismatch", where=name, asset_id=asset["id"],
                            params={"problems": item["exportProblems"]}, evidence=[folder / "camp.json"])


CAMP_KIT = Recipe("camp-kit", "maxmax 야영 키트", prepare, run)
