"""Cute creatures and a rigged player for maxmax: SDF clay shapes, baked maps, separate eye and glow slots."""
from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING, Any

from ..presets import PresetError
from .base import Recipe, int_param

if TYPE_CHECKING:
    from ..jobs import JobStore
    from ..runner import JobContext

PIECES = ("lumbo", "glimmer", "peeper", "thornling", "mossbun", "bramblehog", "nightling", "night_giant", "player")
# maxmax PERFORMANCE asset budget (LOD0 triangles). Findings only; nothing is rejected.
BUDGET = {"creature": (3000, 8000), "player": (10000, 15000)}
# Share of the surface whose baked normal faces into the mesh. The backs of the catchlights, sunk into the eyes, are
# up to 0.053% of a correct bake (2026-12-24); the player whose thighs turned black had 0.30%.
INWARD_NORMALS_WARN = 0.001


def prepare(params: dict[str, Any], presets: dict[str, Any], store: "JobStore") -> tuple[dict[str, Any], str]:
    pieces = params.get("pieces", list(PIECES))
    if not isinstance(pieces, list) or not pieces or any(p not in PIECES for p in pieces):
        raise PresetError(f"pieces는 {', '.join(PIECES)} 중에서 고릅니다.")
    return {"pieces": [p for p in PIECES if p in pieces],
            "seed": int_param(params, "seed", 2210, 0, 2**31 - 1)}, "maxmax 크리처 · 플레이어 키트"


def run(ctx: "JobContext") -> None:
    folder = ctx.dir / "creatures"
    with ctx.stage("creature-build", "형상·굽기·뼈대·내보내기·검수 렌더") as stage:
        stage.run([sys.executable, "-m", "local_assets_engine.tools.creature_build", "--output", folder,
                   "--pieces", ",".join(ctx.params["pieces"]), "--seed", str(ctx.params["seed"])])
    report = json.loads((folder / "creatures.json").read_text("utf-8"))
    for name in ctx.params["pieces"]:
        item = report["pieces"][name]
        piece = folder / name
        asset = ctx.add_asset(kind="mesh", role="final", file=piece / item["files"]["glb"],
                              preview=piece / item["files"]["preview"], meta={
                                  "variant": "creature-kit", "name": item["name"], "piece": name,
                                  "template": item["template"], "note": item["note"],
                                  "stats": {"lod0Triangles": item["lod0Triangles"], "lod1Triangles": item["lod1Triangles"],
                                            "texture": item["texture"], "boundsUnity": item["boundsUnity"],
                                            "inwardNormalShare": item["inwardNormalShare"]},
                                  "slots": item["slots"], "animations": item.get("animations", []),
                                  "files": {key: ctx.rel(piece / value) for key, value in item["files"].items()},
                                  "lineupFile": ctx.rel(folder / report["lineup"]),
                                  "silhouetteFile": ctx.rel(folder / report["silhouettes"]),
                                  "processingVersion": 1})
        low, high = BUDGET["player" if name == "player" else "creature"]
        if not low <= item["lod0Triangles"] <= high:
            ctx.add_finding(severity="warn", code="mesh.creature_triangles", where=name, asset_id=asset["id"],
                            params={"triangles": item["lod0Triangles"], "budget": [low, high]},
                            evidence=[piece / "piece.json"])
        if item["inwardNormalShare"] > INWARD_NORMALS_WARN:
            ctx.add_finding(severity="warn", code="mesh.inward_normals", where=name, asset_id=asset["id"],
                            params={"share": item["inwardNormalShare"]},
                            evidence=[piece / item["files"]["normal"], piece / "preview.png"])


CREATURE_KIT = Recipe("creature-kit", "maxmax 크리처 키트", prepare, run)
