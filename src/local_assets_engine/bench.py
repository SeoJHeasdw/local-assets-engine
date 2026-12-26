"""Stage time and peak memory across finished jobs.

These numbers are the evidence for hardware decisions: what the current Mac
handles comfortably, and where memory or time runs out.
"""

from __future__ import annotations

import hashlib
import statistics
import json
import re
from typing import Any

from .jobs import JobStore
from .recipes import DIAGNOSTIC_RECIPES


def variant(job: dict[str, Any], stage: dict[str, Any]) -> str:
    params = job["params"]
    if stage["name"] == "generate":
        # 모델을 빼면 모델을 바꾼 전후 기록이 한 줄에 섞여 중앙값이 뜻을 잃는다.
        model = params.get("imageModel") or "?"
        return f"{model} · {params.get('width')}x{params.get('height')} ×{params.get('count')}"
    if stage["name"] == "mesh":
        return f"{params.get('pipelineType')} · tex {params.get('textureSize')}"
    if stage["name"] == "post":
        return f"faces {params.get('targetFaces')}"
    if stage["name"] == "cutout" and (background := params.get("backgroundRemovalConfig")):
        return f"{background.get('repo')} @{str(background.get('revision') or '?')[:8]}"
    if stage["name"] in ("video-encode", "video", "video-decode"):
        model = params.get("videoModelConfig") or {}
        # 증류판은 원본 스냅샷에 DiT만 바꿔 끼우므로 DiT 커밋이 실행 조건을 가른다.
        revision = (model.get("transformer") or model).get("revision")
        return (f"{params.get('videoModel', '?')} @{str(revision or '?')[:8]} · "
                f"{params.get('width')}x{params.get('height')} · {params.get('frames')}f · "
                f"{params.get('steps')} steps · CFG {params.get('guidance')} · "
                f"{'t2v' if params.get('concept') is False else 'i2v'}")
    name = stage["name"]
    if name in ("surface", "lod", "texture-master", "texture-game", "post-master", "post-game",
                "optimize-master", "optimize-game", "inspect"):
        game = name.endswith("-game") or name == "lod"
        faces = params.get("gameFaces" if game else "targetFaces")
        texture = params.get("gameTextureSize" if game else "textureSize")
        return f"{params.get('pipelineType')} · faces {faces} · tex {texture} · size {params.get('sizeMeters')}"
    if stage["name"] == "previz":
        # 렌더러 선택이 프리비즈 비용을 가른다. 섞으면 비교할 수 없다.
        shots = len(params.get("shots") or [])
        label = f"{params.get('renderer')} · {params.get('width')}x{params.get('height')} · 샷 {shots}"
        if params.get("fps") is not None:
            duration = sum(float(shot.get("seconds") or 0) for shot in params.get("shots", []))
            label += f" · {duration:g}s · {params['fps']}fps · samples {params.get('samples')}"
        return label
    return ""


def execution_conditions(job: dict[str, Any], stage: dict[str, Any]) -> str:
    """Keep different execution snapshots apart even when display labels match."""
    params = job.get("params") or {}
    name = stage["name"]
    common = ("pipelineType", "meshModelConfig", "textureSize", "targetFaces", "gameFaces",
              "gameTextureSize", "sizeMeters", "processingVersion")
    if name == "generate":
        keys = ("imageModel", "imageModelConfig", "width", "height", "count")
    elif name in ("video-encode", "video", "video-decode"):
        keys = ("videoModel", "videoModelConfig", "width", "height", "frames", "fps", "steps", "guidance", "concept")
    elif name == "previz":
        keys = ("renderer", "width", "height", "fps", "samples", "shots", "assets", "clay", "aux", "animatic")
    elif name == "cutout":
        keys = ("backgroundRemovalConfig",)
    elif name in ("mesh", "post", "surface", "lod", "texture-master", "texture-game", "post-master", "post-game",
                  "optimize-master", "optimize-game", "inspect"):
        keys = common
    else:
        keys = ()
    values = {key: params.get(key) for key in keys}
    for key, value in list(values.items()):
        if isinstance(value, dict) and key.endswith("Config"):
            values[key] = {k: v for k, v in value.items() if k not in ("label", "hint", "license")}
    return json.dumps([job.get("recipe"), values], sort_keys=True, ensure_ascii=False)


_MISSING = object()
_HEX = re.compile(r"[0-9a-f]{12,}")
# 같은 라벨의 줄마다 보여 줄 차이의 개수
DIFFERENCES_SHOWN = 3


def _differing(values: list[Any], path: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Paths where these condition values disagree, as deep as all of them are objects."""
    if all(isinstance(value, dict) for value in values):
        keys = sorted(set().union(*values))
        return [found for key in keys for found in _differing([value.get(key, _MISSING) for value in values],
                                                             (*path, key))]
    return [] if all(value == values[0] for value in values[1:]) else [path]


def _short(value: Any) -> str:
    if value is None or value is _MISSING:
        return "없음"
    if isinstance(value, bool):
        return "켬" if value else "끔"
    if isinstance(value, str):
        return value[:8] if _HEX.fullmatch(value) else (value if len(value) <= 24 else value[:23] + "…")
    if isinstance(value, (int, float)):
        return f"{value:g}"
    digest = hashlib.sha1(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:4]
    return f"{len(value)}개 #{digest}" if isinstance(value, list) else f"#{digest}"


def _at(value: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        value = value.get(key, _MISSING) if isinstance(value, dict) else _MISSING
    return value


def differences(conditions: list[str]) -> list[str]:
    """For rows that share a stage and label, what sets each one apart (recipe, model snapshot, ...)."""
    values = [{"recipe": recipe, **(params or {})} for recipe, params in map(json.loads, conditions)]
    paths = sorted(_differing(values), key=lambda path: path != ("recipe",))
    notes = []
    for value, condition in zip(values, conditions):
        parts = [_short(_at(value, path)) if path == ("recipe",) else f"{'.'.join(path)} {_short(_at(value, path))}"
                 for path in paths[:DIFFERENCES_SHOWN]]
        if len(paths) > DIFFERENCES_SHOWN:
            parts.append(f"외 {len(paths) - DIFFERENCES_SHOWN}")
        notes.append(" · ".join(parts) or f"조건 #{hashlib.sha1(condition.encode()).hexdigest()[:4]}")
    return notes


def bench_rows(store: JobStore, limit: int = 10_000) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for job in store.list(limit=limit):
        # 점검 작업은 모델을 올리지 않는다. 장비 판단의 근거에 섞지 않는다.
        if job["recipe"] in DIAGNOSTIC_RECIPES:
            continue
        for stage in job["stages"]:
            if stage.get("state") == "done" and stage.get("seconds"):
                groups.setdefault((stage["name"], variant(job, stage), execution_conditions(job, stage)), []).append(stage)
    # 같은 단계·라벨이 실행 조건으로 갈린 줄에는 무엇이 다른지 붙인다.
    shared: dict[tuple[str, str], list[str]] = {}
    for name, label, conditions in sorted(groups):
        shared.setdefault((name, label), []).append(conditions)
    notes = {(name, label, condition): note for (name, label), conditions in shared.items() if len(conditions) > 1
             for condition, note in zip(conditions, differences(conditions))}
    rows = []
    for (name, label, conditions), stages in sorted(groups.items()):
        seconds = [stage["seconds"] for stage in stages]
        peaks = [stage["peakMemoryBytes"] for stage in stages if stage.get("peakMemoryBytes")]
        # 기기 전체 메모리(단계 footprint와 겹치는 값). 기기 메모리 안에서 버텼는지는 이것으로 본다.
        systems = [stage["system"] for stage in stages if isinstance(stage.get("system"), dict)]
        swaps = [system["peakSwapBytes"] for system in systems if system.get("peakSwapBytes") is not None]
        free = [system["minFreePercent"] for system in systems if system.get("minFreePercent") is not None]
        # 열 압력이 높음 이상이던 표본 비율. 이 비율이 큰 줄의 시간은 감속된 칩의 시간일 수 있다.
        thermal = [system for system in systems if system.get("thermalSamples")]
        heavy = sum(system.get("heavyThermalSamples", 0) for system in thermal)
        samples = sum(system["thermalSamples"] for system in thermal)
        rows.append({
            "stage": name,
            "label": stages[-1].get("label", name),
            "variant": label,
            "differs": notes.get((name, label, conditions)),
            "runs": len(stages),
            "medianSeconds": round(statistics.median(seconds), 1),
            "maxSeconds": round(max(seconds), 1),
            "maxPeakMemoryBytes": max(peaks) if peaks else None,
            "maxPeakSwapBytes": max(swaps) if swaps else None,
            "minFreePercent": min(free) if free else None,
            "systemRuns": len(systems),
            "maxThermalPressure": max(system.get("peakThermalPressure", 0) for system in thermal) if thermal else None,
            "heavyThermalPercent": round(100 * heavy / samples) if samples else None,
            "thermalRuns": len(thermal),
        })
    return rows
