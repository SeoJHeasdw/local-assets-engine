"""Presets: prompt templates and defaults shared by the UI, CLI and recipes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .paths import PRESETS_PATH

KINDS = ("2d", "3d", "video")
STANDIN_SHAPES = ("box", "cylinder", "sphere")
STANDIN_AXES = ("x", "y", "z")
CAMERA_PARTS = ("shot", "angle", "move")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
# diffusers: Wan2.2 TI2V(workers/video_runner.py), ltx-2: Lightricks 공식 코드(workers/ltx_runner.py),
# minimax-h3: diffusers Modular 파이프라인(workers/h3_runner.py)
VIDEO_RUNTIMES = ("diffusers", "ltx-2", "minimax-h3")
LTX_FILE_ROLES = ("transformer", "textEncoder", "videoVae", "audioVae", "spatialUpsampler")


class PresetError(ValueError):
    """Invalid preset file or a request that no preset can satisfy."""


def _check_standin(standin: dict[str, Any]) -> None:
    standin_id = standin["id"]
    parts = standin.get("parts") or []
    try:
        size = [float(value) for value in standin["size"]]
        boxes = [([float(value) for value in part["at"]], [float(value) for value in part["size"]]) for part in parts]
    except (KeyError, TypeError, ValueError) as error:
        raise PresetError(f"{standin_id}: size와 부품의 at·size는 숫자 세 개여야 합니다.") from error
    if not parts or len(size) != 3 or any(len(at) != 3 or len(extent) != 3 for at, extent in boxes):
        raise PresetError(f"{standin_id}: size와 부품의 at·size는 숫자 세 개여야 합니다.")
    if min(size) <= 0 or any(min(extent) <= 0 for _, extent in boxes):
        raise PresetError(f"{standin_id}: 치수는 0보다 커야 합니다.")
    for part in parts:
        if part.get("shape") not in STANDIN_SHAPES or part.get("axis", "z") not in STANDIN_AXES:
            raise PresetError(f"{standin_id}: 부품 도형은 {STANDIN_SHAPES}, 축은 {STANDIN_AXES} 중 하나여야 합니다.")
    # 앱 지도는 size로 카메라 자리를 계산하고 엔진은 만든 도형의 경계를 잰다. 둘이 어긋나면
    # 지도에서 잡은 카메라와 렌더 결과가 달라진다.
    spans = [max(at[axis] + extent[axis] / 2 for at, extent in boxes)
             - min(at[axis] - extent[axis] / 2 for at, extent in boxes) for axis in range(3)]
    if any(abs(span - declared) > 1e-3 for span, declared in zip(spans, size)):
        raise PresetError(f"{standin_id}: 부품이 차지하는 범위 {[round(span, 3) for span in spans]}가 size {size}와 다릅니다.")


def _check_video(data: dict[str, Any]) -> None:
    models = video_models(data)
    if len({model["id"] for model in models}) != len(models):
        raise PresetError("영상 모델 id가 중복됩니다.")
    for model in models:
        # 영상 가중치는 수십 GB라 저장소의 main이 바뀌면 다른 모델을 받게 된다. 커밋으로만 고정한다.
        if not COMMIT.match(str(model.get("revision") or "")):
            raise PresetError(f"{model['id']}: revision은 40자리 커밋 해시여야 합니다.")
        width, height, frames = int(model["width"]), int(model["height"]), int(model["frames"])
        size_multiple, frame_multiple = video_multiples(model)
        offset, least = video_frame_rule(model)
        if width % size_multiple or height % size_multiple or width * height > int(model["maxPixels"]):
            raise PresetError(f"{model['id']}: 기본 크기는 {size_multiple}의 배수이고 maxPixels 이하여야 합니다.")
        if any((count - offset) % frame_multiple for count in (frames, int(model["maxFrames"]))) \
                or not least <= frames <= int(model["maxFrames"]):
            raise PresetError(f"{model['id']}: 프레임 수(기본·maxFrames)는 {frame_multiple}의 배수 + {offset}이고 "
                              f"{least}~maxFrames여야 합니다.")
        runtime = model.get("runtime", "diffusers")
        if runtime not in VIDEO_RUNTIMES:
            raise PresetError(f"{model['id']}: runtime은 {', '.join(VIDEO_RUNTIMES)} 중 하나여야 합니다.")
        if runtime == "ltx-2":
            _check_ltx(model, size_multiple, frame_multiple)
            continue
        if runtime == "minimax-h3":
            _check_h3(model, size_multiple, frame_multiple)
            continue
        if (size_multiple, frame_multiple, offset) != (32, 4, 1):
            raise PresetError(f"{model['id']}: diffusers Wan 모델은 32의 배수 크기·4k+1 프레임만 받습니다.")
        if any(key in model for key in ("sampler", "transformer", "qualities")):
            raise PresetError(f"{model['id']}: diffusers Wan 모델은 원본 일정(sampler·transformer 없음)만, 품질 단계 없이 받습니다.")
        if tiling := model.get("vaeTiling"):
            tile, overlap = int(tiling.get("tile") or 0), int(tiling.get("overlap") or 0)
            if tile % 32 or overlap % 32 or not 0 < overlap < tile:
                raise PresetError(f"{model['id']}: vaeTiling의 tile·overlap은 32의 배수이고 0 < overlap < tile이어야 합니다.")
        if "mpsHighWatermarkRatio" in model and not 0 < float(model["mpsHighWatermarkRatio"]) <= 2:
            raise PresetError(f"{model['id']}: mpsHighWatermarkRatio는 0보다 크고 2 이하여야 합니다.")
    camera = data.get("video", {}).get("camera", {})
    for part in CAMERA_PARTS:
        options = camera.get(part, [])
        if len({option["id"] for option in options}) != len(options) or any(not option.get("text") for option in options):
            raise PresetError(f"카메라 {part} 선택지의 id가 중복되거나 문장이 비었습니다.")
    if default := data.get("video", {}).get("defaultPreset"):
        find_preset(data, default, kind="video")


def mesh_models(data: dict[str, Any]) -> list[dict[str, Any]]:
    """TRELLIS.2 (``mesh``, which also holds the output settings every model shares) followed by the alternatives."""
    mesh = data.get("mesh")
    return ([mesh] if mesh else []) + list(data.get("meshModels", []))


def default_mesh_model_id(data: dict[str, Any]) -> str:
    """``defaultMeshModel`` names the generator a request without ``meshModel`` gets."""
    models = mesh_models(data)
    return data.get("defaultMeshModel") or (models[0].get("id", "trellis2") if models else "trellis2")


def mesh_model(data: dict[str, Any], model_id: str | None = None) -> dict[str, Any]:
    models = mesh_models(data)
    model_id = model_id or default_mesh_model_id(data)
    for model in models:
        if model.get("id", "trellis2") == model_id:
            return model
    raise PresetError(f"알 수 없는 3D 모델입니다: {model_id}")


def _check_mesh_models(data: dict[str, Any]) -> None:
    ids = [model.get("id", "trellis2") for model in mesh_models(data)]
    if len(set(ids)) != len(ids):
        raise PresetError("3D 모델 id가 중복됩니다.")
    if ids and default_mesh_model_id(data) not in ids:
        raise PresetError(f"defaultMeshModel이 3D 모델 목록에 없습니다: {data.get('defaultMeshModel')}")
    for model in data.get("meshModels", []):
        estimator = model.get("cameraEstimator")
        pins = [model.get("revision"), (model.get("code") or {}).get("commit"), (model.get("naf") or {}).get("commit"),
                *(model.get("dependencies") or {}).values()]
        if estimator is not None:
            pins += [estimator.get("revision"), (estimator.get("code") or {}).get("commit"),
                     (estimator.get("utils3d") or {}).get("commit")]
        if not all(COMMIT.fullmatch(str(pin or "")) for pin in pins):
            raise PresetError(f"{model['id']}: 가중치·코드·NAF·DINOv3·화각 추정기를 40자리 커밋으로 고정해야 합니다.")
        if not re.fullmatch(r"[0-9a-f]{64}", str((model.get("naf") or {}).get("weightsSha256") or "")):
            raise PresetError(f"{model['id']}: NAF 가중치 sha256을 기록해야 합니다.")
        defaults = model.get("defaults") or {}
        if defaults.get("pipelineType") not in model.get("pipelineTypes", []):
            raise PresetError(f"{model['id']}: 기본 pipelineType이 pipelineTypes에 없습니다.")
        fov = float(defaults.get("fovDegrees", -1))
        if not (1 <= fov <= 120 or fov == 0 and estimator is not None):
            raise PresetError(f"{model['id']}: 기본 fovDegrees는 1~120도여야 합니다(화각 추정기가 있으면 0도 된다).")


def load_presets(path: Path = PRESETS_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text("utf-8"))
    for key in ("backgroundRemoval", "mesh"):
        if key in data and not COMMIT.fullmatch(str(data[key].get("revision") or "")):
            raise PresetError(f"{key}: revision은 40자리 커밋 해시여야 합니다.")
    dependencies = data.get("mesh", {}).get("dependencies")
    required = {"microsoft/TRELLIS-image-large", "facebook/dinov3-vitl16-pretrain-lvd1689m"}
    if "mesh" in data and (not isinstance(dependencies, dict) or set(dependencies) != required
                            or not all(COMMIT.fullmatch(str(value)) for value in dependencies.values())):
        raise PresetError("TRELLIS decoder와 DINOv3의 커밋을 고정해야 합니다.")
    _check_mesh_models(data)
    models = image_models(data)
    if len({model["id"] for model in models}) != len(models):
        raise PresetError("이미지 모델 id가 중복됩니다.")
    _check_video(data)
    categories = data.get("imageCategories", [])
    category_ids = {category["id"] for category in categories}
    if len(category_ids) != len(categories):
        raise PresetError("이미지 카테고리 id가 중복됩니다.")
    seen: set[str] = set()
    for preset in data.get("presets", []):
        preset_id = preset.get("id")
        if not preset_id or preset_id in seen:
            raise PresetError(f"프리셋 id가 비었거나 중복됩니다: {preset_id!r}")
        seen.add(preset_id)
        if preset.get("kind") not in KINDS:
            raise PresetError(f"{preset_id}: kind는 {KINDS} 중 하나여야 합니다.")
        if preset.get("category") and preset["category"] not in category_ids:
            raise PresetError(f"{preset_id}: 알 수 없는 이미지 카테고리입니다.")
        if preset.get("imageModel"):
            find_image_model(data, preset["imageModel"])
        if "{subject}" not in preset.get("prompt", ""):
            raise PresetError(f"{preset_id}: prompt에 {{subject}} 자리가 없습니다.")
        if preset.get("pixelate") and not preset.get("removeBackground"):
            raise PresetError(f"{preset_id}: 픽셀화는 배경 제거 뒤에만 쓸 수 있습니다.")
    seen.clear()
    for preset in data.get("previz", {}).get("shotPresets", []):
        preset_id = preset.get("id")
        if not preset_id or preset_id in seen:
            raise PresetError(f"샷 프리셋 id가 비었거나 중복됩니다: {preset_id!r}")
        seen.add(preset_id)
        shots = preset.get("shots") or []
        if not shots:
            raise PresetError(f"{preset_id}: 샷이 비어 있습니다.")
        # 샷 id는 결과 폴더 이름이 된다.
        if len({shot.get("id") for shot in shots}) != len(shots):
            raise PresetError(f"{preset_id}: 샷 id가 중복됩니다.")
        for shot in shots:
            if not shot.get("id") or float(shot.get("seconds", 0)) <= 0:
                raise PresetError(f"{preset_id}: 샷에는 id와 0보다 큰 seconds가 필요합니다.")
    seen.clear()
    for standin in data.get("previz", {}).get("standins", []):
        standin_id = standin.get("id")
        if not standin_id or standin_id in seen:
            raise PresetError(f"대역 id가 비었거나 중복됩니다: {standin_id!r}")
        seen.add(standin_id)
        _check_standin(standin)
    _check_scans(data)
    return data


def _check_scans(data: dict[str, Any]) -> None:
    """Every pinned scan has a checksum per file, and terrain presets only name texture scans."""
    library = data.get("scanLibrary", {})
    for scan_id, scan in library.items():
        if scan.get("kind") not in ("texture", "model", "leaves") or not scan.get("files"):
            raise PresetError(f"scanLibrary.{scan_id}: kind(texture·model·leaves)와 files가 필요합니다.")
        if any(not entry.get("md5") or not (entry.get("url") or entry.get("member")) for entry in scan["files"].values()):
            raise PresetError(f"scanLibrary.{scan_id}: 파일마다 url(또는 압축 안 member)과 md5를 고정해야 합니다.")
        if any(entry.get("member") for entry in scan["files"].values()) and not scan.get("archive", {}).get("md5"):
            raise PresetError(f"scanLibrary.{scan_id}: 압축 파일의 url과 md5를 고정해야 합니다.")
        if scan["kind"] == "texture" and (set(scan["files"]) != {"diff", "nor_gl", "rough", "ao", "disp"}
                                          or not float(scan.get("sizeMeters") or 0) > 0):
            raise PresetError(f"scanLibrary.{scan_id}: 질감은 diff·nor_gl·rough·ao·disp와 실제 크기(sizeMeters)가 필요합니다.")
        if scan["kind"] == "model" and scan.get("gltf") not in scan["files"]:
            raise PresetError(f"scanLibrary.{scan_id}: 모델은 files 안의 gltf 파일 이름이 필요합니다.")
        if scan["kind"] == "leaves" and set(scan["files"]) != {"diff", "alpha", "nor_gl", "rough", "ao"}:
            raise PresetError(f"scanLibrary.{scan_id}: 잎은 diff·alpha·nor_gl·rough·ao가 필요합니다.")
    seen: set[str] = set()
    for preset in data.get("terrain", {}).get("presets", []):
        preset_id = preset.get("id")
        if not preset_id or preset_id in seen:
            raise PresetError(f"지형 프리셋 id가 비었거나 중복됩니다: {preset_id!r}")
        seen.add(preset_id)
        for scan_id in (preset.get("layer"), (preset.get("patch") or {}).get("scan", preset.get("layer"))):
            if library.get(scan_id, {}).get("kind") != "texture":
                raise PresetError(f"{preset_id}: scanLibrary에 없는 질감입니다: {scan_id!r}")


def image_models(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The existing default plus explicitly configured alternatives."""
    default = [data["imageModel"]] if data.get("imageModel") else []
    return default + data.get("imageModels", [])


def find_image_model(data: dict[str, Any], model_id: str | None = None) -> dict[str, Any]:
    model_id = model_id or data["imageModel"]["id"]
    for model in image_models(data):
        if model["id"] == model_id:
            return model
    raise PresetError(f"알 수 없는 이미지 모델입니다: {model_id}")


def _check_ltx(model: dict[str, Any], size_multiple: int, frame_multiple: int) -> None:
    """LTX-2 DFR: pinned single files, a fixed distilled schedule and the DFR size grid."""
    files, lora = model.get("files") or {}, model.get("detailingLora") or {}
    names = [files.get(role) for role in LTX_FILE_ROLES] + [lora.get("file")]
    if any(not isinstance(name, str) or not name.endswith(".safetensors") or name.startswith("/") or ".." in name
           for name in names):
        raise PresetError(f"{model['id']}: files({', '.join(LTX_FILE_ROLES)})와 detailingLora.file은 "
                          "저장소 안의 .safetensors 경로여야 합니다.")
    if not (lora.get("repo") and COMMIT.match(str(lora.get("revision") or ""))):
        raise PresetError(f"{model['id']}: detailingLora에는 repo와 40자리 커밋 revision이 필요합니다.")
    sampler = model.get("sampler") or {}
    stage_steps = sampler.get("stageSteps") or []
    if sampler.get("kind") != "dfr" or len(stage_steps) != 2 or any(int(n) < 1 for n in stage_steps):
        raise PresetError(f"{model['id']}: sampler는 stageSteps가 두 개인 dfr이어야 합니다.")
    if int(model["steps"]) != sum(stage_steps) or float(model["guidance"]) != 1.0 or model.get("negativePrompt"):
        raise PresetError(f"{model['id']}: DFR은 steps가 stageSteps의 합, guidance 1.0, 부정 프롬프트 없음이어야 합니다.")
    # 1단계가 절반 해상도(64의 배수), VAE 시간 압축이 8배다. 더 큰 배수만 받는다.
    if size_multiple % 64 or frame_multiple % 8:
        raise PresetError(f"{model['id']}: DFR은 sizeMultiple이 64의, frameMultiple이 8의 배수여야 합니다.")
    if any(key in model for key in ("transformer", "vaeTiling", "mpsHighWatermarkRatio")):
        raise PresetError(f"{model['id']}: transformer·vaeTiling·mpsHighWatermarkRatio는 diffusers 모델 설정입니다.")
    qualities = model.get("qualities") or []
    ids = [quality.get("id") for quality in qualities]
    if not qualities or len(set(ids)) != len(ids) or not all(ids) or model.get("quality") not in ids:
        raise PresetError(f"{model['id']}: qualities는 id가 겹치지 않는 목록이고 quality가 그중 하나여야 합니다.")
    if any(quality.get("spatialUpscalings") not in (1, 2) for quality in qualities):
        raise PresetError(f"{model['id']}: 품질 단계의 spatialUpscalings는 1 또는 2여야 합니다.")


def _check_h3(model: dict[str, Any], size_multiple: int, frame_multiple: int) -> None:
    """MiniMax H3 (diffusers Modular): guidance-distilled, 24 fps, 17n+5 frames of 5–15 s."""
    if any(key in model for key in ("qualities", "files", "transformer")):
        raise PresetError(f"{model['id']}: MiniMax H3는 qualities·files·transformer 없이 저장소 스냅샷만 씁니다.")
    lora = model.get("stepLora")
    if (model.get("sampler") or None) != ({"kind": "hyperflow"} if lora else None):
        raise PresetError(f"{model['id']}: MiniMax H3의 sampler는 stepLora와 함께 쓰는 {{'kind': 'hyperflow'}}뿐입니다.")
    if lora:
        if set(lora) != {"repo", "revision", "file"} or not COMMIT.match(str(lora["revision"])):
            raise PresetError(f"{model['id']}: stepLora는 repo·revision(40자리 커밋 해시)·file이어야 합니다.")
        if int(model["steps"]) != 9:
            raise PresetError(f"{model['id']}: HyperFlow는 시그마 격자 9점(모델 계산 8번)으로 고정입니다.")
    if (size_multiple, frame_multiple, *video_frame_rule(model)) != (32, 17, 5, 124):
        raise PresetError(f"{model['id']}: MiniMax H3는 32의 배수 크기, 17n+5 프레임(124부터)만 받습니다.")
    if int(model["maxFrames"]) > 345 or int(model["fps"]) != 24:
        raise PresetError(f"{model['id']}: MiniMax H3는 24fps로 15초(345프레임)까지만 만듭니다.")
    if float(model["guidance"]) != 1.0 or model.get("negativePrompt") or not 2 <= int(model["steps"]) <= 100:
        raise PresetError(f"{model['id']}: MiniMax H3는 guidance 1.0(CFG 증류), 부정 프롬프트 없음, steps 2~100이어야 합니다.")


def video_quality(model: dict[str, Any], quality_id: str | None = None) -> dict[str, Any] | None:
    """The model's quality step (LTX: preview at the shot size, final at twice it). Wan has none."""
    qualities = model.get("qualities") or []
    if not qualities:
        if quality_id:
            raise PresetError(f"{model['label']}은 품질 단계를 고를 수 없습니다.")
        return None
    quality_id = quality_id or model["quality"]
    for quality in qualities:
        if quality["id"] == quality_id:
            return quality
    raise PresetError(f"알 수 없는 영상 품질입니다: {quality_id} ({', '.join(q['id'] for q in qualities)} 중 하나)")


def video_multiples(model: dict[str, Any]) -> tuple[int, int]:
    """Grid a model's size and frame count snap to: Wan is 32 px and 4k+1 frames."""
    return int(model.get("sizeMultiple", 32)), int(model.get("frameMultiple", 4))


def video_frame_rule(model: dict[str, Any]) -> tuple[int, int]:
    """``(offset, minimum)`` of the frame grid ``frameMultiple·n + offset``: Wan·LTX are k·n+1 from one step up,
    MiniMax H3 is 17n+5 from 124 frames (its VAE groups 17 frames, and it makes 5–15 s)."""
    offset = int(model.get("frameOffset", 1))
    return offset, int(model.get("minFrames", video_multiples(model)[1] + offset))


def snap_frames(model: dict[str, Any], frames: int) -> int:
    """Down to the model's frame grid, never below its minimum."""
    multiple = video_multiples(model)[1]
    offset, least = video_frame_rule(model)
    return max(least, frames - (frames - offset) % multiple)


def video_models(data: dict[str, Any]) -> list[dict[str, Any]]:
    default = [data["videoModel"]] if data.get("videoModel") else []
    return default + data.get("videoModels", [])


def find_video_model(data: dict[str, Any], model_id: str | None = None) -> dict[str, Any]:
    if not data.get("videoModel"):
        raise PresetError("설정에 영상 모델이 없습니다.")
    model_id = model_id or data["videoModel"]["id"]
    for model in video_models(data):
        if model["id"] == model_id:
            return model
    raise PresetError(f"알 수 없는 영상 모델입니다: {model_id}")


def find_preset(data: dict[str, Any], preset_id: str, *, kind: str | None = None) -> dict[str, Any]:
    for preset in data.get("presets", []):
        if preset["id"] == preset_id:
            if kind and preset["kind"] != kind:
                raise PresetError(f"{preset_id}는 {kind} 프리셋이 아닙니다.")
            return preset
    raise PresetError(f"알 수 없는 프리셋입니다: {preset_id}")


def find_shot_preset(data: dict[str, Any], preset_id: str) -> dict[str, Any]:
    for preset in data.get("previz", {}).get("shotPresets", []):
        if preset["id"] == preset_id:
            return preset
    raise PresetError(f"알 수 없는 샷 프리셋입니다: {preset_id}")


def find_standin(data: dict[str, Any], standin_id: str) -> dict[str, Any]:
    for standin in data.get("previz", {}).get("standins", []):
        if standin["id"] == standin_id:
            return standin
    raise PresetError(f"알 수 없는 대역입니다: {standin_id}")


def build_prompt(preset: dict[str, Any], subject: str, style: str = "") -> str:
    subject = " ".join(str(subject or "").split())
    if not subject:
        raise PresetError("무엇을 만들지 적어 주세요.")
    prompt = preset["prompt"].replace("{subject}", subject)
    style = " ".join(str(style or "").split())
    return f"{prompt}, {style}" if style else prompt
