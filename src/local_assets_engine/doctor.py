"""Environment checks: what this Mac can produce right now, and what is missing."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .paths import (
    MODEL_VIEWER_JS, child_env, engine_bin, find_tool, trellis_generate_script, trellis_python, video_python,
    xatlas_library,
)
from .materials import missing as missing_materials
from .presets import image_models, load_presets, video_models
from .workers.video_runner import missing_weight_files
from .workers.model_cache import json_file, valid_safetensors, weight_files_missing

DINOV3_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
# deps/mtlmesh는 cumesh, deps/mtlgemm은 flex_gemm이라는 이름으로 설치된다.
TRELLIS_METAL_MODULES = ("mtldiffrast", "mtlbvh", "cumesh", "flex_gemm", "o_voxel")
QUALITY_MODULES = ("point_cloud_utils", "skimage", "xatlas", "scipy", "trimesh")
VIDEO_MODULES = ("torch", "diffusers", "transformers", "accelerate", "ftfy", "imageio_ffmpeg")
# 받는 중인 HTTP 내려받기는 blobs/*.incomplete를 계속 고쳐 쓴다. 이보다 오래 멈춘 조각은 끊긴 흔적이다.
DOWNLOAD_ACTIVE_S = 10 * 60
DOWNLOADING = "받는 중(.incomplete)"


def hub_cache() -> Path:
    if cache := os.environ.get("HF_HUB_CACHE"):
        return Path(cache)
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def repo_folder(repo: str) -> Path:
    return hub_cache() / f"models--{repo.replace('/', '--')}"


def downloading(repo: str) -> bool:
    """A partial blob of this repo was written to within the last minutes.

    Only a label for a snapshot that is not complete yet: a pinned file is linked into the
    snapshot after its blob finishes, so an old ``.incomplete`` from another revision or an
    abandoned download says nothing about the pinned files.
    """
    now = time.time()
    for path in (repo_folder(repo) / "blobs").glob("*.incomplete"):
        try:
            if now - path.stat().st_mtime < DOWNLOAD_ACTIVE_S:
                return True
        except OSError:
            continue
    return False


def cached_weights(repo: str, revision: str | None = None) -> tuple[bool, str]:
    """(usable, detail) for a doctor check of one repo's weights."""
    if is_cached(repo, revision):
        return True, ""
    return False, DOWNLOADING if downloading(repo) else ""


def is_cached(repo: str, revision: str | None = None) -> bool:
    """The pinned (or refs/main) snapshot's own files exist and are complete."""
    folder = repo_folder(repo)
    snapshots = folder / "snapshots"
    if not snapshots.is_dir() or not any(snapshots.iterdir()):
        return False
    if revision is None and (folder / "refs/main").is_file():
        revision = (folder / "refs/main").read_text().strip()
    candidates = [snapshots / revision] if revision else sorted(snapshots.iterdir())
    for snapshot in candidates:
        weights = list(snapshot.rglob("*.safetensors"))
        configs = list(snapshot.rglob("*.json"))
        complete_pipeline = snapshot_entrypoint_complete(repo, snapshot)
        if (weights and configs and all(valid_safetensors(path) for path in weights)
                and all(json_file(path) is not None for path in configs)
                and complete_pipeline
                and all(not weight_files_missing(path.parent) for path in snapshot.rglob("*.safetensors.index.json"))):
            return True
    return False


def snapshot_entrypoint_complete(repo: str, snapshot: Path) -> bool:
    if repo == "microsoft/TRELLIS.2-4B":
        pipeline = json_file(snapshot / "pipeline.json")
        args = pipeline.get("args") if pipeline else None
        declared = args.get("models") if isinstance(args, dict) else None
        if not isinstance(declared, dict) or not declared or not all(isinstance(v, str) for v in declared.values()):
            return False
        names = [name for name in declared.values() if name.startswith("ckpts/")]
        return bool(names) and all(".." not in Path(name).parts
                                   and json_file(snapshot / f"{name}.json") is not None
                                   and valid_safetensors(snapshot / f"{name}.safetensors") for name in names)
    if repo == "microsoft/TRELLIS-image-large":
        stem = snapshot / "ckpts/ss_dec_conv3d_16l8_fp16"
        return json_file(stem.with_suffix(".json")) is not None and valid_safetensors(stem.with_suffix(".safetensors"))
    if (snapshot / "transformer").is_dir():
        # mflux fetches the components it reads; FLUX.2's cache need not contain
        # a top-level model_index.json, but all three actual components are required.
        return all(json_file(snapshot / component / "config.json") is not None
                   and not weight_files_missing(snapshot / component) for component in ("transformer", "text_encoder", "vae"))
    config = json_file(snapshot / "config.json")
    if config is None:
        return False
    auto_map = config.get("auto_map") or {}
    if not isinstance(auto_map, dict):
        return False
    for value in auto_map.values():
        if isinstance(value, str):
            module = value.split("--")[-1].split(".")[0]
            if not (snapshot / f"{module}.py").is_file():
                return False
    return True


def snapshot_missing(repo: str, revision: str, components: tuple[str, ...] | None = None) -> list[str]:
    """Files the pinned snapshot still lacks, judged by the files themselves. Works for partial
    downloads that left no ``.incomplete`` file behind (xet transfers). ``components`` checks only the
    parts a snapshot lends to another pipeline (a distilled transformer)."""
    snapshot = repo_folder(repo) / "snapshots" / revision
    missing = missing_weight_files(snapshot, components) if components else missing_weight_files(snapshot)
    return [DOWNLOADING, *missing] if missing and downloading(repo) else missing


def _hf_logged_in() -> bool:
    try:
        from huggingface_hub import get_token
    except ImportError:
        return False
    return bool(get_token())


def _run_python(python: Path, code: str, timeout: int = 90) -> tuple[bool, str]:
    if not python.exists():
        return False, "없음"
    try:
        result = subprocess.run(
            [str(python), "-c", code], capture_output=True, text=True, timeout=timeout, env=child_env(),
        )
    except subprocess.TimeoutExpired:
        return False, "시간 초과"
    lines = (result.stdout or result.stderr or "").strip().splitlines()
    return result.returncode == 0, (lines[-1] if lines else "")[:200]


def report_in_subprocess(*, deep: bool) -> dict[str, Any]:
    """The report from a separate process, so the engine service holds none of its memory.

    Checking dozens of weight files raised a resident engine from about 50MB to 400MB,
    and it stayed there until restart.
    """
    command = [sys.executable, "-m", "local_assets_engine", "doctor", "--json", *([] if deep else ["--quick"])]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600 if deep else 120, env=child_env())
        report = json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        raise RuntimeError(f"진단을 실행하지 못했습니다: {error}") from error
    if not isinstance(report, dict) or "capabilities" not in report:
        raise RuntimeError("진단 결과를 읽지 못했습니다.")
    return report


def _metal_compiler() -> bool:
    try:
        return subprocess.run(["xcrun", "-f", "metal"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def build_report(*, deep: bool = True) -> dict[str, Any]:
    presets = load_presets()
    image_model, background, mesh = presets["imageModel"], presets["backgroundRemoval"], presets["mesh"]
    checks: dict[str, dict[str, Any]] = {}

    def add(key: str, label: str, ok: bool, *, detail: str = "", hint: str = "", required: bool = True) -> None:
        checks[key] = {"label": label, "ok": bool(ok), "detail": detail, "hint": hint, "required": required}

    add("appleSilicon", "Apple Silicon Mac", sys.platform == "darwin" and platform.machine() == "arm64",
        detail=platform.machine())
    add("imageCli", f"{image_model['label']} 실행기 (mflux)", engine_bin(image_model["command"]).exists(),
        hint="uv sync")
    ok, detail = cached_weights(image_model["repo"])
    add("imageWeights", f"{image_model['label']} 가중치", ok, detail=detail, required=False,
        hint="첫 2D 생성 때 자동으로 내려받습니다.")
    for model in image_models(presets)[1:]:
        add(f"imageCli:{model['id']}", f"{model['label']} 실행기 (선택)", engine_bin(model["command"]).exists(),
            required=False, hint="uv sync")
        ok, detail = cached_weights(model["repo"])
        add(f"imageWeights:{model['id']}", f"{model['label']} 가중치 (선택)", ok, detail=detail,
            required=False, hint=f"선택하면 첫 생성 때 내려받습니다: {model['repo']}")
    ok, detail = cached_weights(background["repo"], background["revision"])
    add("backgroundWeights", "BiRefNet 배경 제거 가중치", ok, detail=detail, required=False,
        hint="첫 배경 제거 때 자동으로 내려받습니다.")
    add("bpy", "Blender 파이썬 모듈 (bpy)", importlib.util.find_spec("bpy") is not None, hint="uv sync")
    add("gltfpack", "gltfpack 게임용 최적화", find_tool("gltfpack") is not None, required=False,
        hint="npm i -g gltfpack")
    add("trellisEngine", "TRELLIS.2 Mac 엔진", trellis_python().exists() and trellis_generate_script().exists(),
        hint="scripts/setup_trellis.sh")
    ok, detail = cached_weights(mesh["repo"], mesh["revision"])
    add("trellisWeights", "TRELLIS.2 가중치", ok, detail=detail, required=False,
        hint=f"hf download {mesh['repo']}")
    add("hfLogin", "Hugging Face 로그인", _hf_logged_in(), hint="hf auth login (docs/SETUP.md 1단계)")
    ok, detail = cached_weights(DINOV3_REPO, mesh["dependencies"][DINOV3_REPO])
    add("dinov3", "DINOv3 가중치 (승인 필요)", ok, detail=detail, required=False,
        hint="접근 승인 뒤 첫 3D 생성 때 내려받습니다 (docs/SETUP.md 1단계).")
    ok, detail = cached_weights("microsoft/TRELLIS-image-large", mesh["dependencies"]["microsoft/TRELLIS-image-large"])
    add("trellisDecoder", "TRELLIS sparse decoder 고정 가중치", ok, detail=detail,
        hint="docs/SETUP.md의 고정 커밋 가중치 준비")
    add("metalCompiler", "Xcode Metal 컴파일러", _metal_compiler(), required=False,
        hint="docs/SETUP.md 2단계")
    gone = missing_materials(presets)
    add("kitMaterials", "건축 키트 CC0 재질", not gone, required=False, detail=", ".join(gone[:2]),
        hint="python -m local_assets_engine.materials fetch (약 50MB, 라이선스는 docs/DECISIONS.md)")
    library = presets.get("scanLibrary", {})
    for key, label, kind, size in (("terrainScans", "지형·껍질 CC0 스캔 질감", "texture", "약 380MB"),
                                   ("rockScans", "바위 CC0 스캔 모델", "model", "약 120MB"),
                                   ("leafScans", "나무 잎·잔가지 CC0 스캔", "leaves", "약 27MB")):
        gone = missing_materials(presets, [scan_id for scan_id, scan in library.items() if scan["kind"] == kind])
        add(key, label, not gone, required=False, detail=", ".join(gone[:2]),
            hint=f"python -m local_assets_engine.materials fetch ({size}, 라이선스는 docs/DECISIONS.md)")
    add("modelViewer", "앱 3D 미리보기 (model-viewer)", MODEL_VIEWER_JS.exists(), required=False,
        hint="npm install")
    ok, detail = _run_python(trellis_python(),
                            "import importlib.util as u; "
                            f"print(','.join(n for n in {QUALITY_MODULES!r} if not u.find_spec(n)) or 'ready')")
    add("qualityProcessing", "고품질 표면 재구성·PBR 도구", ok and detail == "ready",
        detail=detail, hint="scripts/setup_trellis.sh")
    add("uvMergeFix", "UV 펼치기 병합 수정 xatlas", xatlas_library().exists(), required=False,
        detail="" if xatlas_library().exists() else "휠로 펼칩니다(100만 면 손도끼 UV 1,014초 → 빌드 시 147초).",
        hint="scripts/setup_xatlas.sh (소스 약 340KB)")
    if video := presets.get("videoModel"):
        ok, detail = _run_python(video_python(),
                                "import importlib.util as u; "
                                f"print(','.join(n for n in {VIDEO_MODULES!r} if not u.find_spec(n)) or 'ready')")
        add("videoEngine", f"{video['label']} 실행 환경 (diffusers)", ok and detail == "ready",
            detail=detail, hint="scripts/setup_video.sh")
        def weights_missing(model: dict[str, Any]) -> list[str]:
            missing = snapshot_missing(model["repo"], model["revision"])
            if source := model.get("transformer"):
                missing += snapshot_missing(source["repo"], source["revision"], ("transformer",))
            return missing

        def weights_label(model: dict[str, Any]) -> str:
            return f"{model['label']} 가중치 (@{(model.get('transformer') or model)['revision'][:8]}"

        missing = weights_missing(video)
        add("videoWeights", weights_label(video) + ")", not missing,
            detail=", ".join(missing[:2]) + (f" 외 {len(missing) - 2}개" if len(missing) > 2 else ""),
            hint="docs/SETUP.md의 영상 모델 내려받기 명령 (작업 안에서는 받지 않습니다)")
        for model in video_models(presets)[1:]:
            source = model.get("transformer")
            if (model["repo"], model["revision"]) == (video["repo"], video["revision"]) \
                    and source in (None, video.get("transformer")):
                continue  # 기본 모델이 이미 확인한 가중치를 다른 설정으로 쓰는 선택지다
            missing = weights_missing(model)
            add(f"videoWeights:{model['id']}", weights_label(model) + ", 선택)", not missing,
                required=False, detail=", ".join(missing[:2]), hint="docs/SETUP.md의 영상 모델 내려받기 명령")
        # Readiness of libraries/files is distinct from the measured 36GB
        # feasibility of the approved quality settings. Keep those settings.
        high_resolution = video["width"] * video["height"] >= 1280 * 704
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        if video.get("vaeTiling"):
            # 타일 복원 기본값은 같은 기기에서 5초 720p를 최대 30.6GiB로 끝냈다(DECISIONS FastWan 절).
            add("videoMemoryBudget", "영상 기본 품질의 메모리 여유", True, required=False,
                detail=f"{video['vaeTiling']['tile']}px 타일·겹침 {video['vaeTiling']['overlap']}px 복원")
        else:
            add("videoMemoryBudget", "영상 기본 품질의 메모리 여유", not (high_resolution and memory <= 36 * 2**30),
                required=False, detail="준비 상태와 실제 생성 안정성은 다릅니다.",
                hint="현재 1280×704 fp32 VAE는 실측 48.2GB입니다. 같은 입력 비교 후 출력 설정을 선택하세요.")

    if deep:
        ok, detail = _run_python(Path(sys.executable), "import torch; print(torch.backends.mps.is_available())")
        add("mps", "PyTorch MPS", ok and detail == "True", detail=detail)
        code = ("import importlib.util as u; "
                f"print(','.join(n for n in {TRELLIS_METAL_MODULES!r} if u.find_spec(n)) or '-')")
        ok, detail = _run_python(trellis_python(), code)
        found = set(detail.split(",")) if ok else set()
        add("trellisMetal", "TRELLIS Metal 텍스처 가속", {"mtldiffrast", "mtlbvh", "flex_gemm"} <= found,
            detail=detail, required=False,
            hint="현재 품질 경로는 CPU 재구성·PBR 굽기를 사용합니다. 설치가 필요하지 않습니다.")

    ready = lambda *keys: all(checks[key]["ok"] for key in keys if key in checks)  # noqa: E731
    capabilities = {
        "image2d": ready("appleSilicon", "imageCli", "mps"),
        "mesh3d": ready("appleSilicon", "trellisEngine", "hfLogin", "bpy", "mps", "qualityProcessing",
                        "trellisWeights", "trellisDecoder", "dinov3", "backgroundWeights"),
        "meshTexture": ready("qualityProcessing"),
        "gameReady": ready("gltfpack"),
        # 프리비즈는 Blender만 쓴다. 이미지·3D 모델이 없어도 샷을 잡을 수 있다.
        "previz": ready("bpy"),
        "buildingKit": ready("bpy", "kitMaterials"),
        "terrain": ready("terrainScans"),
        "scanMesh": ready("bpy", "rockScans", "gltfpack"),
        "tree": ready("bpy", "terrainScans", "leafScans", "kitMaterials"),
        # 가중치는 작업 안에서 내려받지 않으므로 받아 둔 것까지 갖춰야 만들 수 있다.
        "video": ready("appleSilicon", "videoEngine", "videoWeights", "mps") if "videoEngine" in checks else False,
    }
    return {
        "generatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "machine": f"{platform.system()} {platform.machine()}",
        "memoryBytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "capabilities": capabilities,
        "checks": checks,
    }


CAPABILITY_LABELS = {
    "image2d": "2D 에셋 생성",
    "mesh3d": "3D 에셋 생성",
    "meshTexture": "원본 PBR 텍스처 굽기",
    "gameReady": "게임용 GLB 최적화",
    "previz": "프리비즈 샷 렌더",
    "buildingKit": "건축 키트",
    "terrain": "지형 질감",
    "scanMesh": "스캔 바위 → 게임용",
    "tree": "나무(LOD·빌보드·그루터기)",
    "video": "영상 생성",
}


def print_report(report: dict[str, Any]) -> None:
    print("Local Assets Engine 환경 진단")
    print(f"기기: {report['machine']} · 메모리 {report['memoryBytes'] / 2**30:.0f}GB")
    print()
    for key, label in CAPABILITY_LABELS.items():
        print(f"{'✓' if report['capabilities'][key] else '–'} {label}")
    print()
    for check in report["checks"].values():
        mark = "✓" if check["ok"] else ("✗" if check["required"] else "!")
        line = f"{mark} {check['label']}"
        if check["detail"] and not check["ok"]:
            line += f" ({check['detail']})"
        if check["hint"] and not check["ok"]:
            line += f" → {check['hint']}"
        print(line)
