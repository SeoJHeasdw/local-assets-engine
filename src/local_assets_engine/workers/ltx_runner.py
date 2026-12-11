"""Generate one clip with Lightricks LTX-2.5 through its official DFR pipeline on Apple Silicon (MPS).

This file runs in the LTX environment (``engines/ltx-2/.venv``, made by
``scripts/setup_ltx.sh``), not the engine's, so it must not import
``local_assets_engine``. Top-level imports stay in the standard library: the
engine's doctor reuses ``weight_files`` and ``missing_files`` without torch.

DFR (Diffusion Fidelity Rendering) is Lightricks' production path for
LTX-2.5: the distilled 22B transformer draws the clip and its generated
keyframe slots at half resolution (8 steps), the latent is upsampled x2, and
the same transformer with the pixel detailing IC-LoRA re-draws it at the final
size (3 steps). The pipeline then keyframe-decodes with the DiffVAE and
returns the audio it generated alongside the picture.

The engine runs this file once, as one measured stage. The pipeline builds
every model when it needs it and frees it afterwards (Gemma 4 text encoder →
transformer → VAE decoder); splitting it into processes would mean rewriting
the reference pipeline's tail, so it stays whole. MPS memory is sampled at
every denoising step and stage boundary and kept in ``result.json``.

Progress comes from the pipeline's own denoising loops: the sampler module
iterates with ``tqdm``, and the runner swaps that name for a counter that
prints ``@@progress`` lines. The LTX code itself is not edited.

Weights are read from the local Hugging Face cache only; docs/SETUP.md has the
download command. Every file is pinned to a commit in ``config/presets.json``.

Usage: python ltx_runner.py --request video/request.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterator
try:
    from .model_cache import valid_safetensors
    from .video_runner import Clock, key_frames, save_frame, to_bytes, verify_video
except ImportError:
    from model_cache import valid_safetensors
    from video_runner import Clock, key_frames, save_frame, to_bytes, verify_video

PROGRESS_PREFIX = "@@progress "
PROGRESS_TOTAL = 1000
# 한 프로세스에 한 막대. 문장 해석과 22B 적재는 진행을 알 수 없어 한 칸으로 둔다.
SPANS = {"check": (0, 10), "prepare": (10, 120), "denoise": (120, 880), "decode": (880, 1000)}
REQUIRED = ("mode", "repo", "revision", "files", "detailingLora", "prompt", "width", "height", "frames",
            "fps", "seed", "sampler", "outputDir", "result")
FILE_ROLES = ("transformer", "textEncoder", "videoVae", "audioVae", "spatialUpsampler")
SIZE_MULTIPLE = 64  # DFR: 1단계가 절반 해상도라 최종 크기는 64의 배수여야 한다
FRAME_MULTIPLE = 8  # VAE 시간 압축 8배: 프레임 수는 8k+1


def report(phase: str, fraction: float, detail: str) -> None:
    low, high = SPANS[phase]
    done = low + (high - low) * max(0.0, min(1.0, fraction))
    print(PROGRESS_PREFIX + json.dumps({"done": round(done, 1), "total": PROGRESS_TOTAL, "detail": detail},
                                       ensure_ascii=False), flush=True)


def weight_files(model: dict[str, Any]) -> list[tuple[str, str, str]]:
    """``(repo, revision, file)`` for every weight a DFR run reads, in load order."""
    files = model.get("files") or {}
    lora = model.get("detailingLora") or {}
    return [*((model["repo"], model["revision"], files[role]) for role in FILE_ROLES),
            (lora["repo"], lora["revision"], lora["file"])]


def snapshot_file(cache: Path, repo: str, revision: str, name: str) -> Path:
    return Path(cache) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / name


def missing_files(model: dict[str, Any], cache: Path) -> list[str]:
    """Files of the pinned snapshots that are absent or truncated (header and payload length)."""
    return [name for repo, revision, name in weight_files(model)
            if not valid_safetensors(snapshot_file(cache, repo, revision, name))]


def load_request(path: Path) -> dict[str, Any]:
    request = json.loads(Path(path).read_text("utf-8"))
    if missing := [key for key in REQUIRED if request.get(key) in (None, "")]:
        raise SystemExit(f"영상 요청에 {', '.join(missing)} 값이 없습니다.")
    if request["mode"] not in ("t2v", "i2v"):
        raise SystemExit("mode는 t2v 또는 i2v여야 합니다.")
    if request["mode"] == "i2v" and not Path(str(request.get("image") or "")).is_file():
        raise SystemExit("첫 프레임 이미지 파일이 없습니다.")
    if missing := [role for role in FILE_ROLES if not (request["files"] or {}).get(role)]:
        raise SystemExit(f"files에 {', '.join(missing)} 경로가 없습니다.")
    lora = request["detailingLora"]
    if not (lora.get("repo") and lora.get("revision") and lora.get("file")):
        raise SystemExit("detailingLora에는 repo·revision·file이 필요합니다.")
    if int(request["width"]) % SIZE_MULTIPLE or int(request["height"]) % SIZE_MULTIPLE:
        raise SystemExit(f"가로·세로는 {SIZE_MULTIPLE}의 배수여야 합니다 (DFR 1단계가 절반 해상도).")
    if (int(request["frames"]) - 1) % FRAME_MULTIPLE:
        raise SystemExit(f"프레임 수는 {FRAME_MULTIPLE}의 배수 + 1이어야 합니다 (VAE 시간 압축 8배).")
    sampler = request["sampler"]
    if sampler.get("kind") != "dfr" or len(sampler.get("stageSteps") or []) != 2:
        raise SystemExit("sampler는 stageSteps가 두 개인 dfr이어야 합니다.")
    if (spatial := spatial_upscalings(request)) not in (1, 2):
        raise SystemExit("spatialUpscalings는 1 또는 2여야 합니다.")
    if spatial == 2 and (int(request["width"]) % (2 * SIZE_MULTIPLE) or int(request["height"]) % (2 * SIZE_MULTIPLE)):
        raise SystemExit(f"4배 디테일(spatialUpscalings 2)은 가로·세로가 {2 * SIZE_MULTIPLE}의 배수여야 합니다.")
    return request


def spatial_upscalings(request: dict[str, Any]) -> int:
    """1: 절반 해상도 → 최종 크기. 2: 4분의 1 → 절반 → 최종 크기 마무리 디테일(공식 ``--spatial-upscalings``).

    2의 1·2단계는 최종 크기의 절반을 1로 만들 때와 크기·시드가 같다. 그래서 절반 크기 결과가 2의 미리보기다."""
    return int(request.get("spatialUpscalings") or 1)


def expected_passes(request: dict[str, Any], stage_steps: list[int]) -> list[int]:
    """잡음 제거 루프마다의 스텝 수. 마무리 디테일은 2단계와 같은 3스텝 일정을 한 번 더 도는데,
    공식 코드가 첫 스텝을 성긴 타일로 따로 돌고 나머지를 촘촘한 타일로 다시 돌아 루프가 둘이다."""
    if spatial_upscalings(request) == 1:
        return list(stage_steps)
    detail = stage_steps[1]
    return [*stage_steps, 1, *([detail - 1] if detail > 1 else [])]


def pass_labels(request: dict[str, Any], stage_steps: list[int]) -> list[tuple[str, int, int]]:
    """루프마다 (진행 표시 이름, 그 단계 안에서 앞선 스텝 수, 그 단계의 스텝 수)."""
    if spatial_upscalings(request) == 1:
        return [("1단계 절반 해상도", 0, stage_steps[0]), ("2단계 디테일", 0, stage_steps[1])]
    detail = stage_steps[1]
    final = "3단계 최종 해상도 디테일"
    return [("1단계 4분의 1 해상도", 0, stage_steps[0]), ("2단계 절반 해상도 디테일", 0, detail),
            (final, 0, detail), *([(final, 1, detail)] if detail > 1 else [])]


class StepCounter:
    """Stands in for ``tqdm`` in the LTX sampler module: every denoising loop is one pass.

    The first passes are the DFR stages the request names; a pass beyond them still
    counts its steps into the record without moving the bar past the denoise span."""

    def __init__(self, stage_steps: list[int], on_step: Callable[[int, int, int], None]):
        self.stage_steps = stage_steps
        self.on_step = on_step
        self.passes: list[dict[str, Any]] = []
        self.created = time.perf_counter()

    def __call__(self, iterable, *_args, **_kwargs) -> Iterator:
        index = len(self.passes)
        # startedAt: 파이프라인 호출부터 이 루프까지. 첫 값은 문장 해석·적재, 그다음 간격은 업스케일·LoRA 적용이다.
        record = {"startedAt": round(time.perf_counter() - self.created, 3), "steps": 0, "seconds": []}
        self.passes.append(record)
        self.on_step(index, 0, len(self.passes))
        started: list[float] = []

        def finish() -> None:
            if started:
                record["seconds"].append(round(time.perf_counter() - started.pop(), 3))
                record["steps"] += 1
                self.on_step(index, record["steps"], len(self.passes))

        try:
            for item in iterable:
                finish()  # 다음 칸을 달라는 것은 앞 스텝이 끝났다는 뜻이다
                started.append(time.perf_counter())
                yield item
        finally:
            # Euler ancestral 루프는 마지막 스텝에서 break한다. 그때 이 생성기가 닫히며 마지막 스텝을 센다.
            finish()


def install_host_lanczos() -> None:
    """4배 마무리 디테일이 키프레임을 2배로 늘릴 때 MPS 프레임을 CPU로 옮겨 넘긴다.

    공식 ``lanczos_x2_fhwc``는 CUDA 프레임은 장치에서, 나머지는 Pillow로 늘리는데 MPS 프레임을
    CPU로 옮기지 않고 ``.numpy()``를 불러 멈춘다. 공식 설명대로 두 경로의 화소는 같으므로
    CPU(Pillow) 경로를 그대로 쓴다. 결과는 다음 줄에서 다시 장치로 옮겨진다."""
    import ltx_pipelines.dfr_stages as stages

    original = stages.lanczos_x2_fhwc
    if getattr(original, "host_for_mps", False):
        return

    def lanczos_on_host(frames):
        return original(frames.cpu() if frames.device.type == "mps" else frames)

    lanczos_on_host.host_for_mps = True
    stages.lanczos_x2_fhwc = lanczos_on_host


def install_single_window_epilogue() -> None:
    """시간 2배 없이(temporalUpscalings 0) 4배 마무리 디테일을 돌릴 수 있게 시간 창 경계를 채운다.

    공식 ``_plan_epilogue_windows``는 마지막 시간 2배 회차의 창 경계를 받아 시간 창을 나누는데,
    시간 2배가 없으면 빈 목록을 넘겨 ``split_at_seams``가 "boundaries ... got [0]"으로 멈춘다.
    시간 창 수는 ``2**temporal_upscalings`` = 1이라 경계와 상관없이 화면 전체가 창 하나다.
    시간 2배 회차가 경계로 쓰는 것과 같은 값(이어 가는 키프레임 위치, 끝 칸 포함)을 넘긴다."""
    import ltx_pipelines.dfr_stages as stages

    original = stages._plan_epilogue_windows
    if getattr(original, "single_window", False):
        return

    def plan(*, last_window_seams, keyframe_positions, temporal_upscalings, **rest):
        seams = last_window_seams
        if not seams and temporal_upscalings == 0:
            seams = sorted(keyframe_positions)
        return original(last_window_seams=seams, keyframe_positions=keyframe_positions,
                        temporal_upscalings=temporal_upscalings, **rest)

    plan.single_window = True
    stages._plan_epilogue_windows = plan


class LtxBackend:
    """The only part that touches torch and the LTX packages. Tests replace it."""

    def __init__(self, request: dict[str, Any]):
        import torch

        if not torch.backends.mps.is_available():
            raise SystemExit("PyTorch MPS를 쓸 수 없습니다. Apple Silicon Mac에서 실행하세요.")
        self.torch = torch
        self.peak = 0
        self.memory: dict[str, dict[str, int]] = {}
        # 스텝 사이(모델 적재·LoRA 적용)의 최대치도 잡도록 0.5초마다 드라이버 할당을 잰다.
        self._sampling = threading.Event()
        threading.Thread(target=self._sample_forever, daemon=True).start()

    def _sample_forever(self) -> None:
        while not self._sampling.wait(0.5):
            self.peak = max(self.peak, int(self.torch.mps.driver_allocated_memory()))

    def cache(self) -> Path:
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE)

    def sample_memory(self, checkpoint: str | None = None) -> None:
        driver = int(self.torch.mps.driver_allocated_memory())
        self.peak = max(self.peak, driver)
        if checkpoint:
            self.memory[checkpoint] = {"tensors": int(self.torch.mps.current_allocated_memory()), "driver": driver}

    def schedule(self) -> list[int]:
        """Steps the pinned pipeline actually takes in each DFR stage."""
        from ltx_pipelines.utils.constants import DISTILLED_SIGMAS, STAGE_2_DISTILLED_SIGMAS

        return [len(DISTILLED_SIGMAS) - 1, len(STAGE_2_DISTILLED_SIGMAS) - 1]

    def install_counter(self, counter: StepCounter) -> None:
        import ltx_pipelines.utils.samplers as samplers

        samplers.tqdm = counter

    def generate(self, request: dict[str, Any], paths: dict[str, Path], lora: Path):
        from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
        from ltx_pipelines.dfr_helpers.ops import DETAILING_LORA_STRENGTH
        from ltx_pipelines.dfr_pipeline import DFRPipeline
        from ltx_pipelines.utils.model_paths import ModelPaths
        from ltx_pipelines.utils.types import ImageConditioningInput

        # 공식 CLI(dfr_pipeline.main)와 같은 구성. 길이는 요청 값으로 정해 길이 예측 헤드는 쓰지 않는다.
        pipeline = DFRPipeline(
            model_paths=ModelPaths.from_split(
                transformer_path=str(paths["transformer"]), text_encoder_path=str(paths["textEncoder"]),
                video_vae_path=str(paths["videoVae"]), audio_vae_path=str(paths["audioVae"])),
            spatial_upsampler_path=str(paths["spatialUpsampler"]),
            loras=[],
            # 세기는 파이프라인이 0.5로 고정한다.
            detailing_lora=[LoraPathStrengthAndSDOps(str(lora), 1.0, LTXV_LORA_COMFY_RENAMING_MAP)],
        )
        # 공식 DFR은 두 단계가 가중치 할당 하나를 나눠 쓰고 2단계에서 LoRA를 제자리에서 바꾼다. 그 교체는
        # 깨끗한 22B 사본을 MPS에 하나 더 올려(36→72GiB) 권장 한도(약 78GiB)에 닿고, GPU 페이징으로
        # 5분이 걸렸다. 단계마다 따로 지으면 1단계 가중치를 내린 뒤 2단계를 LoRA째 새로 짓는다(약 36GiB).
        # 같은 가중치·LoRA·세기라 결과는 같고, 두 번째 읽기는 몇 초다.
        pipeline.stage = pipeline.stage.with_active_weights(None)
        pipeline.stage_detailing = pipeline.stage_detailing.with_active_weights(None)
        install_host_lanczos()
        install_single_window_epilogue()
        images = []
        if request["mode"] == "i2v":
            # CLI의 --image PATH 0 1.0과 같다: 0번 프레임 latent를 이 이미지로 바꾼다. CRF는 모델 기본값.
            images = [ImageConditioningInput.at(str(request["image"]), 0, 1.0)]
        with self.torch.inference_mode():
            output = pipeline(
                prompt=request["prompt"], seed=int(request["seed"]),
                height=int(request["height"]), width=int(request["width"]),
                num_frames=int(request["frames"]), frame_rate=float(request["fps"]), images=images,
                spatial_upscalings=spatial_upscalings(request),
            )
        self.sample_memory("denoised")
        info = {"pipeline": type(pipeline).__name__, "ancestral": bool(pipeline.use_ancestral_sampler),
                "detailingLoraStrength": DETAILING_LORA_STRENGTH, "stageWeights": "separate"}
        return output, info

    def encode(self, output, path: Path, fps: int, encode: dict[str, Any],
               on_batch: Callable[[Any], None]) -> dict[str, Any]:
        from ltx_core.model.video_vae import get_video_chunks_number
        from ltx_pipelines.utils.media_io import encode_video

        torch = self.torch

        def batches():
            # 복원은 지연 반복자라 저장하면서 일어난다. 묶음마다 메모리를 재고 대표 프레임을 꺼낸다.
            for batch in output.video:
                self.sample_memory()
                on_batch(batch)
                yield batch

        with torch.inference_mode():
            encode_video(video=batches(), fps=fps, audio=output.audio, output_path=str(path),
                         video_chunks_number=get_video_chunks_number(output.num_frames, output.tiling_config),
                         crf=encode.get("crf"), preset=encode.get("preset"))
        self.sample_memory("decoded")
        audio = output.audio
        return {"sampleRate": int(audio.sampling_rate),
                "seconds": round(audio.waveform.shape[-1] / audio.sampling_rate, 3)} if audio is not None else None

    def frame(self, batch, index: int):
        """One [0, 1] float frame of a decoded batch as 8-bit RGB."""
        return to_bytes(batch[index].float().cpu().numpy())

    def versions(self) -> dict[str, str]:
        import importlib.metadata as metadata

        return {"python": platform.python_version(), "torch": self.torch.__version__,
                **{name: metadata.version(name) for name in ("ltx-core", "ltx-pipelines", "transformers")}}


def run(request: dict[str, Any], backend, *, frame_saver: Callable = save_frame,
        verifier: Callable = verify_video) -> dict[str, Any]:
    out = Path(request["outputDir"])
    out.mkdir(parents=True, exist_ok=True)
    clock = Clock()

    report("check", 0, "가중치 확인 중")
    model = {"repo": request["repo"], "revision": request["revision"], "files": request["files"],
             "detailingLora": request["detailingLora"]}
    cache = backend.cache()
    if missing := missing_files(model, cache):
        raise SystemExit("영상 모델 가중치가 다 받아지지 않았습니다: " + ", ".join(missing[:4])
                         + ". docs/SETUP.md의 내려받기 명령을 다시 실행하면 이어서 받습니다.")
    paths = {role: snapshot_file(cache, request["repo"], request["revision"], request["files"][role])
             for role in FILE_ROLES}
    lora = request["detailingLora"]
    lora_path = snapshot_file(cache, lora["repo"], lora["revision"], lora["file"])
    stage_steps = [int(n) for n in request["sampler"]["stageSteps"]]
    if (pinned := backend.schedule()) != stage_steps:
        raise SystemExit(f"설치된 LTX 코드의 DFR 스텝 {pinned}가 모델 설정 {stage_steps}와 다릅니다. "
                         "scripts/setup_ltx.sh로 고정한 커밋을 다시 맞추세요.")

    passes = expected_passes(request, stage_steps)
    total_steps = sum(passes)
    labels = pass_labels(request, stage_steps)

    def on_step(index: int, done: int, _passes: int) -> None:
        # 루프 시작(0)과 스텝마다 MPS 할당을 남긴다. 적재·LoRA 적용 중 어디서 커지는지 보인다.
        backend.sample_memory(f"pass{index + 1}step{done}")
        if index == 0 and done == 1:
            backend.sample_memory("firstStep")
        if index < len(passes):
            finished = sum(passes[:index]) + min(done, passes[index])
            label, before, of = labels[index]
            report("denoise", finished / total_steps, f"{label} {before + min(done, passes[index])}/{of}")

    counter = StepCounter(passes, on_step)
    backend.install_counter(counter)
    report("prepare", 0, "설명 해석·모델 불러오는 중 (Gemma 4 → 22B)")
    output, pipeline = clock.timed("generate", backend.generate, request, paths, lora_path)
    if [p["steps"] for p in counter.passes[:len(passes)]] != passes:
        raise SystemExit(f"DFR 잡음 제거 스텝이 예상과 다릅니다: {[p['steps'] for p in counter.passes]}")

    frames_total = int(output.num_frames)
    wanted = key_frames(frames_total)
    picked: dict[str, Any] = {}
    seen = [0]

    def on_batch(batch) -> None:
        start, count = seen[0], int(batch.shape[0])
        for name, index in wanted.items():
            if start <= index < start + count:
                picked[name] = backend.frame(batch, index - start)
        seen[0] += count
        report("decode", seen[0] / frames_total, f"프레임 복원·저장 {seen[0]}/{frames_total}")

    report("decode", 0, "프레임 복원 중 (DiffVAE)")
    video = out / "video.mp4"
    audio = clock.timed("decodeWrite", backend.encode, output, video, int(request["fps"]),
                        request.get("encode") or {}, on_batch)
    if seen[0] != frames_total or set(picked) != set(wanted):
        raise SystemExit(f"복원한 프레임 수 {seen[0]}가 파이프라인이 알린 {frames_total}와 다릅니다.")
    verified = verifier(video, frames_total, int(request["width"]), int(request["height"]))
    names = {}
    for name in wanted:
        names[name] = f"{name}.png"
        frame_saver(picked[name], out / names[name])

    seconds = {**clock.seconds, "total": clock.total()}
    result = {
        "mode": request["mode"],
        "model": {"repo": request["repo"], "revision": request["revision"], "files": request["files"],
                  "detailingLora": request["detailingLora"], "runtime": "ltx-2",
                  "sampler": {"kind": "dfr", "stageSteps": stage_steps}, **pipeline,
                  "spatialUpscalings": spatial_upscalings(request)},
        # 파이프라인에 실제로 넘긴 값. 다음 실행에서 고칠 기준이다.
        "sent": {
            "prompt": request["prompt"], "negativePrompt": None, "image": request.get("image"),
            "width": int(request["width"]), "height": int(request["height"]), "frames": frames_total,
            "fps": int(request["fps"]), "steps": total_steps, "guidance": 1.0, "seed": int(request["seed"]),
        },
        "files": {"video": "video.mp4", **names},
        "verified": verified,
        "audio": audio,
        "seconds": seconds,
        "passes": counter.passes,
        "mpsPeakBytes": backend.peak or None,
        "mpsMemory": backend.memory or None,
        "versions": backend.versions(),
    }
    Path(request["result"]).write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    report("decode", 1, "완료")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, type=Path)
    args = parser.parse_args(argv)
    # huggingface_hub·transformers가 import될 때 읽는다. 작업 안에서는 어떤 네트워크 요청도 하지 않는다.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # MPS에 없는 연산은 CPU로 돈다. 경고가 job.log에 남으므로 느려진 원인을 추적할 수 있다.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    # 공식 CLI처럼 LTX 코드의 INFO 기록을 job.log에 남긴다. 시각을 붙여 적재 단계별 시간을 읽는다.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    code = 0
    try:
        request = load_request(args.request)
        run(request, LtxBackend(request))
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else 1
        if not isinstance(error.code, int) and error.code is not None:
            print(error.code, file=sys.stderr)
    except BaseException:  # noqa: BLE001 - 아래에서 그대로 실패로 끝낸다
        traceback.print_exc()
        code = 1
    # 끝날 때 OpenImageIO 바인딩(nanobind)이 누수 경고를 수십 줄 찍어 마지막 줄의 실패 이유를 덮는다.
    # 결과 파일은 모두 닫혔으므로 인터프리터 정리를 건너뛰고 바로 끝낸다.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    sys.exit(main())
