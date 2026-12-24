"""Generate one clip with MiniMax H3 through diffusers' Modular pipeline on Apple Silicon (MPS).

This file runs in the H3 environment (``engines/minimax-h3/.venv``, made by
``scripts/setup_h3.sh``), not the engine's, so it must not import
``local_assets_engine``. Top-level imports stay in the standard library: the
engine's doctor reuses ``missing_files`` without torch or diffusers.

H3 generates picture and stereo sound together. The released checkpoint is
guidance-distilled (one forward pass per step, no negative prompt) and runs the
diffusers workflow ``t2va`` (prompt only) or ``fl2va`` (first frame + prompt)
against the ``transformer/`` partition; ``transformer_ref/`` (``ref2va``) is
never loaded and need not be downloaded.

The transformer (61.7GB in bf16) and the Qwen3-VL-32B conditioner (62.1GB)
do not fit in memory together, so the engine runs this file three times, each
run its own measured stage:

- ``--phase encode``: the conditioner reads the prompt (and the first frame),
  is released, and the video VAE encodes the first frame. Leaves
  ``scratch/condition.pt``.
- ``--phase denoise``: the transformer denoises video and audio rows together.
  Leaves ``scratch/latents.pt``.
- ``--phase decode``: the video and audio VAEs decode, and the MP4 (H.264 with
  AAC sound), the first, middle and last frames and ``result.json`` are written.

Each phase runs the pipeline's own blocks for that part of the workflow
unchanged, so the frames are the ones a single ``pipe(...)`` call would give
for the same seed: the request's generator is only drawn from in the denoise
blocks, and the keyframe VAE encode uses its own fixed generator.

A request with ``stepLora`` runs HyperFlow (Video Rebirth's 8-step distillation of
H3, the ``hyperflow-h3`` package at a pinned commit): its LoRA goes onto the
transformer and its two blocks replace the timestep and denoiser blocks. Text
encoding, layout, the Euler update and decoding stay the official ones.

Weights are read from the local Hugging Face cache only; docs/SETUP.md has the
download command. The snapshot is pinned to a commit in ``config/presets.json``.

Usage: python h3_runner.py --request video/request.json --phase encode|denoise|decode
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import platform
import sys
import threading
import time
import traceback
import wave
from pathlib import Path
from typing import Any, Callable
try:
    from .model_cache import json_file, valid_safetensors, weight_files_missing
    from .video_runner import Clock, key_frames, save_frame, to_bytes, verify_video
except ImportError:
    from model_cache import json_file, valid_safetensors, weight_files_missing
    from video_runner import Clock, key_frames, save_frame, to_bytes, verify_video

PROGRESS_PREFIX = "@@progress "
PROGRESS_TOTAL = 1000
# 단계 프로세스마다 한 막대.
SPANS = {"check": (0, 20), "text": (20, 700), "keyframe": (700, 1000),
         "load": (0, 60), "denoise": (60, 1000),
         "vae": (0, 40), "decode": (40, 900), "write": (900, 1000)}
CONDITION = "scratch/condition.pt"
LATENTS = "scratch/latents.pt"
ENCODE_RECORD = "scratch/encode.json"
DENOISE_RECORD = "scratch/denoise.json"
REQUIRED = ("mode", "repo", "revision", "prompt", "width", "height", "frames", "fps", "steps",
            "seed", "outputDir", "result")
# t2va·fl2va가 읽는 구성요소. transformer_ref/(ref2va)는 받지 않는다.
WEIGHT_COMPONENTS = ("text_encoder", "transformer", "vae", "audio_vae")
CONFIG_FILES = ("modular_model_index.json", "scheduler/scheduler_config.json",
                "audio_scheduler/scheduler_config.json", "tokenizer/tokenizer.json",
                "processor/preprocessor_config.json")
SIZE_MULTIPLE = 32  # VAE 16배 × 패치 2
FPS = 24
# VAE가 17프레임을 5칸으로 묶는다. 길이는 17n+5 프레임, 5~15초(120~360프레임)만 된다.
FRAME_PERIOD, FRAME_OFFSET = 17, 5
MIN_FRAMES, MAX_FRAMES = 124, 345
# HyperFlow LoRA의 시그마 격자는 9점(모델 계산 8번) 하나다. 다른 스텝 수로는 배우지 않았다.
HYPERFLOW_STEPS = 9


def report(phase: str, fraction: float, detail: str) -> None:
    low, high = SPANS[phase]
    done = low + (high - low) * max(0.0, min(1.0, fraction))
    print(PROGRESS_PREFIX + json.dumps({"done": round(done, 1), "total": PROGRESS_TOTAL, "detail": detail},
                                       ensure_ascii=False), flush=True)


def snapshot_dir(cache: Path, repo: str, revision: str) -> Path:
    return Path(cache) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def missing_files(snapshot: Path) -> list[str]:
    """Files the pinned snapshot still lacks for ``t2va``/``fl2va``, judged by the files themselves
    (safetensors header and payload length), so an interrupted download is not taken as complete."""
    snapshot = Path(snapshot)
    missing = [name for name in CONFIG_FILES if json_file(snapshot / name) is None]
    for component in WEIGHT_COMPONENTS:
        folder = snapshot / component
        if json_file(folder / "config.json") is None:
            missing.append(f"{component}/config.json")
        missing.extend(f"{component}/{name}" for name in weight_files_missing(folder))
    return missing


def missing_lora(snapshot: Path, lora: dict[str, Any]) -> list[str]:
    """The step LoRA's file, if the pinned snapshot lacks it or holds it cut short."""
    path = Path(snapshot) / lora["file"]
    return [] if path.is_file() and valid_safetensors(path) else [lora["file"]]


def valid_frames(frames: int) -> bool:
    return MIN_FRAMES <= frames <= MAX_FRAMES and (frames - FRAME_OFFSET) % FRAME_PERIOD == 0


def load_request(path: Path) -> dict[str, Any]:
    request = json.loads(Path(path).read_text("utf-8"))
    if missing := [key for key in REQUIRED if request.get(key) in (None, "")]:
        raise SystemExit(f"영상 요청에 {', '.join(missing)} 값이 없습니다.")
    if request["mode"] not in ("t2v", "i2v"):
        raise SystemExit("mode는 t2v 또는 i2v여야 합니다.")
    if request["mode"] == "i2v" and not Path(str(request.get("image") or "")).is_file():
        raise SystemExit("첫 프레임 이미지 파일이 없습니다.")
    if int(request["width"]) % SIZE_MULTIPLE or int(request["height"]) % SIZE_MULTIPLE:
        raise SystemExit(f"가로·세로는 {SIZE_MULTIPLE}의 배수여야 합니다.")
    if not valid_frames(int(request["frames"])):
        raise SystemExit(f"프레임 수는 {FRAME_PERIOD}n+{FRAME_OFFSET} 꼴의 {MIN_FRAMES}~{MAX_FRAMES}여야 합니다 "
                         "(24fps 5~15초).")
    if int(request["fps"]) != FPS:
        raise SystemExit(f"MiniMax H3는 {FPS}fps로만 만듭니다.")
    if not 2 <= int(request["steps"]) <= 100:
        raise SystemExit("steps는 2~100이어야 합니다.")
    if lora := request.get("stepLora"):
        if not all(lora.get(key) for key in ("repo", "revision", "file")):
            raise SystemExit("stepLora에는 repo·revision·file이 있어야 합니다.")
        if int(request["steps"]) != HYPERFLOW_STEPS:
            raise SystemExit(f"HyperFlow의 steps는 {HYPERFLOW_STEPS}(모델 계산 {HYPERFLOW_STEPS - 1}번)로 고정입니다.")
    return request


def workflow(request: dict[str, Any]) -> str:
    return "fl2va" if request["mode"] == "i2v" else "t2va"


class H3Backend:
    """The only part that touches torch and diffusers. Tests replace it."""

    def __init__(self, request: dict[str, Any]):
        import torch

        if not torch.backends.mps.is_available():
            raise SystemExit("PyTorch MPS를 쓸 수 없습니다. Apple Silicon Mac에서 실행하세요.")
        if request.get("stepLora") and not all(map(importlib.util.find_spec, ("peft", "hyperflow_h3"))):
            raise SystemExit("HyperFlow 로더가 H3 환경에 없습니다. scripts/setup_h3.sh를 다시 실행하세요.")
        self.torch = torch
        self.request = request
        self.device = torch.device("mps")
        self.peak = 0
        self.memory: dict[str, dict[str, int]] = {}
        self.adaln: dict[str, int] | None = None
        self.held_adaln: list | None = None
        self.hyperflow: dict[str, Any] | None = None
        # 적재 중의 최대치도 잡도록 0.5초마다 드라이버 할당을 잰다.
        self._stop = threading.Event()
        threading.Thread(target=self._sample_forever, daemon=True).start()

    def _sample_forever(self) -> None:
        while not self._stop.wait(0.5):
            self.peak = max(self.peak, int(self.torch.mps.driver_allocated_memory()))

    def sample_memory(self, checkpoint: str | None = None) -> None:
        driver = int(self.torch.mps.driver_allocated_memory())
        self.peak = max(self.peak, driver)
        if checkpoint:
            self.memory[checkpoint] = {"tensors": int(self.torch.mps.current_allocated_memory()), "driver": driver}

    def snapshot(self) -> Path:
        from huggingface_hub.constants import HF_HUB_CACHE

        return snapshot_dir(Path(HF_HUB_CACHE), self.request["repo"], self.request["revision"])

    def lora_path(self) -> Path | None:
        from huggingface_hub.constants import HF_HUB_CACHE

        if not (lora := self.request.get("stepLora")):
            return None
        return snapshot_dir(Path(HF_HUB_CACHE), lora["repo"], lora["revision"]) / lora["file"]

    def _pipeline(self, part: str, names: list[str], before_move: Callable | None = None):
        """A pipeline of this part's blocks (the workflow's own blocks, unchanged) with ``names`` loaded.
        ``before_move(pipe)`` runs after loading and before the move to MPS."""
        from diffusers.modular_pipelines import MiniMaxH3Blocks, SequentialPipelineBlocks

        blocks = MiniMaxH3Blocks().get_workflow(workflow(self.request))
        if part == "denoise" and self.request.get("stepLora"):
            from hyperflow_h3 import read_metadata, swap_hyperflow_blocks

            # 로더가 나중에 격자를 넣는 pipe.blocks는 이 diffusers에서 복사본이다. 가중치 파일의 격자를 처음부터 준다.
            blocks = swap_hyperflow_blocks(blocks, sigmas=read_metadata(self.lora_path()).sigmas)
        prefixes = {"text": ("before_encode", "text_encoder"), "keyframe": ("vae_encoder",),
                    "denoise": ("denoise.",), "decode": ("decode.",)}[part]
        chosen = {name: block for name, block in blocks.sub_blocks.items() if name.startswith(prefixes)}
        if not chosen:
            raise SystemExit(f"diffusers의 MiniMax H3 {workflow(self.request)} 흐름에 {part} 블록이 없습니다.")
        snapshot = self.snapshot()
        pipe = SequentialPipelineBlocks.from_blocks_dict(chosen).init_pipeline(str(snapshot))
        # 저장소 이름 대신 고정 커밋의 로컬 스냅샷에서 읽는다(작업 안에서는 네트워크를 쓰지 않는다).
        # dtype은 diffusers 문서의 예와 같이 모든 구성요소에 bfloat16을 준다.
        pipe.load_components(names=names, pretrained_model_name_or_path=str(snapshot), revision=None,
                             dtype=self.torch.bfloat16)
        # load_components는 실패를 경고로만 남긴다. 빠진 구성요소로 계속 돌지 않게 여기서 멈춘다.
        expected = [spec.name for spec in pipe.blocks.expected_components]
        if absent := [name for name in dict.fromkeys(expected) if getattr(pipe, name, None) is None]:
            raise SystemExit(f"MiniMax H3 구성요소를 불러오지 못했습니다: {', '.join(absent)}. job.log의 경고를 보세요.")
        if before_move:
            before_move(pipe)
        pipe.to(self.device)
        return pipe

    def free(self) -> None:
        """Returns MPS memory once the caller has dropped its last pipeline reference (``del pipe``)."""
        gc.collect()
        self.torch.mps.empty_cache()

    def encode_text(self, prompt: str, image, width: int, height: int) -> dict[str, Any]:
        pipe = self._pipeline("text", ["text_encoder", "tokenizer", "processor"])
        self.sample_memory("textLoaded")
        with self.torch.inference_mode():
            if image is None:
                # t2va는 크기를 잡음 제거 단계의 배치 블록이 정한다.
                values = pipe(prompt=prompt, output=["prompt_embeds", "text_token_tags"])
                values.update(height=height, width=width)
            else:
                # fl2va는 앞 블록이 첫 프레임을 크기에 맞추고, 문장 인코더가 그 프레임도 읽는다.
                values = pipe(prompt=prompt, image=image, height=height, width=width,
                              output=["prompt_embeds", "text_token_tags", "height", "width",
                                      "keyframes", "keyframe_anchors"])
        self.sample_memory("textEncoded")
        # 32B 인코더를 내려야 다음 VAE(첫 프레임)·다음 단계가 메모리를 쓴다. 이 함수가 마지막 참조를 쥐고 있다.
        del pipe
        self.free()
        self.sample_memory("textReleased")
        return values

    def encode_keyframes(self, keyframes) -> list:
        pipe = self._pipeline("keyframe", ["vae"])
        with self.torch.inference_mode():
            latents = pipe(keyframes=keyframes, output="condition_latents")
        self.sample_memory("keyframeEncoded")
        del pipe
        self.free()
        return latents

    def save(self, values: dict[str, Any], path: Path) -> None:
        def cpu(value):
            if isinstance(value, self.torch.Tensor):
                return value.detach().to("cpu")
            if isinstance(value, (list, tuple)):
                return type(value)(cpu(item) for item in value)
            return value

        self.torch.save({key: cpu(value) for key, value in values.items() if key != "keyframes"}, path)

    def load(self, path: Path) -> dict[str, Any]:
        return self.torch.load(path, map_location="cpu", weights_only=False)

    def load_transformer(self) -> Any:
        def prepare(pipe) -> None:
            if self.request.get("stepLora"):
                self.load_step_lora(pipe)
            self.hold_adaln(pipe)

        pipe = self._pipeline("denoise", ["transformer", "scheduler", "audio_scheduler"], before_move=prepare)
        self.sample_memory("transformerLoaded")
        self.install_adaln_tables()
        return pipe

    def load_step_lora(self, pipe) -> None:
        """Puts the HyperFlow LoRA (kept as its own layers, as its authors run it) and its endpoint embedder on the
        transformer, and its sigma grid on the timestep block. The adapter has no AdaLN keys."""
        from hyperflow_h3 import load_hyperflow_lora

        meta = load_hyperflow_lora(pipe, self.lora_path())
        if len(meta.sigmas or ()) != HYPERFLOW_STEPS:
            raise SystemExit(f"HyperFlow 가중치의 시그마 격자가 {len(meta.sigmas or ())}점입니다(예상 {HYPERFLOW_STEPS}).")
        self.hyperflow = {"version": meta.version, "gate": meta.gate, "rank": meta.lora_rank,
                          "sigmas": list(meta.sigmas), "baseRevision": meta.base_model_revision}

    def hold_adaln(self, pipe) -> None:
        """Keeps every block's AdaLN projection on the CPU while the rest of the transformer moves to MPS.

        Uploaded together, the projections share MPS heaps with the other weights, and dropping them later freed
        their tensors (24.6GiB) but no driver memory. ``install_adaln_tables`` uploads them one block at a time."""
        blocks = pipe.transformer.transformer_blocks
        self.held_adaln = [block.adaln_proj for block in blocks]

        class Pending(self.torch.nn.Module):
            def forward(self, temb):  # noqa: ARG002
                raise RuntimeError("AdaLN 표를 만들기 전에 트랜스포머가 불렸습니다.")

        for block in blocks:
            block.adaln_proj = Pending()

    def install_adaln_tables(self) -> None:
        """Replaces every block's AdaLN projection (13B of the 33B weights) by its outputs for this run's steps.

        The projection reads only the timestep embedding, and the step's distinct timesteps are fixed by the
        timestep block before the loop starts. Once that block has run, each block's own ``adaln_proj`` is moved to
        MPS and called on the same embedding the transformer computes from the same timestep tensor in its forward,
        the results are kept per step, and the projection is dropped. The loop then reads the kept outputs for its
        step. Same calls on the same device, same inputs, so the same values (latents compared bit for bit,
        DECISIONS); it keeps about 26GB free for the activations of long clips.
        """
        from contextlib import nullcontext

        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep
        from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3LoopDenoiser
        from diffusers.models.modeling_utils import get_parameter_dtype

        torch, backend, step = self.torch, self, [0]
        timesteps_block, denoiser_block = MiniMaxH3SetTimestepsStep, MiniMaxH3LoopDenoiser
        if hyperflow := bool(self.request.get("stepLora")):
            # HyperFlow의 두 블록은 공식 블록을 상속해 __call__을 새로 쓴다. 실제로 도는 쪽을 감싼다.
            from hyperflow_h3 import HyperFlowLoopDenoiser, HyperFlowSetTimestepsStep

            timesteps_block, denoiser_block = HyperFlowSetTimestepsStep, HyperFlowLoopDenoiser

        class AdaLNTable(torch.nn.Module):
            def __init__(self, rows: list):
                super().__init__()
                self.rows = rows

            def forward(self, temb):  # noqa: ARG002 - 미리 계산한 값이 이 temb의 결과다
                return self.rows[step[0]]

        set_timesteps, denoiser = timesteps_block.__call__, denoiser_block.__call__

        def tabulate(block, components, state):
            components, state = set_timesteps(block, components, state)
            transformer = components.transformer
            blocks = transformer.transformer_blocks
            embeddings = []
            for unique_timesteps, *endpoint, _ in state.get("row_timestep_plan"):
                # MiniMaxH3Transformer3DModel.forward의 2번과 같은 계산이다. HyperFlow의 시간 임베딩은 스텝의
                # 도착 시각(endpoint)도 읽으므로 그 블록처럼 부르기 전에 넘긴다.
                temb = transformer.time_proj(unique_timesteps)
                embedder = transformer.time_embedder
                with embedder.endpoint_context(endpoint[0]) if hyperflow else nullcontext():
                    embeddings.append(embedder(temb.to(get_parameter_dtype(embedder))))
            held, backend.held_adaln = backend.held_adaln, None
            for index, item in enumerate(blocks):
                projection = held[index].to(backend.device)
                held[index] = None
                item.adaln_proj = AdaLNTable([projection(temb) for temb in embeddings])
                del projection
            backend.free()
            backend.adaln = {"steps": len(embeddings), "blocks": len(blocks)}
            backend.sample_memory("adalnTabulated")
            return components, state

        def denoise_step(block, components, block_state, i, t):
            step[0] = int(i)
            return denoiser(block, components, block_state, i, t)

        timesteps_block.__call__ = tabulate
        denoiser_block.__call__ = denoise_step

    def schedule_shift(self, pipe) -> dict[str, Any]:
        # 엔진 meta의 scheduler·flowShift 칸(Wan과 같은 이름). 소리는 따로 한 스케줄러로 돈다.
        return {"scheduler": type(pipe.scheduler).__name__, "flowShift": pipe.scheduler.config.get("shift"),
                "audioFlowShift": pipe.audio_scheduler.config.get("shift")}

    def install_counter(self, on_step: Callable[[int], None]) -> None:
        """Counts finished steps at the scheduler update, the last block of each loop iteration."""
        from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3LoopSchedulerStep

        original = MiniMaxH3LoopSchedulerStep.__call__
        torch = self.torch

        def counted(block, components, block_state, i, t):
            result = original(block, components, block_state, i, t)
            torch.mps.synchronize()  # 스텝 시간이 비동기 큐가 아닌 실제 계산을 재도록
            on_step(int(i) + 1)
            return result

        MiniMaxH3LoopSchedulerStep.__call__ = counted

    def denoise(self, pipe, condition: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
        torch = self.torch
        generator = torch.Generator().manual_seed(int(request["seed"]))
        names = ["latents", "audio_latents", "num_frames", "height", "width"]
        inputs = {key: condition[key] for key in ("prompt_embeds", "text_token_tags", "height", "width")}
        if "condition_latents" in condition:
            inputs.update(condition_latents=condition["condition_latents"],
                          keyframe_anchors=condition["keyframe_anchors"])
        inputs["prompt_embeds"] = inputs["prompt_embeds"].to(self.device)
        if not request.get("stepLora"):  # HyperFlow의 격자는 가중치 파일에 있고 스텝 수를 받지 않는다
            inputs["num_inference_steps"] = int(request["steps"])
        with torch.inference_mode():
            values = pipe(**inputs, num_frames=int(request["frames"]), generator=generator, output=names)
        self.sample_memory("denoised")
        return values

    def decode(self, latents: dict[str, Any]):
        pipe = self._pipeline("decode", ["vae", "audio_vae"])
        self.sample_memory("vaeLoaded")
        with self.torch.inference_mode():
            values = pipe(latents=latents["latents"].to(self.device),
                          audio_latents=latents["audio_latents"].to(self.device),
                          output_type="np", output=["videos", "audio", "sampling_rate"])
        self.sample_memory("decoded")
        return values["videos"][0], values["audio"][0].float().cpu().numpy(), int(values["sampling_rate"])

    def versions(self) -> dict[str, str]:
        import diffusers
        import transformers

        versions = {"python": platform.python_version(), "torch": self.torch.__version__,
                    "diffusers": diffusers.__version__, "transformers": transformers.__version__}
        if self.request.get("stepLora"):
            import hyperflow_h3
            import peft

            versions.update(hyperflow=hyperflow_h3.__version__, peft=peft.__version__)
        return versions


def write_wav(samples, rate: int, path: Path) -> None:
    """``(channels, samples)`` floats in [-1, 1] as 16-bit PCM."""
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0).T * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as file:
        file.setnchannels(pcm.shape[1])
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(pcm.tobytes())


def write_video(frames, audio_path: Path | None, path: Path, fps: int, encode: dict[str, Any]) -> dict[str, Any]:
    import imageio_ffmpeg
    import numpy as np

    height, width = frames.shape[1:3]
    writer = imageio_ffmpeg.write_frames(
        str(path), (width, height), fps=fps, codec=encode.get("codec", "libx264"), quality=None,
        pix_fmt_out=encode.get("pixelFormat", "yuv420p"), macro_block_size=16,
        output_params=["-crf", str(encode.get("crf", 16)), "-preset", str(encode.get("preset", "slow")),
                       "-movflags", "+faststart", *(["-b:a", "256k", "-shortest"] if audio_path else [])],
        audio_path=str(audio_path) if audio_path else None, audio_codec="aac" if audio_path else None,
    )
    writer.send(None)
    for frame in frames:
        writer.send(np.ascontiguousarray(frame))
    writer.close()
    return verify_video(path, len(frames), width, height)


def first_frame(request: dict[str, Any]):
    if request["mode"] != "i2v":
        return None
    from PIL import Image

    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    if image.size != (int(request["width"]), int(request["height"])):
        raise SystemExit(f"첫 프레임 크기 {image.size}가 요청 크기와 다릅니다. 엔진이 먼저 맞춰야 합니다.")
    return image


def run_encode(request: dict[str, Any], backend) -> dict[str, Any]:
    """Prompt (and first frame) → ``scratch/condition.pt``."""
    out = Path(request["outputDir"])
    (out / "scratch").mkdir(parents=True, exist_ok=True)
    clock = Clock()

    report("check", 0, "가중치 확인 중")
    missing = missing_files(backend.snapshot())
    if lora := request.get("stepLora"):
        missing += missing_lora(backend.lora_path().parent, lora)
    if missing:
        raise SystemExit("영상 모델 가중치가 다 받아지지 않았습니다: " + ", ".join(missing[:4])
                         + ". docs/SETUP.md의 내려받기 명령을 다시 실행하면 이어서 받습니다.")
    image = first_frame(request)
    width, height = int(request["width"]), int(request["height"])

    report("text", 0, "설명 해석 중 (Qwen3-VL 32B 불러오는 중)")
    values = clock.timed("textEncode", backend.encode_text, request["prompt"], image, width, height)
    if (int(values["width"]), int(values["height"])) != (width, height):
        raise SystemExit(f"파이프라인이 크기를 {values['width']}×{values['height']}로 바꿨습니다(요청 {width}×{height}).")
    if image is not None:
        report("keyframe", 0, "첫 프레임 인코딩 중 (VAE)")
        values["condition_latents"] = clock.timed("keyframeEncode", backend.encode_keyframes, values["keyframes"])
    backend.save(values, out / CONDITION)

    record = {
        "mode": request["mode"],
        "seconds": {**clock.seconds, "encodeStage": clock.total()},
        "textTokens": int(values["prompt_embeds"].shape[1]),
        "mpsPeakBytes": backend.peak or None,
        "mpsMemory": backend.memory or None,
    }
    (out / ENCODE_RECORD).write_text(json.dumps(record, ensure_ascii=False, indent=2), "utf-8")
    report("keyframe", 1, "설명 해석 완료")
    return record


def run_denoise(request: dict[str, Any], backend) -> dict[str, Any]:
    """``scratch/condition.pt`` → ``scratch/latents.pt``."""
    out = Path(request["outputDir"])
    if not (out / CONDITION).is_file() or not (out / ENCODE_RECORD).is_file():
        raise SystemExit("설명 해석 단계의 결과(scratch/condition.pt)가 없습니다. 영상을 처음부터 다시 만드세요.")
    encoded = json.loads((out / ENCODE_RECORD).read_text("utf-8"))
    condition = backend.load(out / CONDITION)
    clock = Clock()

    report("load", 0, "영상 모델 불러오는 중 (33B)")
    pipe = clock.timed("load", backend.load_transformer)
    # num_inference_steps는 0을 포함한 시그마 격자 점의 수라 모델 계산은 한 번 적다.
    evaluations = int(request["steps"]) - 1
    step_times: list[float] = []
    last = [time.perf_counter()]

    def on_step(done: int) -> None:
        now = time.perf_counter()
        step_times.append(round(now - last[0], 3))
        last[0] = now
        if done == 1:
            backend.sample_memory("firstStep")
        report("denoise", done / evaluations, f"잡음 제거 {done}/{evaluations}")

    backend.install_counter(on_step)
    report("denoise", 0, f"잡음 제거 0/{evaluations}")
    last[0] = time.perf_counter()
    latents = clock.timed("denoise", backend.denoise, pipe, condition, request)
    if len(step_times) != evaluations:
        raise SystemExit(f"잡음 제거 스텝 수 {len(step_times)}가 예상 {evaluations}와 다릅니다.")
    if int(latents["num_frames"]) != int(request["frames"]):
        raise SystemExit(f"파이프라인이 프레임 수를 {latents['num_frames']}로 바꿨습니다(요청 {request['frames']}).")
    shifts = backend.schedule_shift(pipe)
    backend.save({"latents": latents["latents"], "audio_latents": latents["audio_latents"]}, out / LATENTS)

    record = {
        **encoded,
        "model": {"repo": request["repo"], "revision": request["revision"], "runtime": "minimax-h3",
                  "pipeline": "MiniMaxH3ModularPipeline", "workflow": workflow(request),
                  "transformer": "transformer", "dtype": "bfloat16", **shifts,
                  "sampler": request.get("sampler"),
                  # 얹은 LoRA의 저장소·커밋·파일과 파일 머리말에서 읽은 격자·혼합 값.
                  "stepLora": {**lora, **(getattr(backend, "hyperflow", None) or {})}
                  if (lora := request.get("stepLora")) else None},
        # 파이프라인에 실제로 넘긴 값. 다음 실행에서 고칠 기준이다.
        "sent": {
            "prompt": request["prompt"], "negativePrompt": None, "image": request.get("image"),
            "width": int(request["width"]), "height": int(request["height"]), "frames": int(request["frames"]),
            "fps": int(request["fps"]), "steps": int(request["steps"]), "guidance": 1.0,
            "seed": int(request["seed"]),
        },
        "seconds": {**encoded["seconds"], **clock.seconds, "denoiseStage": clock.total()},
        "stepSeconds": step_times,
        # 블록마다 미리 계산한 AdaLN 출력(스텝 수 × 블록 수). 투영 가중치는 내렸다.
        "adalnTables": getattr(backend, "adaln", None),
        "mpsPeakBytes": max(encoded.get("mpsPeakBytes") or 0, backend.peak or 0) or None,
        "mpsMemory": {**(encoded.get("mpsMemory") or {}), **backend.memory} or None,
    }
    (out / DENOISE_RECORD).write_text(json.dumps(record, ensure_ascii=False, indent=2), "utf-8")
    report("denoise", 1, f"잡음 제거 {evaluations}/{evaluations}")
    return record


def run_decode(request: dict[str, Any], backend, *, writer: Callable = write_video,
               frame_saver: Callable = save_frame) -> dict[str, Any]:
    """``scratch/latents.pt`` → MP4 with sound, key frames and ``result.json``."""
    out = Path(request["outputDir"])
    if not (out / LATENTS).is_file() or not (out / DENOISE_RECORD).is_file():
        raise SystemExit("잡음 제거 단계의 결과(scratch/latents.pt)가 없습니다. 영상을 처음부터 다시 만드세요.")
    record = json.loads((out / DENOISE_RECORD).read_text("utf-8"))
    latents = backend.load(out / LATENTS)
    clock = Clock()

    report("vae", 0, "VAE 불러오는 중")
    report("decode", 0, "프레임·소리 복원 중 (VAE)")
    frames, audio, rate = clock.timed("decode", backend.decode, latents)
    frames = to_bytes(frames)
    if len(frames) != int(request["frames"]):
        raise SystemExit(f"복원한 프레임 수 {len(frames)}가 요청 {request['frames']}와 다릅니다.")

    report("write", 0, "MP4 저장 중")
    begin = time.perf_counter()
    audio_path = out / "scratch" / "audio.wav"
    write_wav(audio, rate, audio_path)
    video = out / "video.mp4"
    verified = writer(frames, audio_path, video, int(request["fps"]), request.get("encode") or {})
    names = {}
    for name, index in key_frames(len(frames)).items():
        names[name] = f"{name}.png"
        frame_saver(frames[index], out / names[name])
    clock.seconds["write"] = round(time.perf_counter() - begin, 3)

    seconds = {**record["seconds"], **clock.seconds, "decodeStage": clock.total()}
    seconds["total"] = round(seconds["encodeStage"] + seconds["denoiseStage"] + seconds["decodeStage"], 3)
    result = {
        **record,
        "files": {"video": "video.mp4", **names},
        # 저장한 파일을 다시 디코드해 확인한 프레임 수·크기. 확인하지 못하면 이 결과를 쓰지 않는다.
        "verified": verified,
        "audio": {"sampleRate": rate, "channels": int(audio.shape[0]),
                  "seconds": round(audio.shape[-1] / rate, 3)},
        "seconds": seconds,
        "mpsPeakBytes": max(record.get("mpsPeakBytes") or 0, backend.peak or 0) or None,
        "mpsMemory": {**(record.get("mpsMemory") or {}), **backend.memory} or None,
        "versions": backend.versions(),
    }
    Path(request["result"]).write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    report("write", 1, "완료")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("encode", "denoise", "decode"))
    args = parser.parse_args(argv)
    # huggingface_hub·transformers가 import될 때 읽는다. 작업 안에서는 어떤 네트워크 요청도 하지 않는다.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # MPS에 없는 연산은 CPU로 돈다. 경고가 job.log에 남으므로 느려진 원인을 추적할 수 있다.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    code = 0
    try:
        request = load_request(args.request)
        backend = H3Backend(request)
        {"encode": run_encode, "denoise": run_denoise, "decode": run_decode}[args.phase](request, backend)
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else 1
        if not isinstance(error.code, int) and error.code is not None:
            print(error.code, file=sys.stderr)
    except BaseException:  # noqa: BLE001 - 아래에서 그대로 실패로 끝낸다
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    sys.exit(main())
