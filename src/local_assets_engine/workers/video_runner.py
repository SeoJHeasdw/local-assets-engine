"""Generate one clip with Wan2.2 TI2V-5B through diffusers on Apple Silicon (MPS).

This file runs in the video environment (``engines/video/.venv``, made by
``scripts/setup_video.sh``), not the engine's, so it must not import
``local_assets_engine``. Top-level imports stay in the standard library: the
engine's doctor reuses ``missing_weight_files`` without torch or diffusers.

The engine writes ``request.json`` and runs this file twice, each run its own
measured stage: ``--phase denoise`` leaves the latents in ``scratch/`` and
``--phase decode`` turns them into the MP4, the first, middle and last frames,
and ``result.json``. The result echoes the prompt,
negative prompt and settings exactly as they were handed to the pipeline, so a
person can read them later and edit them for the next run.

Order keeps the 36GB machine inside its memory: the UMT5-XXL text encoder
(about 11GB in bf16) turns the prompts into embeddings and is released before
the DiT loads. The decode runs in a fresh process because releasing the DiT
inside one process left about 8.5GiB of MPS memory that the VAE could not reuse.

A model config may swap in another DiT (``transformer``: a distilled
checkpoint of the same architecture), sample it with FastVideo's DMD schedule
(``sampler``), decode in overlapping tiles (``vaeTiling``) and cap the MPS
allocator (``mpsHighWatermarkRatio``). Without those keys the run is the
model card's pipeline unchanged.

Weights are read from the local Hugging Face cache only. A 34GB download never
starts inside a measured job; docs/SETUP.md has the download command.

Usage: python video_runner.py --request video/request.json --phase denoise|decode
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable
try:
    from .model_cache import json_file, weight_files_missing
except ImportError:
    from model_cache import json_file, weight_files_missing

PROGRESS_PREFIX = "@@progress "
PROGRESS_TOTAL = 1000
# 단계 프로세스마다 한 막대. 앞 단계는 잡음 제거, 뒤 단계는 VAE 복원이 시간 대부분을 쓴다.
SPANS = {"check": (0, 5), "encode": (5, 60), "load": (60, 120), "denoise": (120, 1000),
         "vae": (0, 40), "decode": (40, 960), "write": (960, 1000)}
LATENTS = "scratch/latents.pt"
DENOISE_RECORD = "scratch/denoise.json"
REQUIRED = ("mode", "repo", "revision", "prompt", "width", "height", "frames", "fps",
            "steps", "guidance", "seed", "outputDir", "result")
COMPONENTS = ("scheduler", "text_encoder", "tokenizer", "transformer", "vae")


def report(phase: str, fraction: float, detail: str) -> None:
    low, high = SPANS[phase]
    done = low + (high - low) * max(0.0, min(1.0, fraction))
    print(PROGRESS_PREFIX + json.dumps({"done": round(done, 1), "total": PROGRESS_TOTAL, "detail": detail},
                                       ensure_ascii=False), flush=True)


def load_request(path: Path) -> dict[str, Any]:
    request = json.loads(Path(path).read_text("utf-8"))
    if missing := [key for key in REQUIRED if request.get(key) in (None, "")]:
        raise SystemExit(f"영상 요청에 {', '.join(missing)} 값이 없습니다.")
    if request["mode"] not in ("t2v", "i2v"):
        raise SystemExit("mode는 t2v 또는 i2v여야 합니다.")
    if request["mode"] == "i2v" and not Path(str(request.get("image") or "")).is_file():
        raise SystemExit("첫 프레임 이미지 파일이 없습니다.")
    if int(request["width"]) % 32 or int(request["height"]) % 32:
        raise SystemExit("가로·세로는 32의 배수여야 합니다 (VAE 16배 × 패치 2).")
    if (int(request["frames"]) - 1) % 4:
        raise SystemExit("프레임 수는 4의 배수 + 1이어야 합니다 (VAE 시간 압축 4배).")
    if (source := request.get("transformer")) and not (source.get("repo") and source.get("revision")):
        raise SystemExit("transformer에는 repo와 revision이 필요합니다.")
    if sampler := request.get("sampler"):
        steps = sampler.get("denoisingSteps") or []
        if sampler.get("kind") != "dmd" or not steps:
            raise SystemExit("sampler는 denoisingSteps가 있는 dmd만 지원합니다.")
        if any(not 0 < int(step) <= 1000 for step in steps) or any(a <= b for a, b in zip(steps, steps[1:])):
            raise SystemExit("denoisingSteps는 1000 이하에서 줄어드는 정수여야 합니다.")
        # 증류 모델은 이 스텝들에서만 배웠고 CFG 없이 한 번씩만 돈다.
        if int(request["steps"]) != len(steps) or float(request["guidance"]) != 1.0:
            raise SystemExit(f"DMD 샘플러는 {len(steps)}스텝·guidance 1.0(CFG 없음)이어야 합니다.")
    if tiling := request.get("vaeTiling"):
        tile, overlap = int(tiling.get("tile") or 0), int(tiling.get("overlap") or 0)
        if tile % 32 or overlap % 32 or not 0 < overlap < tile:
            raise SystemExit("vaeTiling의 tile·overlap은 32의 배수이고 0 < overlap < tile이어야 합니다.")
    return request


def missing_weight_files(snapshot: Path, components: tuple[str, ...] = COMPONENTS) -> list[str]:
    """Files a diffusers snapshot still lacks. An interrupted download leaves the
    small files in place, so a non-empty folder alone does not mean it is usable.
    A snapshot that only lends one component (a distilled transformer) has no
    model_index.json; pass that component alone."""
    snapshot = Path(snapshot)
    if components == COMPONENTS and json_file(snapshot / "model_index.json") is None:
        return ["model_index.json"]
    missing: list[str] = []
    for component in components:
        folder = snapshot / component
        if component == "tokenizer":
            if json_file(folder / "tokenizer.json") is None and not (
                    (folder / "spiece.model").is_file() and (folder / "spiece.model").stat().st_size > 0):
                missing.append(f"{component}/tokenizer.json")
            continue
        config = "scheduler_config.json" if component == "scheduler" else "config.json"
        if json_file(folder / config) is None:
            missing.append(f"{component}/{config}")
        if component == "scheduler":
            continue
        missing.extend(f"{component}/{name}" for name in weight_files_missing(folder))
    return missing


def mps_watermarks(request: dict[str, Any]) -> dict[str, str]:
    """Allocator limits for ``mpsHighWatermarkRatio``. Without a lower high
    watermark the allocator keeps freed buffers cached up to 1.7× the recommended
    working set and a tiled decode swaps anyway (40.7GiB on a 36GB machine). MPS
    refuses to start when the low watermark (default 1.4) is above the high one, so
    the low one keeps PyTorch's default proportion (1.4 / 1.7)."""
    if not (high := request.get("mpsHighWatermarkRatio")):
        return {}
    return {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": str(float(high)),
            "PYTORCH_MPS_LOW_WATERMARK_RATIO": str(round(float(high) * 1.4 / 1.7, 3))}


def tile_layout(size: int, tile: int, overlap: int) -> tuple[int, list[int]]:
    """Equal tiles of at most ``tile`` that cover ``size`` with ``overlap`` shared between
    neighbours: the fewest tiles, each shrunk to the smallest length that still overlaps that
    much, so no work goes into wider seams. Every tile has the same shape: diffusers' tiler
    leaves smaller edge tiles, and a 121-frame decode with four tile shapes ran out of MPS memory."""
    if size <= tile:
        return size, [0]
    count = math.ceil((size - overlap) / (tile - overlap))
    length = math.ceil((size + (count - 1) * overlap) / count)
    return length, [round(index * (size - length) / (count - 1)) for index in range(count)]


def blend_ramp(length: int, before: int, after: int) -> list[float]:
    """Weights along one axis of a tile: rise over the overlap with the previous tile, fall
    over the overlap with the next. Neighbouring ramps add up to 1 in each overlap."""
    weights = [1.0] * length
    for index in range(before):
        weights[index] = (index + 0.5) / before
    for index in range(after):
        weights[length - 1 - index] = min(weights[length - 1 - index], (index + 0.5) / after)
    return weights


def key_frames(count: int) -> dict[str, int]:
    return {"first": 0, "middle": (count - 1) // 2, "last": count - 1}


class DmdSampler:
    """FastVideo's Wan2.2 DMD sampling as the scheduler a diffusers Wan pipeline steps.

    Same arithmetic as ``fastvideo/mlx_runtime/wan22_sample.py`` @d995516d: the
    DMD steps (1000, 757, 522) index the warped training schedule of
    ``FlowMatchEulerDiscreteScheduler(shift=5)``, each step predicts
    x0 = x − σ·v, re-noises x0 to the next σ, and the last step keeps x0. The
    pipeline still owns everything else (per-token timesteps and the fixed
    first-frame latent of image-to-video). Re-noise draws continue the pipeline's
    CPU generator, as FastVideo's torch DMD stage does, so a seed reproduces.
    """

    order = 1

    def __init__(self, denoising_steps: list[int], shift: float):
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler

        self.torch = torch
        train = FlowMatchEulerDiscreteScheduler(shift=shift)  # 추론용 부분집합이 아닌 1000칸 학습 일정
        self.config = train.config
        self.train_timesteps = train.timesteps.cpu().double()
        self.train_sigmas = train.sigmas.cpu().double()
        warped = torch.cat((train.timesteps.cpu(), torch.tensor([0.0], dtype=torch.float32)))
        self.dmd_timesteps = warped[train.config.num_train_timesteps - torch.tensor(denoising_steps, dtype=torch.long)]
        self.timesteps = self.dmd_timesteps
        self.generator = None
        self._index = 0

    def sigma_for(self, timestep) -> float:
        # MPS의 argmin을 피해 CPU float64에서 가장 가까운 학습 timestep의 σ를 찾는다.
        index = int(self.torch.argmin((self.train_timesteps - float(timestep)).abs()))
        return float(self.train_sigmas[index])

    def set_timesteps(self, num_inference_steps: int, device=None, **_ignored) -> None:
        if num_inference_steps != len(self.dmd_timesteps):
            raise ValueError(f"DMD 샘플러는 {len(self.dmd_timesteps)}스텝입니다.")
        self.timesteps = self.dmd_timesteps.to(device)
        self._index = 0

    def set_begin_index(self, begin_index: int = 0) -> None:
        self._index = begin_index

    def describe(self) -> dict[str, Any]:
        return {"kind": "dmd", "timesteps": [round(float(t), 3) for t in self.dmd_timesteps],
                "sigmas": [round(self.sigma_for(t), 6) for t in self.dmd_timesteps]}

    def step(self, model_output, timestep, sample, return_dict: bool = False):
        torch = self.torch
        x0 = sample.float() - self.sigma_for(timestep) * model_output.float()
        self._index += 1
        if self._index >= len(self.timesteps):
            return (x0.to(sample.dtype),)
        sigma_next = self.sigma_for(self.timesteps[self._index])
        noise = torch.randn(sample.shape, generator=self.generator, dtype=torch.float32).to(sample.device)
        return (((1.0 - sigma_next) * x0 + sigma_next * noise).to(sample.dtype),)


class DiffusersBackend:
    """The only part that touches torch and diffusers. Tests replace it."""

    def __init__(self, request: dict[str, Any]):
        import torch

        if not torch.backends.mps.is_available():
            raise SystemExit("PyTorch MPS를 쓸 수 없습니다. Apple Silicon Mac에서 실행하세요.")
        self.torch = torch
        self.device = torch.device("mps")
        self.dtype = getattr(torch, request.get("dtype") or "bfloat16")
        self.vae_dtype = getattr(torch, request.get("vaeDtype") or "float32")
        self.repo, self.revision = request["repo"], request["revision"]
        self.transformer_source = request.get("transformer")
        self.sampler = request.get("sampler")
        self.tiling = request.get("vaeTiling")
        self.pipe = None
        self.vae = None
        self.video_processor = None
        self.peak = 0
        self.memory: dict[str, dict[str, int]] = {}

    @staticmethod
    def _snapshot(repo: str, revision: str, allow: list[str] | None = None) -> Path:
        from huggingface_hub import snapshot_download

        try:
            # 오프라인에서도 저장소 파일 목록과 대조한다. 일부만 받은 저장소는 받은 부분만 묻는다.
            return Path(snapshot_download(repo, revision=revision, local_files_only=True, allow_patterns=allow))
        except Exception as error:  # LocalEntryNotFoundError와 오프라인 오류를 한 안내로 모은다
            raise SystemExit(f"영상 모델 가중치가 없습니다: {repo}@{revision[:8]}. "
                             "docs/SETUP.md의 내려받기 명령을 먼저 실행하세요.") from error

    def snapshot(self) -> Path:
        return self._snapshot(self.repo, self.revision)

    def transformer_snapshot(self) -> Path | None:
        source = self.transformer_source
        return self._snapshot(source["repo"], source["revision"], ["transformer/*"]) if source else None

    def _load(self, cls, **components):
        return cls.from_pretrained(self.repo, revision=self.revision, local_files_only=True,
                                   torch_dtype=self.dtype, **components)

    def sample_memory(self, checkpoint: str | None = None) -> None:
        driver = int(self.torch.mps.driver_allocated_memory())
        self.peak = max(self.peak, driver)
        if checkpoint:
            # 텐서가 쥔 몫과 그 밖의 MPS 할당(커널 캐시·조각난 힙)을 단계 경계마다 나눠 남긴다.
            self.memory[checkpoint] = {"tensors": int(self.torch.mps.current_allocated_memory()), "driver": driver}

    def release(self) -> None:
        gc.collect()
        self.torch.mps.synchronize()  # 끝나지 않은 명령이 쥔 버퍼까지 놓게 한다
        self.torch.mps.empty_cache()

    def encode(self, prompt: str, negative_prompt: str | None, guidance: float, max_length: int):
        from diffusers import WanPipeline

        text = self._load(WanPipeline, transformer=None, vae=None).to(self.device)
        with self.torch.inference_mode():
            embeds, negative = text.encode_prompt(
                prompt=prompt, negative_prompt=negative_prompt, do_classifier_free_guidance=guidance > 1.0,
                num_videos_per_prompt=1, max_sequence_length=max_length, device=self.device,
            )
        self.sample_memory()
        del text
        self.release()
        self.sample_memory("encoded")
        return embeds, negative

    def load(self, mode: str) -> dict[str, Any]:
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline, WanTransformer3DModel

        # 모델 카드가 VAE만 float32로 불러온다. 복원 품질을 위해 그대로 따른다.
        vae = AutoencoderKLWan.from_pretrained(self.repo, subfolder="vae", revision=self.revision,
                                               local_files_only=True, torch_dtype=self.vae_dtype)
        components: dict[str, Any] = {"vae": vae, "text_encoder": None, "tokenizer": None}
        if source := self.transformer_source:
            # 같은 구조의 증류 DiT만 바꾼다. 문장 인코더·VAE는 원본과 같은 파일이라 원본 스냅샷을 쓴다.
            components["transformer"] = WanTransformer3DModel.from_pretrained(
                source["repo"], subfolder="transformer", revision=source["revision"],
                local_files_only=True, torch_dtype=self.dtype)
        cls = WanImageToVideoPipeline if mode == "i2v" else WanPipeline
        self.pipe = self._load(cls, **components).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        if mode == "i2v" and not self.pipe.config.expand_timesteps:
            raise SystemExit("이 모델은 첫 프레임을 latent로 넣는 방식(expand_timesteps)을 지원하지 않습니다.")
        if self.sampler:
            self.pipe.scheduler = DmdSampler(list(self.sampler["denoisingSteps"]), float(self.sampler["shift"]))
        self.vae, self.video_processor = self.pipe.vae, self.pipe.video_processor
        self.sample_memory("loaded")
        scheduler = self.pipe.scheduler
        info = {"pipeline": cls.__name__, "scheduler": type(scheduler).__name__,
                "flowShift": scheduler.config.get("flow_shift", scheduler.config.get("shift")),
                "solver": scheduler.config.get("solver_type"), "transformer": self.transformer_source,
                "vaeTiling": self.tiling}
        if isinstance(scheduler, DmdSampler):
            info["sampler"] = scheduler.describe()
        return info

    def denoise(self, request: dict[str, Any], image, embeds, negative, on_step: Callable[[int], None]):
        generator = self.torch.Generator(device="cpu").manual_seed(int(request["seed"]))
        if isinstance(self.pipe.scheduler, DmdSampler):
            # 처음 잡음을 뽑은 같은 생성기에서 다시 섞을 잡음을 이어 뽑는다.
            self.pipe.scheduler.generator = generator

        def step_end(_pipe, index, _timestep, tensors):
            self.sample_memory("firstStep" if index == 0 else None)
            on_step(index + 1)
            return tensors

        arguments = dict(
            prompt_embeds=embeds, negative_prompt_embeds=negative,
            height=int(request["height"]), width=int(request["width"]), num_frames=int(request["frames"]),
            num_inference_steps=int(request["steps"]), guidance_scale=float(request["guidance"]),
            generator=generator, output_type="latent", callback_on_step_end=step_end,
        )
        if request["mode"] == "i2v":
            arguments["image"] = image
        with self.torch.inference_mode():
            latents = self.pipe(**arguments).frames
        # 복원에는 VAE만 필요하다. DiT(bf16 약 10GB)를 먼저 내려 최대 메모리를 낮춘다.
        self.pipe.transformer = None
        self.release()
        self.sample_memory("denoised")
        return latents

    def save_latents(self, latents, path: Path) -> None:
        self.torch.save(latents.detach().to("cpu"), path)

    def load_latents(self, path: Path):
        return self.torch.load(path, map_location="cpu").to(self.device)

    def load_vae(self) -> None:
        """The decode stage's only model. A fresh process starts with an empty MPS heap."""
        if self.vae is not None:
            return
        from diffusers import AutoencoderKLWan
        from diffusers.video_processor import VideoProcessor

        self.vae = AutoencoderKLWan.from_pretrained(self.repo, subfolder="vae", revision=self.revision,
                                                    local_files_only=True, torch_dtype=self.vae_dtype).to(self.device)
        # 파이프라인과 같은 처리기(WanPipeline.__init__과 같은 배율). 복원 뒤 [-1, 1]을 [0, 1] 프레임으로 바꾼다.
        self.video_processor = VideoProcessor(vae_scale_factor=self.vae.config.scale_factor_spatial)
        self.sample_memory("vaeLoaded")

    def decode_tiles(self, z, tile_px: int, overlap_px: int):
        """Equal overlapping tiles, each moved to the CPU as soon as it is decoded, blended by
        linear ramps. Inside a tile the order is diffusers 0.40.0 ``tiled_decode``'s: frame by
        frame through ``post_quant_conv`` and the cached causal decoder, then ``unpatchify``."""
        torch, vae = self.torch, self.vae
        from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify

        scale, patch = vae.spatial_compression_ratio, vae.config.patch_size
        _, _, frames, height, width = z.shape
        tile, overlap = tile_px // scale, overlap_px // scale
        (tile_h, rows), (tile_w, cols) = tile_layout(height, tile, overlap), tile_layout(width, tile, overlap)
        out = torch.zeros((1, 3, (frames - 1) * 4 + 1, height * scale, width * scale), dtype=torch.float32)
        weight = torch.zeros((height * scale, width * scale), dtype=torch.float32)
        for row_index, top in enumerate(rows):
            for col_index, left in enumerate(cols):
                vae.clear_cache()
                chunks = []
                for k in range(frames):
                    vae._conv_idx = [0]
                    part = vae.post_quant_conv(z[:, :, k:k + 1, top:top + tile_h, left:left + tile_w])
                    chunks.append(vae.decoder(part, feat_cache=vae._feat_map, feat_idx=vae._conv_idx,
                                              first_chunk=(k == 0)))
                decoded = torch.cat(chunks, 2)
                del chunks
                if patch is not None:
                    decoded = unpatchify(decoded, patch_size=patch)
                decoded = decoded.to("cpu", torch.float32)
                vae.clear_cache()
                self.sample_memory()

                def ramp(starts, index, start, length):
                    before = starts[index - 1] + length - start if index > 0 else 0
                    after = start + length - starts[index + 1] if index + 1 < len(starts) else 0
                    return torch.tensor(blend_ramp(length * scale, before * scale, after * scale))

                w = ramp(rows, row_index, top, tile_h)[:, None] * ramp(cols, col_index, left, tile_w)[None, :]
                y, x = slice(top * scale, (top + tile_h) * scale), slice(left * scale, (left + tile_w) * scale)
                out[:, :, :, y, x] += decoded * w
                weight[y, x] += w
        return torch.clamp(out / weight, min=-1.0, max=1.0)

    def decode(self, latents):
        """Same normalization and decode as the pipeline's non-latent output path (diffusers 0.40.0)."""
        torch, vae = self.torch, self.vae
        with torch.inference_mode():
            latents = latents.to(vae.dtype)
            shape = (1, vae.config.z_dim, 1, 1, 1)
            mean = torch.tensor(vae.config.latents_mean).view(shape).to(latents.device, latents.dtype)
            inverse_std = 1.0 / torch.tensor(vae.config.latents_std).view(shape).to(latents.device, latents.dtype)
            z = latents / inverse_std + mean
            if tiling := self.tiling:
                # 겹친 띠를 섞으므로 통째 복원과 픽셀이 조금 다르다(DECISIONS "첫 측정"·FastWan 절).
                video = self.decode_tiles(z, int(tiling["tile"]), int(tiling["overlap"]))
            else:
                video = vae.decode(z, return_dict=False)[0]
            self.sample_memory("decoded")
            # 값 범위 변환(x·0.5 + 0.5, 자르기)은 CPU에서 해도 같은 값이다. 121프레임이면 1.3GB짜리 사본이 여럿이라
            # MPS에서 하면 복원 직후 메모리 상한을 넘었다.
            frames = self.video_processor.postprocess_video(video.to("cpu"), output_type="np")[0]
        return to_bytes(frames)

    def versions(self) -> dict[str, str]:
        import diffusers
        import transformers

        return {"python": platform.python_version(), "torch": self.torch.__version__,
                "diffusers": diffusers.__version__, "transformers": transformers.__version__}


def to_bytes(frames):
    """[0, 1] float frames as 8-bit, computed in place: the same values as
    ``(np.clip(frames, 0, 1) * 255).round().astype(np.uint8)`` without two full float copies."""
    import numpy as np

    np.clip(frames, 0.0, 1.0, out=frames)
    np.multiply(frames, 255.0, out=frames)
    np.round(frames, out=frames)
    return frames.astype(np.uint8)


def write_video(frames, path: Path, fps: int, encode: dict[str, Any]) -> dict[str, Any]:
    import imageio_ffmpeg
    import numpy as np

    height, width = frames.shape[1:3]
    writer = imageio_ffmpeg.write_frames(
        str(path), (width, height), fps=fps, codec=encode.get("codec", "libx264"), quality=None,
        pix_fmt_out=encode.get("pixelFormat", "yuv420p"), macro_block_size=16,
        output_params=["-crf", str(encode.get("crf", 16)), "-preset", str(encode.get("preset", "slow")),
                       "-movflags", "+faststart"],
    )
    writer.send(None)
    for frame in frames:
        writer.send(np.ascontiguousarray(frame))
    writer.close()
    return verify_video(path, len(frames), width, height)


def verify_video(path: Path, frames: int, width: int, height: int) -> dict[str, Any]:
    """Decode what was written. The encoder can exit cleanly and still leave a truncated MP4."""
    import imageio_ffmpeg

    size = path.stat().st_size if path.is_file() else 0
    if not size:
        raise SystemExit("MP4가 저장되지 않았습니다. 저장 공간과 쓰기 권한을 확인하세요.")
    try:
        reader = imageio_ffmpeg.read_frames(str(path))
        meta = next(reader)
        reader.close()
        decoded, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    except (RuntimeError, StopIteration, OSError) as error:
        raise SystemExit(f"저장한 MP4를 디코드할 수 없습니다. 저장 공간을 확인하세요. ({error})") from error
    if tuple(meta["size"]) != (width, height) or decoded != frames:
        raise SystemExit(f"저장한 MP4가 요청과 다릅니다: {meta['size'][0]}×{meta['size'][1]}·{decoded}프레임 "
                         f"(요청 {width}×{height}·{frames}프레임)")
    return {"frames": decoded, "width": width, "height": height, "bytes": size}


def save_frame(frame, path: Path) -> None:
    from PIL import Image

    Image.fromarray(frame).save(path)


class Clock:
    def __init__(self):
        self.started = time.perf_counter()
        self.seconds: dict[str, float] = {}

    def timed(self, name: str, fn, *args):
        begin = time.perf_counter()
        value = fn(*args)
        self.seconds[name] = round(time.perf_counter() - begin, 3)
        return value

    def total(self) -> float:
        return round(time.perf_counter() - self.started, 3)


def run_denoise(request: dict[str, Any], backend) -> dict[str, Any]:
    """Prompt → latents in ``scratch/``, with what the pipeline received and how long it took."""
    out = Path(request["outputDir"])
    (out / "scratch").mkdir(parents=True, exist_ok=True)
    clock = Clock()

    report("check", 0, "가중치 확인 중")
    missing = missing_weight_files(backend.snapshot())
    if request.get("transformer"):
        missing += missing_weight_files(backend.transformer_snapshot(), ("transformer",))
    if missing:
        raise SystemExit("영상 모델 가중치가 다 받아지지 않았습니다: " + ", ".join(missing[:4])
                         + ". docs/SETUP.md의 내려받기 명령을 다시 실행하면 이어서 받습니다.")

    prompt = request["prompt"]
    negative_prompt = request.get("negativePrompt") or None
    guidance = float(request["guidance"])
    report("encode", 0, "설명 해석 중 (UMT5)")
    embeds, negative = clock.timed("encode", backend.encode, prompt, negative_prompt, guidance,
                                   int(request.get("maxSequenceLength") or 512))

    report("load", 0, "영상 모델 불러오는 중")
    pipeline = clock.timed("load", backend.load, request["mode"])

    image = None
    if request["mode"] == "i2v":
        from PIL import Image

        with Image.open(request["image"]) as source:
            image = source.convert("RGB")
        if image.size != (int(request["width"]), int(request["height"])):
            raise SystemExit(f"첫 프레임 크기 {image.size}가 요청 크기와 다릅니다. 엔진이 먼저 맞춰야 합니다.")

    steps = int(request["steps"])
    step_times: list[float] = []
    last = [time.perf_counter()]

    def on_step(done: int) -> None:
        now = time.perf_counter()
        step_times.append(round(now - last[0], 3))
        last[0] = now
        report("denoise", done / steps, f"잡음 제거 {done}/{steps}")

    report("denoise", 0, f"잡음 제거 0/{steps}")
    last[0] = time.perf_counter()
    latents = clock.timed("denoise", backend.denoise, request, image, embeds, negative, on_step)
    backend.save_latents(latents, out / LATENTS)

    record = {
        "mode": request["mode"],
        "model": {"repo": request["repo"], "revision": request["revision"],
                  "dtype": request.get("dtype"), "vaeDtype": request.get("vaeDtype"),
                  "mpsWatermarks": mps_watermarks(request) or None, **pipeline},
        # 파이프라인에 실제로 넘긴 값. 다음 실행에서 고칠 기준이다.
        "sent": {
            "prompt": prompt, "negativePrompt": negative_prompt, "image": request.get("image"),
            "width": int(request["width"]), "height": int(request["height"]), "frames": int(request["frames"]),
            "fps": int(request["fps"]), "steps": steps, "guidance": guidance, "seed": int(request["seed"]),
            "maxSequenceLength": int(request.get("maxSequenceLength") or 512),
        },
        "seconds": {**clock.seconds, "denoiseStage": clock.total()},
        "stepSeconds": step_times,
        "mpsPeakBytes": backend.peak or None,
        "mpsMemory": getattr(backend, "memory", None) or None,
    }
    (out / DENOISE_RECORD).write_text(json.dumps(record, ensure_ascii=False, indent=2), "utf-8")
    report("denoise", 1, f"잡음 제거 {steps}/{steps}")
    return record


def run_decode(request: dict[str, Any], backend, *, writer: Callable = write_video,
               frame_saver: Callable = save_frame) -> dict[str, Any]:
    """Latents from ``run_denoise`` → MP4, key frames and ``result.json``."""
    out = Path(request["outputDir"])
    record_path = out / DENOISE_RECORD
    if not record_path.is_file() or not (out / LATENTS).is_file():
        raise SystemExit("잡음 제거 단계의 결과(scratch/latents.pt)가 없습니다. 영상을 처음부터 다시 만드세요.")
    record = json.loads(record_path.read_text("utf-8"))
    clock = Clock()

    report("vae", 0, "VAE 불러오는 중")
    clock.timed("vaeLoad", backend.load_vae)
    latents = backend.load_latents(out / LATENTS)

    report("decode", 0, "프레임 복원 중 (VAE)")
    frames = clock.timed("decode", backend.decode, latents)

    report("write", 0, "MP4 저장 중")
    begin = time.perf_counter()
    video = out / "video.mp4"
    verified = writer(frames, video, int(request["fps"]), request.get("encode") or {})
    names = {}
    for name, index in key_frames(len(frames)).items():
        names[name] = f"{name}.png"
        frame_saver(frames[index], out / names[name])
    clock.seconds["write"] = round(time.perf_counter() - begin, 3)

    seconds = {**record["seconds"], **clock.seconds, "decodeStage": clock.total()}
    seconds["total"] = round(seconds["denoiseStage"] + seconds["decodeStage"], 3)
    result = {
        **record,
        "sent": {**record["sent"], "frames": len(frames)},
        "files": {"video": "video.mp4", **names},
        # 저장한 파일을 다시 디코드해 확인한 프레임 수·크기. 확인하지 못하면 이 결과를 쓰지 않는다.
        "verified": verified,
        "seconds": seconds,
        "mpsPeakBytes": max(record.get("mpsPeakBytes") or 0, backend.peak or 0) or None,
        "mpsMemory": {**(record.get("mpsMemory") or {}), **(getattr(backend, "memory", None) or {})} or None,
        "versions": backend.versions(),
    }
    Path(request["result"]).write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    report("write", 1, "완료")
    return result


def run(request: dict[str, Any], backend, *, writer: Callable = write_video,
        frame_saver: Callable = save_frame) -> dict[str, Any]:
    """Both phases in one process (tests, hand runs). The engine runs them as two stages."""
    run_denoise(request, backend)
    return run_decode(request, backend, writer=writer, frame_saver=frame_saver)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--phase", choices=("denoise", "decode", "all"), default="all")
    args = parser.parse_args(argv)
    # huggingface_hub이 import될 때 읽는다. 작업 안에서는 어떤 네트워크 요청도 하지 않는다.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # MPS에 없는 연산은 CPU로 돈다. 경고가 job.log에 남으므로 느려진 원인을 추적할 수 있다.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    request = load_request(args.request)
    for name, value in mps_watermarks(request).items():
        # torch가 MPS를 처음 쓰기 전에 읽는다. 상한을 넘으면 스왑 대신 메모리 부족으로 멈춘다.
        # 출력 값은 바꾸지 않는다.
        os.environ[name] = value
    backend = DiffusersBackend(request)
    if args.phase == "denoise":
        run_denoise(request, backend)
    elif args.phase == "decode":
        run_decode(request, backend)
    else:
        run(request, backend)


if __name__ == "__main__":
    sys.exit(main())
