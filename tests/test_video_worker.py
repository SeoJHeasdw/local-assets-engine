import json
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from local_assets_engine.workers import video_runner as worker


def fake_snapshot(root: Path, *, skip: str | None = None) -> Path:
    """The file layout of a diffusers snapshot with small valid weight files."""
    files = {
        "model_index.json": "{}",
        "scheduler/scheduler_config.json": "{}",
        "tokenizer/tokenizer.json": "{}",
        "text_encoder/config.json": "{}",
        "text_encoder/model.safetensors.index.json": json.dumps({"weight_map": {
            "a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        "text_encoder/model-00001-of-00002.safetensors": "",
        "text_encoder/model-00002-of-00002.safetensors": "",
        "transformer/config.json": "{}",
        "transformer/diffusion_pytorch_model.safetensors.index.json": json.dumps({"weight_map": {
            "a": "diffusion_pytorch_model-00001-of-00001.safetensors"}}),
        "transformer/diffusion_pytorch_model-00001-of-00001.safetensors": "",
        "vae/config.json": "{}",
        "vae/diffusion_pytorch_model.safetensors": "",
    }
    for name, text in files.items():
        if name == skip:
            continue
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".safetensors"):
            header = json.dumps({"fixture": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
        else:
            path.write_text(text)
    return root


class FakeBackend:
    """Stands in for DiffusersBackend: same calls, numpy frames, no model."""

    def __init__(self, snapshot: Path, transformer: Path | None = None):
        self._snapshot = snapshot
        self._transformer = transformer or snapshot
        self.peak = 4_000_000_000
        self.calls: list[tuple] = []

    def snapshot(self) -> Path:
        return self._snapshot

    def transformer_snapshot(self) -> Path:
        return self._transformer

    def encode(self, prompt, negative_prompt, guidance, max_length):
        self.calls.append(("encode", prompt, negative_prompt, guidance, max_length))
        return "embeds", "negative"

    def load(self, mode):
        self.calls.append(("load", mode))
        return {"pipeline": "FakePipeline", "scheduler": "FakeScheduler", "flowShift": 5.0}

    def denoise(self, request, image, embeds, negative, on_step):
        self.calls.append(("denoise", request["mode"], None if image is None else image.size))
        for step in range(request["steps"]):
            on_step(step + 1)
        return {"frames": request["frames"], "height": request["height"], "width": request["width"]}

    def save_latents(self, latents, path):
        path.write_text(json.dumps(latents))

    def load_latents(self, path):
        return json.loads(path.read_text())

    def load_vae(self):
        self.calls.append(("load_vae",))

    def decode(self, latents):
        frames, height, width = latents["frames"], latents["height"], latents["width"]
        video = np.zeros((frames, height, width, 3), np.uint8)
        video[:, :, :, 0] = np.linspace(0, 255, frames, dtype=np.uint8)[:, None, None]
        return video

    def versions(self):
        return {"python": "test"}


def fake_writer(frames, path, fps, encode):
    path.write_bytes(b"mp4:" + json.dumps({"frames": len(frames), "fps": fps, **encode}).encode())


def request(tmp_path: Path, **overrides) -> dict:
    return {
        "mode": "t2v", "repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "revision": "b" * 40,
        "dtype": "bfloat16", "vaeDtype": "float32", "prompt": "a fox runs. the camera pans left.",
        "negativePrompt": "blurry", "image": None, "width": 64, "height": 32, "frames": 9, "fps": 24,
        "steps": 3, "guidance": 5.0, "seed": 42, "maxSequenceLength": 512,
        "encode": {"crf": 16}, "outputDir": str(tmp_path / "out"), "result": str(tmp_path / "out/result.json"),
        **overrides,
    }


def test_request_rules_follow_the_vae_and_patch_sizes(tmp_path):
    path = tmp_path / "request.json"
    for bad, message in (({"width": 48}, "32의 배수"), ({"frames": 10}, "4의 배수"),
                         ({"mode": "i2v", "image": str(tmp_path / "none.png")}, "첫 프레임"),
                         ({"prompt": ""}, "prompt")):
        path.write_text(json.dumps(request(tmp_path, **bad)))
        with pytest.raises(SystemExit, match=message):
            worker.load_request(path)
    path.write_text(json.dumps(request(tmp_path)))
    assert worker.load_request(path)["frames"] == 9


DMD = {"sampler": {"kind": "dmd", "denoisingSteps": [1000, 757, 522], "shift": 5.0}, "steps": 3, "guidance": 1.0}


def test_distilled_requests_keep_their_steps_without_cfg_and_tiles_stay_on_the_vae_grid(tmp_path):
    path = tmp_path / "request.json"
    for bad, message in (({**DMD, "steps": 4}, "3스텝"), ({**DMD, "guidance": 5.0}, "CFG"),
                         ({**DMD, "sampler": {**DMD["sampler"], "denoisingSteps": [757, 1000, 522]}}, "줄어드는"),
                         ({"vaeTiling": {"tile": 512, "overlap": 100}}, "32의 배수"),
                         ({"vaeTiling": {"tile": 512, "overlap": 512}}, "overlap"),
                         ({"transformer": {"repo": "FastVideo/FastWan"}}, "revision")):
        path.write_text(json.dumps(request(tmp_path, **bad)))
        with pytest.raises(SystemExit, match=message):
            worker.load_request(path)
    path.write_text(json.dumps(request(tmp_path, **DMD, vaeTiling={"tile": 704, "overlap": 320})))
    assert worker.load_request(path)["sampler"]["kind"] == "dmd"


def test_equal_tiles_cover_the_frame_with_exactly_the_requested_overlap():
    # 1280×704는 latent 80×44. 기본 704px·겹침 320px이면 높이 전체를 덮는 40×44 세로 띠 3개라 가로 이음매가 없다.
    assert worker.tile_layout(80, 44, 20) == (40, [0, 20, 40])
    assert worker.tile_layout(44, 44, 20) == (44, [0])
    # 512px·겹침 128px이면 가로 32×3, 세로 26×2 한 가지 모양이다.
    assert worker.tile_layout(80, 32, 8) == (32, [0, 24, 48])
    assert worker.tile_layout(44, 32, 8) == (26, [0, 18])
    assert worker.tile_layout(18, 32, 8) == (18, [0])  # 타일보다 작으면 통째
    for size in range(9, 200):
        length, starts = worker.tile_layout(size, 32, 8)
        assert length <= 32 and starts[0] == 0 and starts[-1] + length == size
        assert all(8 <= a + length - b for a, b in zip(starts, starts[1:]))


def test_blend_ramps_add_up_to_one_where_tiles_overlap():
    falling, rising = worker.blend_ramp(10, 0, 4), worker.blend_ramp(10, 4, 0)
    assert [a + b for a, b in zip(falling[6:], rising[:4])] == [1.0] * 4
    assert min(falling) > 0 and falling[:6] == [1.0] * 6


def test_a_high_watermark_brings_the_low_one_under_it():
    assert worker.mps_watermarks({}) == {}
    assert worker.mps_watermarks({"mpsHighWatermarkRatio": 1.0}) == {
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.824"}


def test_a_borrowed_transformer_snapshot_needs_only_its_own_weights(tmp_path):
    lent = tmp_path / "lent"
    (lent / "transformer").mkdir(parents=True)
    (lent / "transformer/config.json").write_text("{}")
    assert worker.missing_weight_files(lent, ("transformer",)) == ["transformer/*.safetensors"]
    backend = FakeBackend(fake_snapshot(tmp_path / "snapshot"), transformer=lent)
    transformer = {"repo": "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers", "revision": "c" * 40}
    with pytest.raises(SystemExit, match="transformer/"):
        worker.run(request(tmp_path, transformer=transformer), backend, writer=fake_writer)
    assert backend.calls == []
    # 원본 파이프라인만 쓰는 요청은 빌려 온 스냅샷을 보지 않는다.
    worker.run(request(tmp_path), backend, writer=fake_writer)


def test_partial_downloads_name_the_missing_weight_files(tmp_path):
    assert worker.missing_weight_files(fake_snapshot(tmp_path / "full")) == []
    missing = worker.missing_weight_files(
        fake_snapshot(tmp_path / "part", skip="transformer/diffusion_pytorch_model-00001-of-00001.safetensors"))
    assert missing == ["transformer/diffusion_pytorch_model-00001-of-00001.safetensors"]
    assert worker.missing_weight_files(tmp_path / "nothing") == ["model_index.json"]


def test_run_echoes_what_the_pipeline_received_and_keeps_key_frames(tmp_path, capsys):
    backend = FakeBackend(fake_snapshot(tmp_path / "snapshot"))
    result = worker.run(request(tmp_path), backend, writer=fake_writer)

    saved = json.loads((tmp_path / "out/result.json").read_text())
    assert saved == result
    assert result["sent"]["prompt"] == "a fox runs. the camera pans left."
    assert result["sent"]["negativePrompt"] == "blurry"
    assert result["sent"]["frames"] == 9 and result["sent"]["seed"] == 42
    assert backend.calls[0] == ("encode", "a fox runs. the camera pans left.", "blurry", 5.0, 512)
    assert set(result["seconds"]) == {"encode", "load", "denoise", "denoiseStage", "vaeLoad", "decode", "write",
                                      "decodeStage", "total"}
    assert len(result["stepSeconds"]) == 3
    assert result["mpsPeakBytes"] == 4_000_000_000
    out = tmp_path / "out"
    assert (out / "video.mp4").read_bytes().startswith(b"mp4:")
    # 첫·가운데·끝 프레임을 따로 남긴다. 끝 프레임은 이어 만들기의 시작점이 된다.
    reds = [np.asarray(Image.open(out / f"{name}.png"))[0, 0, 0] for name in ("first", "middle", "last")]
    assert reds[0] == 0 and reds[2] == 255 and 0 < reds[1] < 255

    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(worker.PROGRESS_PREFIX)]
    events = [json.loads(line[len(worker.PROGRESS_PREFIX):]) for line in lines]
    # 단계 프로세스마다 막대 하나: 잡음 제거가 끝까지 찬 뒤 복원이 0부터 다시 찬다.
    split = next(index for index, event in enumerate(events) if event["detail"] == "VAE 불러오는 중")
    for phase in (events[:split], events[split:]):
        done = [event["done"] for event in phase]
        assert done == sorted(done) and done[-1] == worker.PROGRESS_TOTAL


def test_the_two_phases_meet_only_through_the_scratch_files(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="latents"):
        worker.run_decode(request(tmp_path), FakeBackend(fake_snapshot(tmp_path / "snapshot")), writer=fake_writer)
    record = worker.run_denoise(request(tmp_path), FakeBackend(fake_snapshot(tmp_path / "snapshot")))
    assert (out / worker.LATENTS).is_file() and not (out / "video.mp4").exists()
    # 복원은 새 프로세스처럼 모델 없이 시작한 백엔드에서 VAE만 올린다.
    fresh = FakeBackend(fake_snapshot(tmp_path / "snapshot"))
    result = worker.run_decode(request(tmp_path), fresh, writer=fake_writer)
    assert fresh.calls == [("load_vae",)]
    assert result["sent"] == record["sent"] and result["stepSeconds"] == record["stepSeconds"]
    assert result["seconds"]["total"] == round(result["seconds"]["denoiseStage"] + result["seconds"]["decodeStage"], 3)
    assert json.loads((out / "result.json").read_text()) == result


def test_image_mode_checks_the_first_frame_size(tmp_path):
    image = tmp_path / "input.png"
    Image.new("RGB", (64, 32), "red").save(image)
    backend = FakeBackend(fake_snapshot(tmp_path / "snapshot"))
    worker.run(request(tmp_path, mode="i2v", image=str(image)), backend, writer=fake_writer)
    assert ("denoise", "i2v", (64, 32)) in backend.calls

    Image.new("RGB", (60, 32), "red").save(image)
    with pytest.raises(SystemExit, match="크기"):
        worker.run(request(tmp_path, mode="i2v", image=str(image)), backend, writer=fake_writer)


def test_missing_weights_stop_before_any_model_loads(tmp_path):
    backend = FakeBackend(fake_snapshot(tmp_path / "snapshot", skip="vae/diffusion_pytorch_model.safetensors"))
    with pytest.raises(SystemExit, match="SETUP"):
        worker.run(request(tmp_path), backend, writer=fake_writer)
    assert backend.calls == []


VIDEO_PYTHON = Path(__file__).resolve().parents[1] / "engines/video/.venv/bin/python"


@pytest.mark.skipif(not VIDEO_PYTHON.exists(), reason="영상 환경이 설치되지 않았다")
def test_saved_video_is_decoded_before_it_counts_as_written(tmp_path):
    import subprocess
    import sys

    script = f"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'src')!r})
from local_assets_engine.workers.video_runner import write_video, verify_video
frames = np.zeros((5, 64, 64, 3), dtype=np.uint8)
path = Path({str(tmp_path)!r}) / "ok.mp4"
print(write_video(frames, path, 8, {{"preset": "ultrafast"}}))
broken = path.with_name("broken.mp4")
broken.write_bytes(path.read_bytes()[:1024])
try:
    verify_video(broken, 5, 64, 64)
except SystemExit as error:
    print("REFUSED", error)
"""
    done = subprocess.run([str(VIDEO_PYTHON), "-c", script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "'frames': 5" in done.stdout and "'width': 64" in done.stdout
    assert "REFUSED 저장한 MP4" in done.stdout


@pytest.mark.skipif(not VIDEO_PYTHON.exists(), reason="영상 환경이 설치되지 않았다")
def test_dmd_sampler_matches_fastvideo_wan22_schedule_and_updates():
    import subprocess

    # 기대값은 diffusers를 거치지 않고 FastVideo의 식으로 따로 계산한다:
    # t = 1000·5s/(1+4s), s = step/1000, σ = t/1000, x0 = x − σ·v, 다음 σ로 다시 섞고 끝은 x0.
    script = f"""
import sys, torch
sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'src')!r})
from local_assets_engine.workers.video_runner import DmdSampler
steps = [1000, 757, 522]
sampler = DmdSampler(steps, 5.0)
sampler.set_timesteps(3, device="cpu")
sigmas = [5 * (s / 1000) / (1 + 4 * (s / 1000)) for s in steps]
assert torch.allclose(sampler.timesteps.double(), torch.tensor(sigmas, dtype=torch.float64) * 1000, atol=1e-3)
assert [round(value, 4) for value in sampler.describe()["sigmas"]] == [round(value, 4) for value in sigmas]
sampler.generator = torch.Generator().manual_seed(9)
replay = torch.Generator().manual_seed(9)
x = torch.randn(1, 4, 2, 3, 3, generator=torch.Generator().manual_seed(1))
for index, t in enumerate(sampler.timesteps):
    v = torch.full_like(x, 0.25 * (index + 1))
    out = sampler.step(v, t, x, return_dict=False)[0]
    x0 = x - sigmas[index] * v
    if index < 2:
        expected = (1 - sigmas[index + 1]) * x0 + sigmas[index + 1] * torch.randn(x.shape, generator=replay)
    else:
        expected = x0
    assert torch.allclose(out, expected, atol=1e-5), index
    x = out
try:
    sampler.set_timesteps(50)
except ValueError:
    print("OK")
"""
    done = subprocess.run([str(VIDEO_PYTHON), "-c", script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("OK")


def test_in_place_frame_packing_matches_the_float_expression():
    frames = np.random.default_rng(5).normal(0.5, 0.6, (3, 8, 8, 3)).astype(np.float32)
    frames[0, 0, 0] = [0.5 / 255, 254.5 / 255, 1.0]
    expected = (np.clip(frames, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    assert worker.to_bytes(frames.copy()).tobytes() == expected.tobytes()
