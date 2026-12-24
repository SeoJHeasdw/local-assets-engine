import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from local_assets_engine.presets import find_video_model, load_presets
from local_assets_engine.workers import h3_runner as worker

H3_PYTHON = Path(__file__).resolve().parents[1] / "engines/minimax-h3/.venv/bin/python"


def model() -> dict:
    return find_video_model(load_presets(), "minimax-h3")


def write_weight(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"fixture": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)


def fake_snapshot(root: Path, *, skip: str | None = None) -> Path:
    """The pinned H3 snapshot's t2va/fl2va part with small valid files (no transformer_ref/)."""
    snapshot = worker.snapshot_dir(root, model()["repo"], model()["revision"])
    for name in worker.CONFIG_FILES:
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).write_text("{}")
    for component in worker.WEIGHT_COMPONENTS:
        (snapshot / component).mkdir(parents=True, exist_ok=True)
        (snapshot / component / "config.json").write_text("{}")
        if f"{component}/model.safetensors" != skip:
            write_weight(snapshot / component / "model.safetensors")
    return snapshot


def fake_lora(snapshot: Path, lora: dict) -> Path:
    """The step LoRA's snapshot next to H3's in the same fake cache."""
    path = worker.snapshot_dir(snapshot.parents[2], lora["repo"], lora["revision"]) / lora["file"]
    write_weight(path)
    return path


class FakeH3Backend:
    """Stands in for H3Backend: the same calls, numpy frames, no model. Saves with JSON instead of torch."""

    def __init__(self, snapshot: Path):
        self._snapshot = snapshot
        self.peak = 60_000_000_000
        self.memory = {}
        self.calls: list[tuple] = []
        self.on_step = None
        self.adaln = None

    def snapshot(self):
        return self._snapshot

    def lora_path(self):
        return fake_lora(self._snapshot, find_video_model(load_presets(), "minimax-h3-hyperflow")["stepLora"])

    def sample_memory(self, checkpoint=None):
        if checkpoint:
            self.memory[checkpoint] = {"tensors": 1, "driver": 2}

    def encode_text(self, prompt, image, width, height):
        self.calls.append(("text", prompt, None if image is None else image.size))
        values = {"prompt_embeds": np.zeros((1, 7, 4)), "text_token_tags": [1] * 7, "height": height, "width": width}
        if image is not None:
            values.update(keyframes=[image], keyframe_anchors=["start"])
        return values

    def encode_keyframes(self, keyframes):
        self.calls.append(("keyframe", len(keyframes)))
        return [[0.5]]

    def save(self, values, path):
        def plain(value):
            return value.tolist() if isinstance(value, np.ndarray) else value

        path.write_text(json.dumps({key: plain(value) for key, value in values.items() if key != "keyframes"}))

    def load(self, path):
        return json.loads(path.read_text())

    def load_transformer(self):
        self.calls.append(("load",))
        self.adaln = {"steps": 4, "blocks": 50}
        return "pipe"

    def schedule_shift(self, pipe):
        return {"scheduler": "FlowMatchEulerDiscreteScheduler", "flowShift": 12.0, "audioFlowShift": 3.0}

    def install_counter(self, on_step):
        self.on_step = on_step

    def denoise(self, pipe, condition, request):
        self.calls.append(("denoise", sorted(condition), int(request["steps"]), int(request["seed"])))
        for step in range(int(request["steps"]) - 1):
            self.on_step(step + 1)
        # 가짜 latent에 크기를 담아 복원 단계가 같은 크기의 프레임을 낸다.
        size = [int(request["frames"]), int(request["height"]), int(request["width"])]
        return {"latents": size, "audio_latents": [2.0], "num_frames": int(request["frames"]),
                "height": request["height"], "width": request["width"]}

    def decode(self, latents):
        self.calls.append(("decode", sorted(latents)))
        count, height, width = latents["latents"]
        frames = np.zeros((count, height, width, 3), dtype=np.float32)
        for index in range(count):
            frames[index, :, :, 0] = index / (count - 1)
        return frames, np.zeros((2, 32000 * 5), dtype=np.float32), 32000

    def versions(self):
        return {"python": "test"}


def fake_writer(frames, audio_path, path, fps, encode):
    assert audio_path.is_file()
    path.write_bytes(b"mp4:" + json.dumps({"frames": len(frames), "fps": fps, **encode}).encode())
    return {"frames": len(frames), "width": frames.shape[2], "height": frames.shape[1], "bytes": path.stat().st_size}


def request(tmp_path: Path, **overrides) -> dict:
    m = model()
    return {
        "mode": "t2v", "repo": m["repo"], "revision": m["revision"],
        "prompt": "a fox runs through snow. the camera pans left.", "image": None,
        "width": 64, "height": 32, "frames": 124, "fps": 24, "steps": 5, "seed": 7, "encode": {"crf": 16},
        "outputDir": str(tmp_path / "out"), "result": str(tmp_path / "out/result.json"), **overrides,
    }


def save(tmp_path: Path, value: dict) -> Path:
    path = tmp_path / "request.json"
    path.write_text(json.dumps(value))
    return path


def run_all(req: dict, backend) -> dict:
    worker.run_encode(req, backend)
    worker.run_denoise(req, backend)
    return worker.run_decode(req, backend, writer=fake_writer)


def test_request_rules_follow_the_vae_grid_and_the_five_to_fifteen_seconds(tmp_path):
    assert worker.load_request(save(tmp_path, request(tmp_path)))["frames"] == 124
    assert [n for n in range(100, 400) if worker.valid_frames(n)] == list(range(124, 346, 17))
    for change, message in (
        ({"width": 80}, "32의 배수"),
        ({"frames": 121}, "17n\\+5"),
        ({"frames": 107}, "17n\\+5"),
        ({"frames": 362}, "17n\\+5"),
        ({"fps": 30}, "24fps"),
        ({"steps": 1}, "steps"),
        ({"mode": "v2v"}, "mode"),
        ({"mode": "i2v", "image": str(tmp_path / "missing.png")}, "첫 프레임"),
        ({"seed": None}, "seed"),
    ):
        with pytest.raises(SystemExit, match=message):
            worker.load_request(save(tmp_path, request(tmp_path, **change)))


def test_three_phases_echo_what_the_pipeline_received_and_keep_sound(tmp_path, capsys):
    backend = FakeH3Backend(fake_snapshot(tmp_path / "hub"))
    result = run_all(request(tmp_path), backend)

    assert json.loads((tmp_path / "out/result.json").read_text()) == result
    assert result["sent"] == {
        "prompt": "a fox runs through snow. the camera pans left.", "negativePrompt": None, "image": None,
        "width": 64, "height": 32, "frames": 124, "fps": 24, "steps": 5, "guidance": 1.0, "seed": 7}
    assert result["model"]["runtime"] == "minimax-h3" and result["model"]["workflow"] == "t2va"
    assert (result["model"]["flowShift"], result["model"]["audioFlowShift"]) == (12.0, 3.0)
    # 시그마 격자 점 5개 = 모델 계산 4번.
    assert len(result["stepSeconds"]) == 4
    assert {"textEncode", "encodeStage", "load", "denoise", "denoiseStage", "decode", "write", "decodeStage",
            "total"} <= set(result["seconds"])
    assert result["audio"] == {"sampleRate": 32000, "channels": 2, "seconds": 5.0}
    assert result["textTokens"] == 7 and "firstStep" in result["mpsMemory"]
    # AdaLN 투영을 스텝별 출력으로 바꿔 두었는지(스텝 수 × 블록 수)가 결과에 남는다.
    assert result["adalnTables"] == {"steps": 4, "blocks": 50}
    # 프롬프트만이면 첫 프레임 VAE 인코딩을 하지 않는다.
    assert [call[0] for call in backend.calls] == ["text", "load", "denoise", "decode"]
    assert backend.calls[2][1] == ["height", "prompt_embeds", "text_token_tags", "width"]
    out = tmp_path / "out"
    with open(out / "scratch/audio.wav", "rb") as wav:
        assert wav.read(4) == b"RIFF"
    reds = [np.asarray(Image.open(out / f"{name}.png"))[0, 0, 0] for name in ("first", "middle", "last")]
    assert reds[0] == 0 and reds[-1] == 255

    for phase_lines in capsys.readouterr().out.split(worker.PROGRESS_PREFIX + '{"done": 0.0')[1:]:
        done = [json.loads(line[len(worker.PROGRESS_PREFIX):])["done"]
                for line in (worker.PROGRESS_PREFIX + '{"done": 0.0' + phase_lines).splitlines()
                if line.startswith(worker.PROGRESS_PREFIX)]
        assert done == sorted(done)


def test_image_mode_encodes_the_first_frame_and_hands_its_latents_on(tmp_path):
    image = tmp_path / "input.png"
    Image.new("RGB", (64, 32), "red").save(image)
    backend = FakeH3Backend(fake_snapshot(tmp_path / "hub"))
    result = run_all(request(tmp_path, mode="i2v", image=str(image)), backend)
    assert result["model"]["workflow"] == "fl2va" and result["sent"]["image"] == str(image)
    assert [call[0] for call in backend.calls] == ["text", "keyframe", "load", "denoise", "decode"]
    assert backend.calls[0][2] == (64, 32)
    assert {"condition_latents", "keyframe_anchors"} <= set(backend.calls[3][1])
    # 엔진이 크기를 맞춘 그림만 받는다. 파이프라인이 몰래 늘이지 않게 한다.
    Image.new("RGB", (60, 32), "red").save(image)
    with pytest.raises(SystemExit, match="크기"):
        worker.run_encode(request(tmp_path, mode="i2v", image=str(image)), backend)


def test_later_phases_need_the_earlier_scratch_files(tmp_path):
    backend = FakeH3Backend(fake_snapshot(tmp_path / "hub"))
    with pytest.raises(SystemExit, match="condition.pt"):
        worker.run_denoise(request(tmp_path), backend)
    with pytest.raises(SystemExit, match="latents.pt"):
        worker.run_decode(request(tmp_path), backend, writer=fake_writer)


def test_missing_weights_stop_before_any_model_loads(tmp_path):
    snapshot = fake_snapshot(tmp_path / "hub", skip="transformer/model.safetensors")
    backend = FakeH3Backend(snapshot)
    with pytest.raises(SystemExit, match="SETUP"):
        worker.run_encode(request(tmp_path), backend)
    assert backend.calls == []
    assert worker.missing_files(snapshot) == ["transformer/*.safetensors"]
    # 이름만 있고 끝까지 받지 못한 파일도 없는 것으로 본다.
    (snapshot / "transformer/model.safetensors").write_bytes(b"\x10\0\0\0\0\0\0\0{}")
    assert worker.missing_files(snapshot) == ["transformer/model.safetensors"]


def test_hyperflow_runs_eight_evaluations_and_records_the_lora(tmp_path):
    lora = find_video_model(load_presets(), "minimax-h3-hyperflow")["stepLora"]
    backend = FakeH3Backend(fake_snapshot(tmp_path / "hub"))
    result = run_all(request(tmp_path, steps=9, stepLora=lora, sampler={"kind": "hyperflow"}), backend)
    assert len(result["stepSeconds"]) == 8 and result["sent"]["steps"] == 9
    assert result["model"]["stepLora"] == lora and result["model"]["sampler"] == {"kind": "hyperflow"}
    assert run_all(request(tmp_path), FakeH3Backend(fake_snapshot(tmp_path / "hub")))["model"]["stepLora"] is None

    for change, message in (({"steps": 50}, "9"), ({"stepLora": {"repo": "a/b"}, "steps": 9}, "revision")):
        with pytest.raises(SystemExit, match=message):
            worker.load_request(save(tmp_path, request(tmp_path, **{"stepLora": lora, **change})))


def test_a_missing_or_cut_lora_stops_before_any_model_loads(tmp_path):
    lora = find_video_model(load_presets(), "minimax-h3-hyperflow")["stepLora"]
    backend = FakeH3Backend(fake_snapshot(tmp_path / "hub"))
    path = backend.lora_path()
    assert worker.missing_lora(path.parent, lora) == []
    path.write_bytes(path.read_bytes()[:-1])
    assert worker.missing_lora(path.parent, lora) == [lora["file"]]
    backend.lora_path = lambda: path
    with pytest.raises(SystemExit, match=lora["file"]):
        worker.run_encode(request(tmp_path, steps=9, stepLora=lora), backend)
    assert backend.calls == []


def test_the_engine_config_matches_the_worker_grid():
    m = model()
    assert (m["frameMultiple"], m["frameOffset"], m["minFrames"], m["maxFrames"]) == (
        worker.FRAME_PERIOD, worker.FRAME_OFFSET, worker.MIN_FRAMES, worker.MAX_FRAMES)
    assert m["sizeMultiple"] == worker.SIZE_MULTIPLE and m["fps"] == worker.FPS
    assert find_video_model(load_presets(), "minimax-h3-hyperflow")["steps"] == worker.HYPERFLOW_STEPS


@pytest.mark.skipif(not H3_PYTHON.exists(), reason="MiniMax H3 환경이 설치되지 않았다")
def test_the_pinned_hyperflow_loader_has_the_seams_the_worker_uses():
    script = """
import inspect
from diffusers.modular_pipelines import MiniMaxH3Blocks
from hyperflow_h3 import (DEFAULT_SIGMAS_8STEP, HyperFlowLoopDenoiser, HyperFlowSetTimestepsStep, TwoTimeEmbedder,
                          swap_hyperflow_blocks)
for flow in ("t2va", "fl2va"):
    blocks = swap_hyperflow_blocks(MiniMaxH3Blocks().get_workflow(flow), sigmas=DEFAULT_SIGMAS_8STEP).sub_blocks
    step = blocks["denoise.set_timesteps"]
    print(type(step).__name__, step.num_steps, step.sigmas_source,
          type(blocks["denoise.denoise"].sub_blocks["denoiser"]).__name__)
# 표를 만드는 자리: 두 블록이 __call__을 새로 쓰고, 계획의 원소가 (시각, 도착 시각, 인덱스)다.
print("__call__" in vars(HyperFlowSetTimestepsStep) and "__call__" in vars(HyperFlowLoopDenoiser)
      and "timestep, endpoint, timestep_indices = entry" in inspect.getsource(HyperFlowLoopDenoiser.__call__)
      and "with embedder.endpoint_context(endpoint):" in inspect.getsource(HyperFlowLoopDenoiser.__call__)
      and hasattr(TwoTimeEmbedder, "endpoint_context"))
"""
    done = subprocess.run([str(H3_PYTHON), "-I", "-c", script], capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.strip().split("\n")
    assert lines[:2] == ["HyperFlowSetTimestepsStep 8 user HyperFlowLoopDenoiser"] * 2
    assert lines[2] == "True"


@pytest.mark.skipif(not H3_PYTHON.exists(), reason="MiniMax H3 환경이 설치되지 않았다")
def test_the_pinned_diffusers_has_the_blocks_the_worker_splits_and_counts():
    script = f"""
import sys
sys.path.insert(0, {str(Path(worker.__file__).parent)!r})
import h3_runner
from diffusers.modular_pipelines import MiniMaxH3Blocks
from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3DenoiseStep, MiniMaxH3LoopSchedulerStep
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MiniMaxH3ModularPipeline
for flow in ("t2va", "fl2va"):
    print(flow, sorted(MiniMaxH3Blocks().get_workflow(flow).sub_blocks))
# 실행기가 스텝을 세는 자리: 루프의 마지막 블록이 스케줄러 갱신이다.
print(MiniMaxH3DenoiseStep.block_classes[-1] is MiniMaxH3LoopSchedulerStep)
pipe = MiniMaxH3ModularPipeline()
print(pipe.fps, pipe.min_duration, pipe.max_duration)
# AdaLN 표가 기대는 고정 버전의 코드: 시간 임베딩 계산, 블록의 adaln_proj 호출, 루프가 스텝 번호로 읽는 계획.
import inspect
from diffusers.models.transformers import transformer_minimax_h3 as model
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep
from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3LoopDenoiser
forward = inspect.getsource(model.MiniMaxH3Transformer3DModel.forward)
block = inspect.getsource(model.MiniMaxH3TransformerBlock.forward)
print("temb = self.time_proj(timestep)" in forward
      and "self.time_embedder(temb.to(get_parameter_dtype(self.time_embedder)))" in forward
      and "block(hidden_states, temb, adaln_indices, rotary_emb)" in forward
      and "self.adaln_proj(temb)" in block
      and "block_state.row_timestep_plan[i]" in inspect.getsource(MiniMaxH3LoopDenoiser.__call__)
      and "block_state.row_timestep_plan =" in inspect.getsource(MiniMaxH3SetTimestepsStep.__call__))
"""
    done = subprocess.run([str(H3_PYTHON), "-I", "-c", script], capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.strip().split("\n")
    t2va, fl2va = (eval(line.split(" ", 1)[1]) for line in lines[:2])  # noqa: S307 - 위 스크립트가 찍은 목록
    for blocks, front in ((t2va, ["text_encoder"]), (fl2va, ["before_encode", "text_encoder", "vae_encoder"])):
        assert [name for name in blocks if not name.startswith(("denoise.", "decode."))] == sorted(front)
        assert {"denoise.denoise", "decode.video", "decode.audio"} <= set(blocks)
    assert lines[2] == "True"
    fps, low, high = lines[3].split()
    assert (int(fps), float(low), float(high)) == (worker.FPS, 5.0, 15.0)
    assert lines[4] == "True"
