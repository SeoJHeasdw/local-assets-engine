import json
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from local_assets_engine.presets import LTX_FILE_ROLES, find_video_model, load_presets
from local_assets_engine.workers import ltx_runner as worker

LTX_PYTHON = Path(__file__).resolve().parents[1] / "engines/ltx-2/.venv/bin/python"


def model() -> dict:
    return find_video_model(load_presets(), "ltx-2.5-dfr")


def write_weight(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"fixture": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)


def fake_cache(root: Path, *, skip: str | None = None) -> Path:
    """The pinned LTX-2.5 and detailing LoRA snapshots with small valid weight files."""
    for repo, revision, name in worker.weight_files(model()):
        if name != skip:
            write_weight(worker.snapshot_file(root, repo, revision, name))
    return root


def batch(count: int, start: int, total: int, size=(32, 64)):
    """Frames whose red channel rises from 0 at the first frame to 1 at the last."""
    frames = np.zeros((count, *size, 3), dtype=np.float32)
    for offset in range(count):
        frames[offset, :, :, 0] = (start + offset) / (total - 1)
    return frames


class FakeLtxBackend:
    """Stands in for LtxBackend: the same calls, numpy batches, no model."""

    def __init__(self, cache: Path, *, schedule=(8, 3), extra_pass=False):
        self._cache = cache
        self._schedule = list(schedule)
        self.extra_pass = extra_pass
        self.counter = None
        self.peak = 70_000_000_000
        self.memory = {}
        self.calls: list[tuple] = []

    def cache(self) -> Path:
        return self._cache

    def schedule(self):
        return self._schedule

    def install_counter(self, counter):
        self.counter = counter

    def sample_memory(self, checkpoint=None):
        if checkpoint:
            self.memory[checkpoint] = {"tensors": 1, "driver": 2}

    def generate(self, request, paths, lora):
        self.calls.append(("generate", request["mode"], request.get("image"), sorted(paths), lora.name))
        # 공식 파이프라인의 1단계·2단계 잡음 제거 루프. 4배 마무리는 첫 스텝과 나머지를 따로 돈다.
        loops = (8, 3, 1, 2) if request.get("spatialUpscalings") == 2 else (8, 3)
        self.spatial = request.get("spatialUpscalings")
        for steps in loops:
            # euler_ancestral_denoising_loop처럼 마지막 스텝에서 break해 반복자를 끝까지 돌지 않는다.
            for index in self.counter(range(steps)):
                if index == steps - 1:
                    break
        if self.extra_pass:
            for _ in self.counter(range(2)):
                pass
        total = int(request["frames"])
        size = (int(request["height"]), int(request["width"]))
        video = (batch(min(8, total - start), start, total, size) for start in range(0, total, 8))
        audio = SimpleNamespace(waveform=np.zeros((2, 48000)), sampling_rate=24000)
        return SimpleNamespace(video=video, audio=audio, num_frames=total), {"pipeline": "DFRPipeline"}

    def encode(self, output, path, fps, encode, on_batch):
        count = 0
        for frames in output.video:
            on_batch(frames)
            count += len(frames)
        path.write_bytes(b"mp4:" + json.dumps({"frames": count, "fps": fps, **encode}).encode())
        return {"sampleRate": output.audio.sampling_rate, "seconds": 2.0}

    def frame(self, frames, index):
        return worker.to_bytes(frames[index].copy())

    def versions(self):
        return {"python": "test"}


def fake_verifier(path, frames, width, height):
    written = json.loads(path.read_bytes()[4:])
    assert written["frames"] == frames
    return {"frames": frames, "width": width, "height": height, "bytes": path.stat().st_size}


def request(tmp_path: Path, **overrides) -> dict:
    m = model()
    return {
        "mode": "t2v", "repo": m["repo"], "revision": m["revision"], "files": m["files"],
        "detailingLora": m["detailingLora"], "sampler": m["sampler"],
        "prompt": "a fox runs through snow. the camera pans left.", "image": None,
        "width": 64, "height": 128, "frames": 17, "fps": 24, "seed": 7, "encode": {"crf": 16},
        "outputDir": str(tmp_path / "out"), "result": str(tmp_path / "out/result.json"), **overrides,
    }


def save(tmp_path: Path, value: dict) -> Path:
    path = tmp_path / "request.json"
    path.write_text(json.dumps(value))
    return path


def test_request_rules_follow_the_dfr_grid(tmp_path):
    assert worker.load_request(save(tmp_path, request(tmp_path)))["frames"] == 17
    for change, message in (
        ({"width": 96}, "64의 배수"),
        ({"frames": 13}, "8의 배수"),
        ({"mode": "v2v"}, "mode"),
        ({"mode": "i2v", "image": str(tmp_path / "missing.png")}, "첫 프레임"),
        ({"files": {**model()["files"], "audioVae": ""}}, "audioVae"),
        ({"detailingLora": {"repo": "x", "file": "y.safetensors"}}, "detailingLora"),
        ({"sampler": {"kind": "dmd", "stageSteps": [8, 3]}}, "dfr"),
        ({"seed": None}, "seed"),
        ({"spatialUpscalings": 3}, "1 또는 2"),
        # 4배 마무리는 최종 크기가 128의 배수여야 한다(공식 --spatial-upscalings 2).
        ({"spatialUpscalings": 2, "width": 192}, "128의 배수"),
    ):
        with pytest.raises(SystemExit, match=message):
            worker.load_request(save(tmp_path, request(tmp_path, **change)))


def test_the_worker_reads_the_same_files_the_engine_config_pins():
    assert worker.FILE_ROLES == LTX_FILE_ROLES
    files = worker.weight_files(model())
    assert len(files) == len(LTX_FILE_ROLES) + 1
    assert files[-1] == ("Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler",
                         "0d85601add8298d431507144d370c9aa00ac7863",
                         "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors")
    assert {repo for repo, _, _ in files[:-1]} == {"Lightricks/LTX-2.5"}


def test_run_echoes_what_the_pipeline_received_and_keeps_key_frames(tmp_path, capsys):
    backend = FakeLtxBackend(fake_cache(tmp_path / "hub"))
    result = worker.run(request(tmp_path), backend, verifier=fake_verifier)

    assert json.loads((tmp_path / "out/result.json").read_text()) == result
    assert result["sent"] == {
        "prompt": "a fox runs through snow. the camera pans left.", "negativePrompt": None, "image": None,
        "width": 64, "height": 128, "frames": 17, "fps": 24, "steps": 11, "guidance": 1.0, "seed": 7}
    assert result["model"]["sampler"] == {"kind": "dfr", "stageSteps": [8, 3]}
    assert result["model"]["pipeline"] == "DFRPipeline" and result["model"]["runtime"] == "ltx-2"
    assert [p["steps"] for p in result["passes"]] == [8, 3]
    assert all(len(p["seconds"]) == p["steps"] for p in result["passes"])
    assert set(result["seconds"]) == {"generate", "decodeWrite", "total"}
    assert result["audio"] == {"sampleRate": 24000, "seconds": 2.0}
    assert result["mpsPeakBytes"] == 70_000_000_000 and "firstStep" in result["mpsMemory"]
    assert backend.calls == [("generate", "t2v", None, sorted(LTX_FILE_ROLES),
                              "ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors")]
    out = tmp_path / "out"
    # 첫·가운데·끝 프레임은 압축 전 복원 결과에서 꺼낸다. 끝 프레임은 이어 만들기의 시작점이 된다.
    reds = [np.asarray(Image.open(out / f"{name}.png"))[0, 0, 0] for name in ("first", "middle", "last")]
    assert reds == [0, 128, 255]

    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(worker.PROGRESS_PREFIX)]
    done = [json.loads(line[len(worker.PROGRESS_PREFIX):])["done"] for line in lines]
    assert done == sorted(done) and done[-1] == worker.PROGRESS_TOTAL


def test_an_unexpected_extra_loop_is_recorded_without_moving_the_bar_backwards(tmp_path, capsys):
    result = worker.run(request(tmp_path), FakeLtxBackend(fake_cache(tmp_path / "hub"), extra_pass=True),
                        verifier=fake_verifier)
    assert [p["steps"] for p in result["passes"]] == [8, 3, 2]
    done = [json.loads(line[len(worker.PROGRESS_PREFIX):])["done"]
            for line in capsys.readouterr().out.splitlines() if line.startswith(worker.PROGRESS_PREFIX)]
    assert done == sorted(done)


def test_final_quality_counts_the_split_epilogue_loops_and_reports_three_stages(tmp_path, capsys):
    backend = FakeLtxBackend(fake_cache(tmp_path / "hub"))
    result = worker.run(request(tmp_path, spatialUpscalings=2, width=128, height=256), backend,
                        verifier=fake_verifier)
    assert backend.spatial == 2 and result["model"]["spatialUpscalings"] == 2
    assert [p["steps"] for p in result["passes"]] == [8, 3, 1, 2]
    details = [json.loads(line[len(worker.PROGRESS_PREFIX):])["detail"]
               for line in capsys.readouterr().out.splitlines() if line.startswith(worker.PROGRESS_PREFIX)]
    final = [detail for detail in details if detail.startswith("3단계")]
    assert final == [f"3단계 최종 해상도 디테일 {n}/3" for n in (0, 1, 1, 2, 3)]
    assert worker.expected_passes({"spatialUpscalings": 2}, [8, 1]) == [8, 1, 1]


def test_the_epilogue_fills_the_window_seams_only_without_a_temporal_round():
    import sys
    from types import ModuleType

    calls = []
    stages = ModuleType("ltx_pipelines.dfr_stages")
    stages._plan_epilogue_windows = lambda **kwargs: calls.append(kwargs)
    package = ModuleType("ltx_pipelines")
    package.dfr_stages = stages
    saved = {name: sys.modules.get(name) for name in ("ltx_pipelines", "ltx_pipelines.dfr_stages")}
    sys.modules.update({"ltx_pipelines": package, "ltx_pipelines.dfr_stages": stages})
    try:
        worker.install_single_window_epilogue()
        worker.install_single_window_epilogue()  # 두 번 감싸지 않는다
        keyframes = {48: "b", 24: "a", 72: "c"}
        stages._plan_epilogue_windows(n_latent_frames=10, last_window_seams=[], keyframe_positions=keyframes,
                                      temporal_upscalings=0, temporal_scale=8)
        stages._plan_epilogue_windows(n_latent_frames=19, last_window_seams=[48, 96, 144],
                                      keyframe_positions=keyframes, temporal_upscalings=1, temporal_scale=8)
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    assert calls[0]["last_window_seams"] == [24, 48, 72] and calls[0]["keyframe_positions"] is keyframes
    assert calls[1]["last_window_seams"] == [48, 96, 144]


def test_image_mode_hands_the_framed_first_frame_to_the_pipeline(tmp_path):
    image = tmp_path / "input.png"
    Image.new("RGB", (64, 128), "red").save(image)
    backend = FakeLtxBackend(fake_cache(tmp_path / "hub"))
    result = worker.run(request(tmp_path, mode="i2v", image=str(image)), backend, verifier=fake_verifier)
    assert backend.calls[0][1:3] == ("i2v", str(image)) and result["sent"]["image"] == str(image)


def test_missing_weights_stop_before_any_model_loads(tmp_path):
    name = model()["files"]["transformer"]
    backend = FakeLtxBackend(fake_cache(tmp_path / "hub", skip=name))
    with pytest.raises(SystemExit, match="SETUP"):
        worker.run(request(tmp_path), backend, verifier=fake_verifier)
    assert backend.calls == []
    # 이름만 있고 끝까지 받지 못한 파일도 없는 것으로 본다.
    path = worker.snapshot_file(tmp_path / "hub", model()["repo"], model()["revision"], name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x10\0\0\0\0\0\0\0{}")
    assert worker.missing_files(model(), tmp_path / "hub") == [name]


def test_a_different_installed_schedule_stops_before_loading(tmp_path):
    backend = FakeLtxBackend(fake_cache(tmp_path / "hub"), schedule=(8, 4))
    with pytest.raises(SystemExit, match="setup_ltx.sh"):
        worker.run(request(tmp_path), backend, verifier=fake_verifier)
    assert backend.calls == []


@pytest.mark.skipif(not LTX_PYTHON.exists(), reason="LTX 환경이 설치되지 않았다")
def test_the_pinned_ltx_code_takes_the_configured_steps_and_loops_through_the_swapped_name():
    script = f"""
import sys
sys.path.insert(0, {str(Path(worker.__file__).parent)!r})
import ltx_runner
backend = ltx_runner.LtxBackend.__new__(ltx_runner.LtxBackend)
print(backend.schedule())
import ltx_pipelines.utils.samplers as samplers
print(hasattr(samplers, "tqdm"))
# 실행기는 두 단계의 트랜스포머를 따로 짓도록 이 두 속성을 with_active_weights(None)으로 바꾼다.
import inspect
from ltx_pipelines.dfr_pipeline import DFRPipeline
from ltx_pipelines.utils.blocks import DiffusionStage
source = inspect.getsource(DFRPipeline.__call__)
print(hasattr(DiffusionStage, "with_active_weights")
      and "stage=self.stage," in source and "stage=self.stage_detailing," in source)
# 4배 마무리 우회가 바꾸는 공식 이름과 인자. 고정 커밋이 바뀌면 여기서 먼저 알린다.
import ltx_pipelines.dfr_stages as stages
plan = inspect.signature(stages._plan_epilogue_windows).parameters
print(callable(stages.lanczos_x2_fhwc)
      and {{"last_window_seams", "keyframe_positions", "temporal_upscalings"}} <= set(plan))
"""
    done = subprocess.run([str(LTX_PYTHON), "-I", "-c", script], capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.split("\n")
    assert lines[-5:-1] == [str(model()["sampler"]["stageSteps"]), "True", "True", "True"]
