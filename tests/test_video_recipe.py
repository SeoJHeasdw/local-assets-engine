import json
import os
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

from local_assets_engine import doctor
from local_assets_engine.estimates import condition_key
from local_assets_engine.jobs import JobStore
from local_assets_engine.library import classify_job_files
from local_assets_engine.measure import StageFailed
from local_assets_engine.presets import PresetError, load_presets
from local_assets_engine.recipes import video
from local_assets_engine.runner import Runner

TESTS = Path(__file__).resolve().parent
FAKE_WORKER = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(TESTS)!r})
from test_video_worker import FakeBackend, fake_snapshot, fake_writer
from local_assets_engine.workers import video_runner as worker

request = worker.load_request(Path(sys.argv[sys.argv.index("--request") + 1]))
snapshot = fake_snapshot(Path(request["outputDir"]) / "snapshot")
if sys.argv[sys.argv.index("--phase") + 1] == "denoise":
    worker.run_denoise(request, FakeBackend(snapshot))
else:
    worker.run_decode(request, FakeBackend(snapshot), writer=fake_writer)
"""


def presets():
    return load_presets()


def write_presets(tmp_path, change):
    data = json.loads(Path(video.__file__).resolve().parents[3].joinpath("config/presets.json").read_text())
    change(data)
    path = tmp_path / "presets.json"
    path.write_text(json.dumps(data, ensure_ascii=False))
    return path


def original():
    return next(m for m in presets()["videoModels"] if m["id"] == "wan2.2-ti2v-5b")


def test_default_is_the_distilled_model_and_the_original_keeps_the_model_card_defaults():
    # 2026-10-19 같은 입력 비교 뒤 사용자가 FastWan을 기본으로 골랐다(DECISIONS).
    assert presets()["videoModel"]["id"] == "fastwan2.2-ti2v-5b"
    model = original()
    assert model["repo"] == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    assert model["revision"] == "b8fff7315c768468a5333511427288870b2e9635"
    assert (model["width"], model["height"], model["frames"], model["fps"]) == (1280, 704, 121, 24)
    assert (model["steps"], model["guidance"], model["vaeDtype"]) == (50, 5.0, "float32")


def test_config_rejects_unpinned_revisions_and_impossible_defaults(tmp_path):
    for change, message in (
        (lambda d: d["videoModel"].update(revision="main"), "커밋 해시"),
        (lambda d: d["videoModel"].update(frames=120), "4의 배수"),
        (lambda d: d["videoModel"].update(width=1300), "32의 배수"),
        (lambda d: d["video"]["camera"]["move"].append({"id": "static", "text": "x"}), "중복"),
    ):
        with pytest.raises(PresetError, match=message):
            load_presets(write_presets(tmp_path, change))


FASTWAN = "fastwan2.2-ti2v-5b"


def test_distilled_choice_borrows_only_the_transformer_and_pins_it():
    model = presets()["videoModel"]
    base = original()
    assert (model["repo"], model["revision"]) == (base["repo"], base["revision"])
    assert model["transformer"] == {"repo": "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
                                    "revision": "3e187042a324f6f5fb68fd22110a78725253de8f"}
    assert model["sampler"] == {"kind": "dmd", "denoisingSteps": [1000, 757, 522], "shift": 5.0}
    assert (model["steps"], model["guidance"], model["negativePrompt"]) == (3, 1.0, "")
    # 원본 모델은 통째 복원 그대로다. 타일 복원은 고른 모델에만 붙는다.
    assert "vaeTiling" not in base and "mpsHighWatermarkRatio" not in base
    assert model["vaeTiling"] == {"tile": 512, "overlap": 128}


def test_tiled_choice_differs_from_the_original_only_in_how_it_decodes():
    base = original()
    tiled = next(m for m in presets()["videoModels"] if m["id"] == "wan2.2-ti2v-5b-tiled")
    changed = {key for key in base.keys() | tiled.keys() if base.get(key) != tiled.get(key)}
    assert changed == {"id", "label", "hint", "vaeTiling", "mpsHighWatermarkRatio"}


def test_config_rejects_impossible_distilled_and_tiling_settings(tmp_path):
    def fastwan(change):
        return lambda d: change(d["videoModel"])

    for change, message in (
        (fastwan(lambda m: m["transformer"].update(revision="main")), "transformer.revision"),
        (fastwan(lambda m: m.update(steps=4)), "DMD"),
        (fastwan(lambda m: m.update(guidance=5.0)), "DMD"),
        (fastwan(lambda m: m["sampler"].update(kind="unipc")), "dmd만"),
        (fastwan(lambda m: m["vaeTiling"].update(overlap=0)), "vaeTiling"),
        (fastwan(lambda m: m.update(mpsHighWatermarkRatio=0)), "mpsHighWatermarkRatio"),
    ):
        with pytest.raises(PresetError, match=message):
            load_presets(write_presets(tmp_path, change))


def test_distilled_requests_keep_three_steps_without_cfg():
    params, _ = video._prepare_text_to_video({"subject": "fox", "videoModel": FASTWAN, "concept": False}, presets(), None)
    assert (params["steps"], params["guidance"], params["negativePrompt"]) == (3, 1.0, "")
    assert (params["width"], params["height"], params["frames"]) == (1280, 704, 121)
    for bad in ({"steps": 50}, {"guidance": 5.0}, {"negativePrompt": "blurry"}):
        with pytest.raises(PresetError, match="3스텝·CFG 없음"):
            video._prepare_text_to_video({"subject": "fox", "videoModel": FASTWAN, **bad}, presets(), None)
    # 같은 값을 적어 보내는 것은 받는다.
    video._prepare_text_to_video({"subject": "fox", "videoModel": FASTWAN, "steps": 3, "guidance": 1}, presets(), None)


def test_composition_goes_into_the_first_frame_and_movement_only_into_the_video():
    params, title = video._prepare_text_to_video({
        "subject": "a red fox in a snowy forest", "motion": "the fox trots toward the camera",
        "camera": {"shot": "wide", "angle": "low", "move": "dolly-in"}, "style": "golden hour", "seed": 7,
    }, presets(), None)
    assert title == "영상 · a red fox in a snowy forest"
    assert "wide shot" in params["prompt"] and "low-angle" in params["prompt"]
    assert "dollies" not in params["prompt"] and "golden hour" in params["prompt"]
    assert params["videoPrompt"] == (
        "a red fox in a snowy forest. the fox trots toward the camera. "
        "wide shot, low-angle shot looking up, the camera slowly dollies in toward the subject. "
        "cinematic live-action film, photorealistic, natural lighting, golden hour.")
    assert params["videoPromptEdited"] is False
    assert params["videoPromptParts"]["camera"].startswith("wide shot")
    assert (params["width"], params["height"], params["frames"], params["count"]) == (1280, 704, 121, 1)
    assert params["removeBackground"] is False and params["concept"] is True
    assert params["seeds"] == [7] and params["videoSeed"] == 7
    assert params["negativePrompt"] == presets()["videoModel"]["negativePrompt"]
    assert params["videoModelConfig"]["revision"] == presets()["videoModel"]["revision"]


def test_an_edited_prompt_is_sent_verbatim_and_settings_are_snapped():
    params, _ = video._prepare_text_to_video({
        "subject": "fox", "videoPrompt": "  A fox.   The camera orbits.  ", "negativePrompt": "",
        "width": 1000, "height": 500, "frames": 50, "steps": 20, "guidance": 3.5, "concept": False,
        "videoModel": "wan2.2-ti2v-5b",
    }, presets(), None)
    assert params["videoPrompt"] == "A fox. The camera orbits." and params["videoPromptEdited"] is True
    assert params["videoPromptParts"]["subject"] == "fox"
    assert (params["width"], params["height"], params["frames"]) == (992, 480, 49)
    assert (params["steps"], params["guidance"], params["negativePrompt"], params["concept"]) == (20, 3.5, "", False)
    assert params["seconds"] == round(49 / 24, 2)


def test_bad_video_requests_are_rejected_before_queueing():
    for bad, message in (
        ({"subject": ""}, "무엇을"),
        ({"subject": "fox", "camera": {"move": "barrel-roll"}}, "카메라"),
        ({"subject": "fox", "camera": {"zoom": "in"}}, "camera"),
        ({"subject": "fox", "width": 1280, "height": 1280}, "픽셀"),
        ({"subject": "fox", "preset": "item-icon"}, "video"),
        ({"subject": "fox", "videoPrompt": "x" * 2001}, "2000자"),
    ):
        with pytest.raises(PresetError, match=message):
            video._prepare_text_to_video(bad, presets(), None)


def image_job(store: JobStore, size=(800, 1200)) -> dict:
    job = store.create("image", {"subject": "knight"}, "fixture")
    folder = store.job_dir(job["id"]) / "final"
    folder.mkdir(parents=True)
    Image.new("RGBA", size, (200, 30, 30, 255)).save(folder / "seed-1.png")
    asset = {"id": "a01", "kind": "image", "file": "final/seed-1.png", "meta": {}, "review": "pending"}
    store.update(job["id"], lambda value: value.update(state="done", assets=[asset],
                                                       params={"subject": "knight"}))
    return {"source": {"jobId": job["id"], "assetId": "a01"}}


def test_image_to_video_follows_the_source_orientation_and_lineage(tmp_path):
    store = JobStore(tmp_path / "jobs")
    request = image_job(store)
    params, title = video._prepare_image_to_video({**request, "motion": "the knight raises a sword"}, presets(), store)
    assert title == "영상 · knight" and params["source"] == request["source"]
    assert (params["width"], params["height"]) == (704, 1280)
    assert params["videoPrompt"] == "knight. the knight raises a sword."
    with pytest.raises(PresetError, match="찾을 수 없습니다"):
        video._prepare_image_to_video({"source": {"jobId": "nope", "assetId": "a01"}}, presets(), store)


@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    script = tmp_path / "fake_video_worker.py"
    script.write_text(FAKE_WORKER)
    monkeypatch.setattr(video, "video_python", lambda: Path(sys.executable))
    monkeypatch.setattr(video, "WORKER", script)
    store = JobStore(tmp_path / "jobs")
    return store, Runner(store, recipes={r.id: r for r in (video.TEXT_TO_VIDEO, video.IMAGE_TO_VIDEO)})


def test_image_to_video_runs_measured_and_records_the_sent_prompt(fake_engine):
    store, runner = fake_engine
    request = image_job(store, size=(1200, 800))
    job = runner.run_job(runner.create("image-to-video", {
        **request, "motion": "the knight raises a sword", "camera": {"move": "orbit"},
        "width": 384, "height": 256, "frames": 9, "steps": 3, "seed": 5,
    })["id"])
    assert job["state"] == "done", job["error"]
    stage = next(s for s in job["stages"] if s["name"] == "video")
    assert stage["seconds"] > 0 and stage["peakMemoryBytes"] > 0 and stage["progress"] == 1.0
    [asset] = job["assets"]
    meta = asset["meta"]
    assert asset["kind"] == "video" and asset["review"] == "pending" and asset["file"] == "video/video.mp4"
    assert meta["prompt"] == job["params"]["videoPrompt"] == (
        "knight. the knight raises a sword. the camera orbits around the subject.")
    assert meta["mode"] == "i2v" and meta["seed"] == 5 and meta["frames"] == 9
    assert meta["source"] == request["source"] and meta["conceptAsset"] is None
    # 3:2 원본을 3:2 목표로 늘리지 않고 그대로 줄인다.
    assert meta["crop"] == {"x": 0, "y": 0, "width": 1200, "height": 800}
    with Image.open(store.resolve_file(job["id"], meta["inputImage"])) as first:
        assert first.size == (384, 256) and first.mode == "RGB"
    files = {item["path"]: item["category"] for item in classify_job_files(store.job_dir(job["id"]), job)}
    assert files["video/video.mp4"] == "results" and files["video/middle.png"] == "previews"
    assert files["video/input.png"] == "bases"
    assert files["video/request.json"] == files["video/result.json"] == "records"
    # 두 단계 사이에 넘긴 latent와 중간 기록은 끝난 뒤 지워도 되는 중간 파일이다.
    assert files["video/scratch/latents.pt"] == files["video/scratch/denoise.json"] == "intermediate"
    assert [s["name"] for s in job["stages"]] == ["video", "video-decode"]


def test_the_worker_request_carries_the_distilled_sampler_and_tiling(fake_engine):
    store, runner = fake_engine
    job = runner.run_job(runner.create("text-to-video", {
        "subject": "fox", "videoModel": FASTWAN, "concept": False, "width": 256, "height": 256, "frames": 5,
    })["id"])
    assert job["state"] == "done", job["error"]
    sent = json.loads((store.job_dir(job["id"]) / "video/request.json").read_text())
    assert sent["transformer"]["repo"] == "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers"
    assert sent["sampler"]["denoisingSteps"] == [1000, 757, 522] and sent["steps"] == 3
    assert sent["guidance"] == 1.0 and sent["negativePrompt"] == ""
    assert sent["vaeTiling"] == {"tile": 512, "overlap": 128} and sent["mpsHighWatermarkRatio"] == 1.0
    assert job["assets"][0]["meta"]["model"] == FASTWAN

    job = runner.run_job(runner.create("text-to-video", {
        "subject": "fox", "concept": False, "width": 256, "height": 256, "frames": 5, "steps": 2,
        "videoModel": "wan2.2-ti2v-5b",
    })["id"])
    sent = json.loads((store.job_dir(job["id"]) / "video/request.json").read_text())
    assert sent["transformer"] is sent["sampler"] is sent["vaeTiling"] is sent["mpsHighWatermarkRatio"] is None


def test_text_to_video_animates_its_concept_or_uses_text_mode(fake_engine, monkeypatch):
    store, runner = fake_engine

    def concept(ctx, p, *, role):
        path = ctx.dir / "concept.png"
        Image.new("RGB", (p["width"], p["height"]), "blue").save(path)
        asset = ctx.add_asset(kind="image", role=role, file=path, preview=path, meta={"prompt": p["prompt"]})
        return [{"file": path, "error": None, "checks": {}, "asset": asset}]

    monkeypatch.setattr(video, "generate_candidates", concept)
    base = {"subject": "fox", "width": 256, "height": 256, "frames": 5, "seed": 3}
    job = runner.run_job(runner.create("text-to-video", base)["id"])
    assert job["state"] == "done", job["error"]
    concept_asset, clip = job["assets"]
    assert concept_asset["role"] == "concept" and clip["meta"]["conceptAsset"] == concept_asset["id"]
    assert clip["meta"]["mode"] == "i2v"

    job = runner.run_job(runner.create("text-to-video", {**base, "concept": False})["id"])
    assert job["state"] == "done", job["error"]
    [clip] = job["assets"]
    assert clip["meta"]["mode"] == "t2v" and clip["meta"]["inputImage"] is None


def test_a_missing_video_environment_points_at_the_setup_script(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "video_python", lambda: tmp_path / "missing/python")
    store = JobStore(tmp_path / "jobs")
    runner = Runner(store, recipes={video.TEXT_TO_VIDEO.id: video.TEXT_TO_VIDEO})
    job = runner.run_job(runner.create("text-to-video", {"subject": "fox", "concept": False})["id"])
    assert job["state"] == "failed" and "setup_video.sh" in job["error"]


def test_failures_are_explained_in_terms_the_user_can_act_on():
    def failure(*tail, code=1):
        return StageFailed("종료 코드 1", code=code, tail=list(tail))

    assert "메모리" in video.explain_video_failure(failure("time: signal: Killed"))
    assert "MPS 메모리" in video.explain_video_failure(failure("RuntimeError: MPS backend out of memory (MPS allocated: 30 GB)"))
    message = "영상 모델 가중치가 다 받아지지 않았습니다: vae/x. docs/SETUP.md의 내려받기 명령을 다시 실행하면 이어서 받습니다."
    assert video.explain_video_failure(failure("Traceback", message)) == message
    assert "GPU" in video.explain_video_failure(failure("kIOGPUCommandBufferCallbackErrorTimeout"))
    assert "영상 생성이 실패" in video.explain_video_failure(failure("ValueError: boom"))


def test_estimates_group_video_jobs_by_what_changes_run_time():
    params, _ = video._prepare_text_to_video({"subject": "fox", "seed": 1}, presets(), None)
    renamed = {**params, "videoModelConfig": {**params["videoModelConfig"], "label": "새 이름"}}
    fewer = {**params, "frames": 49}
    key = condition_key({"recipe": "text-to-video", "params": params})
    assert key == condition_key({"recipe": "text-to-video", "params": renamed})
    assert key != condition_key({"recipe": "text-to-video", "params": fewer})


def test_doctor_counts_only_complete_pinned_snapshots(tmp_path, monkeypatch):
    from test_video_worker import fake_snapshot

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    repo, revision = "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "b" * 40
    folder = tmp_path / "models--Wan-AI--Wan2.2-TI2V-5B-Diffusers"
    assert doctor.snapshot_missing(repo, revision) == ["model_index.json"]
    fake_snapshot(folder / "snapshots" / revision, skip="vae/diffusion_pytorch_model.safetensors")
    assert doctor.snapshot_missing(repo, revision) == ["vae/*.safetensors"]
    import shutil
    # A filename alone is insufficient: supply a complete synthetic tensor.
    shutil.copyfile(folder / "snapshots" / revision / "text_encoder/model-00001-of-00002.safetensors",
                    folder / "snapshots" / revision / "vae/diffusion_pytorch_model.safetensors")
    assert doctor.snapshot_missing(repo, revision) == []
    # 고정 스냅샷의 파일이 다 있으면, 다른 리비전이나 끊긴 내려받기의 조각은 판정을 바꾸지 않는다.
    (folder / "blobs").mkdir()
    (folder / "blobs/abc.incomplete").write_text("")
    assert doctor.snapshot_missing(repo, revision) == []
    (folder / "snapshots" / revision / "vae/diffusion_pytorch_model.safetensors").unlink()
    assert doctor.snapshot_missing(repo, revision) == [doctor.DOWNLOADING, "vae/*.safetensors"]
    old = time.time() - doctor.DOWNLOAD_ACTIVE_S - 60
    os.utime(folder / "blobs/abc.incomplete", (old, old))
    assert doctor.snapshot_missing(repo, revision) == ["vae/*.safetensors"]
    # 증류 DiT만 빌려 주는 스냅샷은 model_index.json 없이 transformer만 갖춘다.
    lent = tmp_path / "models--FastVideo--FastWan" / "snapshots" / revision
    fake_snapshot(lent)
    import shutil as _shutil
    for name in ("model_index.json", "vae", "text_encoder", "tokenizer", "scheduler"):
        target = lent / name
        _shutil.rmtree(target) if target.is_dir() else target.unlink()
    assert doctor.snapshot_missing("FastVideo/FastWan", revision) == ["model_index.json"]
    assert doctor.snapshot_missing("FastVideo/FastWan", revision, ("transformer",)) == []
