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
FAKE_LTX_WORKER = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(TESTS)!r})
from test_ltx_worker import FakeLtxBackend, fake_cache, fake_verifier
from local_assets_engine.workers import ltx_runner as worker

request = worker.load_request(Path(sys.argv[sys.argv.index("--request") + 1]))
assert "--phase" not in sys.argv
worker.run(request, FakeLtxBackend(fake_cache(Path(request["outputDir"]) / "hub")), verifier=fake_verifier)
"""
FAKE_H3_WORKER = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(TESTS)!r})
from test_h3_worker import FakeH3Backend, fake_snapshot, fake_writer
from local_assets_engine.workers import h3_runner as worker

request = worker.load_request(Path(sys.argv[sys.argv.index("--request") + 1]))
backend = FakeH3Backend(fake_snapshot(Path(request["outputDir"]) / "hub"))
phase = sys.argv[sys.argv.index("--phase") + 1]
if phase == "decode":
    worker.run_decode(request, backend, writer=fake_writer)
else:
    {{"encode": worker.run_encode, "denoise": worker.run_denoise}}[phase](request, backend)
"""
LTX = "ltx-2.5-dfr"
WAN = "wan2.2-ti2v-5b"
H3 = "minimax-h3"
HYPERFLOW = "minimax-h3-hyperflow"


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


def test_default_is_ltx_previz_and_the_wan_original_keeps_the_model_card_defaults():
    # 2026-12-11 같은 입력 비교 뒤 사용자가 LTX-2.5를 기본으로 고르고 FastWan을 뺐다(DECISIONS).
    default = presets()["videoModel"]
    assert default["id"] == LTX and default["quality"] == "previz"
    assert [(q["id"], q["spatialUpscalings"]) for q in default["qualities"]] == [("previz", 1), ("final", 2)]
    assert [m["id"] for m in presets()["videoModels"]] == [WAN, "wan2.2-ti2v-5b-tiled", H3, HYPERFLOW]
    model = original()
    assert model["repo"] == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    assert model["revision"] == "b8fff7315c768468a5333511427288870b2e9635"
    assert (model["width"], model["height"], model["frames"], model["fps"]) == (1280, 704, 121, 24)
    assert (model["steps"], model["guidance"], model["vaeDtype"]) == (50, 5.0, "float32")


def test_config_rejects_unpinned_revisions_and_impossible_defaults(tmp_path):
    for change, message in (
        (lambda d: d["videoModel"].update(revision="main"), "커밋 해시"),
        (lambda d: d["videoModels"][0].update(revision="main"), "커밋 해시"),
        (lambda d: d["videoModels"][0].update(frames=120), "4의 배수"),
        (lambda d: d["videoModels"][0].update(width=1300), "32의 배수"),
        (lambda d: d["video"]["camera"]["move"].append({"id": "static", "text": "x"}), "중복"),
    ):
        with pytest.raises(PresetError, match=message):
            load_presets(write_presets(tmp_path, change))


def test_tiled_choice_differs_from_the_original_only_in_how_it_decodes():
    base = original()
    tiled = next(m for m in presets()["videoModels"] if m["id"] == "wan2.2-ti2v-5b-tiled")
    changed = {key for key in base.keys() | tiled.keys() if base.get(key) != tiled.get(key)}
    assert changed == {"id", "label", "hint", "vaeTiling", "mpsHighWatermarkRatio"}


def test_config_rejects_impossible_wan_settings(tmp_path):
    def tiled(change):
        return lambda d: change(d["videoModels"][1])

    for change, message in (
        (tiled(lambda m: m["vaeTiling"].update(overlap=0)), "vaeTiling"),
        (tiled(lambda m: m.update(mpsHighWatermarkRatio=0)), "mpsHighWatermarkRatio"),
        # FastWan의 증류 DiT·DMD 일정은 뺐다. Wan은 원본 일정만, 품질 단계 없이 받는다.
        (tiled(lambda m: m.update(sampler={"kind": "dmd", "denoisingSteps": [1000], "shift": 5.0})), "원본 일정"),
        (tiled(lambda m: m.update(transformer={"repo": "x/y", "revision": "c" * 40})), "원본 일정"),
        (tiled(lambda m: m.update(qualities=[{"id": "final", "spatialUpscalings": 2}])), "품질 단계"),
    ):
        with pytest.raises(PresetError, match=message):
            load_presets(write_presets(tmp_path, change))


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
    assert (params["width"], params["height"], params["frames"], params["count"]) == (1920, 1088, 121, 1)
    assert (params["videoQuality"], params["outputWidth"], params["outputHeight"]) == ("previz", 1920, 1088)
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
        ({"subject": "fox", "width": 2048, "height": 2048}, "픽셀"),
        ({"subject": "fox", "videoQuality": "ultra"}, "알 수 없는 영상 품질"),
        ({"subject": "fox", "videoModel": WAN, "videoQuality": "final"}, "품질 단계를 고를 수 없습니다"),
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
    assert (params["width"], params["height"]) == (1088, 1920)
    assert params["videoPrompt"] == "knight. the knight raises a sword."
    with pytest.raises(PresetError, match="찾을 수 없습니다"):
        video._prepare_image_to_video({"source": {"jobId": "nope", "assetId": "a01"}}, presets(), store)


@pytest.fixture
def fake_engine(tmp_path, monkeypatch):
    script = tmp_path / "fake_video_worker.py"
    script.write_text(FAKE_WORKER)
    monkeypatch.setattr(video, "video_python", lambda: Path(sys.executable))
    monkeypatch.setattr(video, "WORKER", script)
    ltx_script = tmp_path / "fake_ltx_worker.py"
    ltx_script.write_text(FAKE_LTX_WORKER)
    monkeypatch.setattr(video, "ltx_python", lambda: Path(sys.executable))
    monkeypatch.setattr(video, "LTX_WORKER", ltx_script)
    store = JobStore(tmp_path / "jobs")
    return store, Runner(store, recipes={r.id: r for r in (video.TEXT_TO_VIDEO, video.IMAGE_TO_VIDEO)})


def test_image_to_video_runs_measured_and_records_the_sent_prompt(fake_engine):
    store, runner = fake_engine
    request = image_job(store, size=(1200, 800))
    job = runner.run_job(runner.create("image-to-video", {
        **request, "motion": "the knight raises a sword", "camera": {"move": "orbit"}, "videoModel": WAN,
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


def test_the_worker_request_carries_tiling_only_for_the_tiled_wan_choice(fake_engine):
    store, runner = fake_engine
    base = {"subject": "fox", "concept": False, "width": 256, "height": 256, "frames": 5, "steps": 2}
    job = runner.run_job(runner.create("text-to-video", {**base, "videoModel": "wan2.2-ti2v-5b-tiled"})["id"])
    assert job["state"] == "done", job["error"]
    sent = json.loads((store.job_dir(job["id"]) / "video/request.json").read_text())
    assert sent["vaeTiling"] == {"tile": 704, "overlap": 320} and sent["mpsHighWatermarkRatio"] == 1.0
    assert sent["sampler"] is None and "transformer" not in sent and "spatialUpscalings" not in sent
    assert job["assets"][0]["meta"]["videoQuality"] is None

    job = runner.run_job(runner.create("text-to-video", {**base, "videoModel": WAN})["id"])
    sent = json.loads((store.job_dir(job["id"]) / "video/request.json").read_text())
    assert sent["sampler"] is sent["vaeTiling"] is sent["mpsHighWatermarkRatio"] is None


def test_text_to_video_animates_its_concept_or_uses_text_mode(fake_engine, monkeypatch):
    store, runner = fake_engine

    def concept(ctx, p, *, role):
        path = ctx.dir / "concept.png"
        Image.new("RGB", (p["width"], p["height"]), "blue").save(path)
        asset = ctx.add_asset(kind="image", role=role, file=path, preview=path, meta={"prompt": p["prompt"]})
        return [{"file": path, "error": None, "checks": {}, "asset": asset}]

    monkeypatch.setattr(video, "generate_candidates", concept)
    base = {"subject": "fox", "videoModel": WAN, "width": 256, "height": 256, "frames": 5, "seed": 3}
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
    job = runner.run_job(runner.create("text-to-video", {"subject": "fox", "concept": False, "videoModel": WAN})["id"])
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
    final, _ = video._prepare_text_to_video({"subject": "fox", "seed": 1, "videoQuality": "final"}, presets(), None)
    key = condition_key({"recipe": "text-to-video", "params": params})
    assert key == condition_key({"recipe": "text-to-video", "params": renamed})
    assert key != condition_key({"recipe": "text-to-video", "params": fewer})
    # 최종 단계는 장면 크기가 같아도 걸리는 시간이 다르다.
    assert key != condition_key({"recipe": "text-to-video", "params": final})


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


def test_ltx_choice_pins_every_file_and_keeps_its_fixed_dfr_schedule():
    model = presets()["videoModel"]
    assert model["runtime"] == "ltx-2" and model["license"] == "LTX-2 Community License"
    assert (model["repo"], model["revision"]) == ("Lightricks/LTX-2.5", "69ecadd4932572caf956135d41cbcdbd697aa442")
    assert model["detailingLora"]["revision"] == "0d85601add8298d431507144d370c9aa00ac7863"
    assert model["sampler"] == {"kind": "dfr", "stageSteps": [8, 3]}
    assert (model["steps"], model["guidance"], model["negativePrompt"]) == (11, 1.0, "")
    params, _ = video._prepare_text_to_video({"subject": "fox", "videoModel": LTX, "concept": False}, presets(), None)
    assert (params["width"], params["height"], params["frames"], params["fps"]) == (1920, 1088, 121, 24)
    # DFR은 1단계가 절반 해상도라 64의 배수, VAE 시간 압축이 8배라 8k+1로 내린다.
    params, _ = video._prepare_text_to_video({"subject": "fox", "videoModel": LTX, "concept": False,
                                              "width": 1000, "height": 500, "frames": 70}, presets(), None)
    assert (params["width"], params["height"], params["frames"]) == (960, 448, 65)
    for bad in ({"steps": 8}, {"guidance": 3.0}, {"negativePrompt": "blurry"}):
        with pytest.raises(PresetError, match="11스텝·CFG 없음"):
            video._prepare_text_to_video({"subject": "fox", "videoModel": LTX, **bad}, presets(), None)


def test_final_quality_keeps_the_scene_size_and_doubles_only_the_output():
    # 장면 크기(첫 프레임·1·2단계)는 미리보기와 같고 결과만 가로·세로 2배라, 같은 시드면 같은 장면이다.
    previz, _ = video._prepare_text_to_video({"subject": "fox", "concept": False}, presets(), None)
    final, _ = video._prepare_text_to_video({"subject": "fox", "concept": False, "videoQuality": "final"},
                                            presets(), None)
    assert (final["width"], final["height"]) == (previz["width"], previz["height"]) == (1920, 1088)
    assert (final["outputWidth"], final["outputHeight"], final["spatialUpscalings"]) == (3840, 2176, 2)
    assert (previz["outputWidth"], previz["outputHeight"], previz["spatialUpscalings"]) == (1920, 1088, 1)
    # 장면 크기는 64의 배수로 내리므로 결과는 늘 4배 디테일이 요구하는 128의 배수다.
    small, _ = video._prepare_text_to_video({"subject": "fox", "concept": False, "videoQuality": "final",
                                             "width": 1000, "height": 500}, presets(), None)
    assert (small["outputWidth"], small["outputHeight"]) == (1920, 896)


def test_config_rejects_impossible_ltx_settings(tmp_path):
    def ltx(change):
        return lambda d: change(d["videoModel"])

    for change, message in (
        (ltx(lambda m: m["detailingLora"].update(revision="main")), "detailingLora"),
        (ltx(lambda m: m["files"].update(transformer="../outside.safetensors")), "safetensors 경로"),
        (ltx(lambda m: m["files"].pop("audioVae")), "safetensors 경로"),
        (ltx(lambda m: m.update(steps=12)), "stageSteps의 합"),
        (ltx(lambda m: m["sampler"].update(kind="dmd")), "dfr"),
        (ltx(lambda m: m.update(sizeMultiple=32, width=1280, height=704)), "64의"),
        (ltx(lambda m: m.update(frames=120)), "8의 배수"),
        (ltx(lambda m: m.update(vaeTiling={"tile": 704, "overlap": 320})), "diffusers 모델 설정"),
        (ltx(lambda m: m.update(runtime="mlx")), "runtime"),
        (ltx(lambda m: m.update(quality="ultra")), "qualities"),
        (ltx(lambda m: m.update(qualities=[])), "qualities"),
        (ltx(lambda m: m["qualities"].append({"id": "previz", "spatialUpscalings": 1})), "qualities"),
        (ltx(lambda m: m["qualities"][1].update(spatialUpscalings=3)), "spatialUpscalings"),
        (lambda d: d["videoModels"][0].update(sizeMultiple=64), "32의 배수 크기"),
    ):
        with pytest.raises(PresetError, match=message):
            load_presets(write_presets(tmp_path, change))


def test_ltx_runs_as_one_measured_stage_with_its_pinned_files(tmp_path, monkeypatch):
    script = tmp_path / "fake_ltx_worker.py"
    script.write_text(FAKE_LTX_WORKER)
    monkeypatch.setattr(video, "ltx_python", lambda: Path(sys.executable))
    monkeypatch.setattr(video, "LTX_WORKER", script)
    monkeypatch.setattr(video, "video_python", lambda: tmp_path / "missing/python")
    store = JobStore(tmp_path / "jobs")
    runner = Runner(store, recipes={video.TEXT_TO_VIDEO.id: video.TEXT_TO_VIDEO})
    job = runner.run_job(runner.create("text-to-video", {
        "subject": "fox", "videoModel": LTX, "concept": False, "width": 320, "height": 256, "frames": 17, "seed": 4,
    })["id"])
    assert job["state"] == "done", job["error"]
    assert [s["name"] for s in job["stages"]] == ["video"]
    [stage] = job["stages"]
    assert stage["seconds"] > 0 and stage["peakMemoryBytes"] > 0 and stage["progress"] == 1.0
    sent = json.loads((store.job_dir(job["id"]) / "video/request.json").read_text())
    model = presets()["videoModel"]
    assert sent["files"] == model["files"] and sent["detailingLora"] == model["detailingLora"]
    assert sent["sampler"] == model["sampler"] and sent["seed"] == 4
    # Wan 전용 값은 LTX 요청에 싣지 않는다.
    assert not {"negativePrompt", "steps", "guidance", "vaeTiling", "transformer"} & set(sent)
    [clip] = job["assets"]
    meta = clip["meta"]
    assert meta["model"] == LTX and meta["runtime"] == "ltx-2" and meta["pipeline"] == "DFRPipeline"
    assert meta["steps"] == 11 and meta["guidance"] == 1.0 and meta["negativePrompt"] is None
    assert meta["audio"] == {"sampleRate": 24000, "seconds": 2.0}
    assert meta["detailingLora"] == model["detailingLora"]
    assert sent["spatialUpscalings"] == 1 and meta["videoQuality"] == "previz" and meta["spatialUpscalings"] == 1


def test_ltx_final_quality_sends_twice_the_scene_and_keeps_the_scene_sized_first_frame(fake_engine):
    store, runner = fake_engine
    request = image_job(store, size=(1200, 800))
    job = runner.run_job(runner.create("image-to-video", {
        **request, "motion": "the knight raises a sword", "videoQuality": "final",
        "width": 384, "height": 256, "frames": 17, "seed": 4,
    })["id"])
    assert job["state"] == "done", job["error"]
    sent = json.loads((store.job_dir(job["id"]) / "video/request.json").read_text())
    assert (sent["width"], sent["height"], sent["spatialUpscalings"]) == (768, 512, 2)
    meta = job["assets"][0]["meta"]
    assert (meta["width"], meta["height"], meta["sceneWidth"], meta["sceneHeight"]) == (768, 512, 384, 256)
    assert meta["videoQuality"] == "final" and meta["spatialUpscalings"] == 2
    # 첫 프레임은 장면 크기 그대로다. 미리보기와 같은 그림을 받아야 같은 장면이 나온다.
    with Image.open(store.resolve_file(job["id"], meta["inputImage"])) as first:
        assert first.size == (384, 256)


def test_a_missing_ltx_environment_points_at_its_setup_script(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ltx_python", lambda: tmp_path / "missing/python")
    store = JobStore(tmp_path / "jobs")
    runner = Runner(store, recipes={video.TEXT_TO_VIDEO.id: video.TEXT_TO_VIDEO})
    job = runner.run_job(runner.create("text-to-video", {"subject": "fox", "concept": False, "videoModel": LTX})["id"])
    assert job["state"] == "failed" and "setup_ltx.sh" in job["error"]


def test_h3_choice_is_pinned_cfg_free_and_snaps_to_its_vae_grid():
    model = next(m for m in presets()["videoModels"] if m["id"] == H3)
    assert model["runtime"] == "minimax-h3" and model["revision"] == "12253298adb81e36757eabebb81d2ba1c0cc70cc"
    params, _ = video._prepare_text_to_video({"subject": "fox", "videoModel": H3, "concept": False}, presets(), None)
    assert (params["width"], params["height"], params["frames"], params["fps"], params["steps"]) == (
        1344, 768, 124, 24, 50)
    # VAE가 17프레임을 5칸으로 묶어 17n+5, 5~15초(124~345프레임)다. 10초는 243프레임.
    for asked, snapped in ((243, 243), (250, 243), (130, 124), (345, 345)):
        params, _ = video._prepare_text_to_video({"subject": "fox", "videoModel": H3, "concept": False,
                                                  "frames": asked}, presets(), None)
        assert params["frames"] == snapped
    for bad in ({"frames": 120}, {"frames": 360}):
        with pytest.raises(PresetError):
            video._prepare_text_to_video({"subject": "fox", "videoModel": H3, **bad}, presets(), None)
    # 스텝 수는 품질 설정이라 요청마다 바꿀 수 있지만, CFG와 부정 프롬프트는 받을 자리가 없다.
    params, _ = video._prepare_text_to_video({"subject": "fox", "videoModel": H3, "steps": 30}, presets(), None)
    assert params["steps"] == 30
    for bad in ({"guidance": 3.0}, {"negativePrompt": "blurry"}):
        with pytest.raises(PresetError, match="CFG 없이"):
            video._prepare_text_to_video({"subject": "fox", "videoModel": H3, **bad}, presets(), None)


def test_config_rejects_impossible_h3_settings(tmp_path):
    def h3(change):
        return lambda d: change(next(m for m in d["videoModels"] if m["id"] == H3))

    def lora(change):
        return lambda d: change(next(m for m in d["videoModels"] if m["id"] == HYPERFLOW))

    for change, message in (
        (h3(lambda m: m.update(frames=125)), "17의 배수 \\+ 5"),
        (h3(lambda m: m.update(maxFrames=362)), "15초"),
        (h3(lambda m: m.update(frameOffset=1, frames=137, maxFrames=341, minFrames=18)), "17n\\+5"),
        (h3(lambda m: m.update(guidance=5.0)), "guidance 1.0"),
        (h3(lambda m: m.update(negativePrompt="blurry")), "부정 프롬프트"),
        (h3(lambda m: m.update(sampler={"kind": "dfr", "stageSteps": [8, 3]})), "sampler"),
        (h3(lambda m: m.update(sampler={"kind": "hyperflow"})), "stepLora와 함께"),
        (lora(lambda m: m.pop("sampler")), "stepLora와 함께"),
        (lora(lambda m: m["stepLora"].update(revision="main")), "40자리"),
        (lora(lambda m: m.update(steps=50)), "9점"),
        (h3(lambda m: m.update(revision="main")), "40자리"),
    ):
        with pytest.raises(PresetError, match=message):
            load_presets(write_presets(tmp_path, change))


def test_hyperflow_is_h3_with_a_pinned_lora_and_one_schedule():
    base, model = (next(m for m in presets()["videoModels"] if m["id"] == id) for id in (H3, HYPERFLOW))
    same = ("repo", "revision", "runtime", "width", "height", "frames", "maxFrames", "fps", "guidance", "encode")
    assert {key: model[key] for key in same} == {key: base[key] for key in same}
    assert model["stepLora"]["revision"] == "5bde94d7de3e78dafa2abc43ee2f280a1cb244e8"
    params, _ = video._prepare_text_to_video({"subject": "fox", "videoModel": HYPERFLOW, "concept": False}, presets(), None)
    assert params["steps"] == 9 and params["videoModelConfig"]["stepLora"] == model["stepLora"]
    for bad in ({"steps": 50}, {"steps": 8}, {"guidance": 3.0}, {"negativePrompt": "blurry"}):
        with pytest.raises(PresetError, match="고정"):
            video._prepare_text_to_video({"subject": "fox", "videoModel": HYPERFLOW, **bad}, presets(), None)


def test_h3_keeps_the_line_breaks_of_a_structured_prompt_and_others_do_not():
    fields = "integrated_multimodal_description:  [Shot 1] A fox.\n\n\n\noverall_soundscape: Wind.\nnon_diegetic_music: N/A\n"
    for model, sent in (
        (H3, "integrated_multimodal_description: [Shot 1] A fox.\n\noverall_soundscape: Wind.\nnon_diegetic_music: N/A"),
        (WAN, "integrated_multimodal_description: [Shot 1] A fox. overall_soundscape: Wind. non_diegetic_music: N/A"),
    ):
        params, _ = video._prepare_text_to_video(
            {"subject": "fox", "videoModel": model, "videoPrompt": fields}, presets(), None)
        assert params["videoPrompt"] == sent and params["videoPromptEdited"]
    long = "a" * 5000
    params, _ = video._prepare_text_to_video({"subject": "fox", "videoModel": H3, "videoPrompt": long}, presets(), None)
    assert params["videoPrompt"] == long
    for model, text in ((WAN, long), (H3, "a" * 8001)):
        with pytest.raises(PresetError, match="이하"):
            video._prepare_text_to_video({"subject": "fox", "videoModel": model, "videoPrompt": text}, presets(), None)


def test_hyperflow_hands_the_lora_to_the_worker_and_records_it(tmp_path, monkeypatch):
    script = tmp_path / "fake_h3_worker.py"
    script.write_text(FAKE_H3_WORKER)
    monkeypatch.setattr(video, "h3_python", lambda: Path(sys.executable))
    monkeypatch.setattr(video, "H3_WORKER", script)
    store = JobStore(tmp_path / "jobs")
    runner = Runner(store, recipes={video.TEXT_TO_VIDEO.id: video.TEXT_TO_VIDEO})
    job = runner.run_job(runner.create("text-to-video", {
        "subject": "fox", "concept": False, "videoModel": HYPERFLOW, "width": 320, "height": 256, "seed": 4})["id"])
    assert job["state"] == "done", job["error"]
    sent = json.loads((store.job_dir(job["id"]) / "video/request.json").read_text())
    lora = next(m for m in presets()["videoModels"] if m["id"] == HYPERFLOW)["stepLora"]
    assert sent["stepLora"] == lora and sent["steps"] == 9
    meta = job["assets"][0]["meta"]
    assert meta["model"] == HYPERFLOW and meta["sampler"] == {"kind": "hyperflow"}
    assert lora.items() <= meta["stepLora"].items() and meta["steps"] == 9


def test_h3_runs_as_three_measured_stages_with_sound(tmp_path, monkeypatch):
    script = tmp_path / "fake_h3_worker.py"
    script.write_text(FAKE_H3_WORKER)
    monkeypatch.setattr(video, "h3_python", lambda: Path(sys.executable))
    monkeypatch.setattr(video, "H3_WORKER", script)
    store = JobStore(tmp_path / "jobs")
    runner = Runner(store, recipes={r.id: r for r in (video.TEXT_TO_VIDEO, video.IMAGE_TO_VIDEO)})
    request = image_job(store, size=(1200, 800))
    job = runner.run_job(runner.create("image-to-video", {
        **request, "motion": "the knight raises a sword", "videoModel": H3,
        "width": 320, "height": 256, "frames": 124, "steps": 5, "seed": 4,
    })["id"])
    assert job["state"] == "done", job["error"]
    # 문장 인코더(32B)와 영상 모델(33B)이 함께 들어가지 않아 단계마다 새 프로세스다.
    assert [s["name"] for s in job["stages"]] == ["video-encode", "video", "video-decode"]
    assert all(s["seconds"] > 0 and s["peakMemoryBytes"] > 0 and s["progress"] == 1.0 for s in job["stages"])
    sent = json.loads((store.job_dir(job["id"]) / "video/request.json").read_text())
    assert sent["mode"] == "i2v" and sent["steps"] == 5 and sent["seed"] == 4
    assert not {"negativePrompt", "guidance", "vaeTiling", "files", "spatialUpscalings"} & set(sent)
    meta = job["assets"][0]["meta"]
    assert meta["model"] == H3 and meta["runtime"] == "minimax-h3" and meta["workflow"] == "fl2va"
    assert meta["pipeline"] == "MiniMaxH3ModularPipeline" and meta["flowShift"] == 12.0
    assert meta["steps"] == 5 and meta["guidance"] == 1.0 and meta["negativePrompt"] is None
    assert meta["audio"] == {"sampleRate": 32000, "channels": 2, "seconds": 5.0}
    files = {item["path"]: item["category"] for item in classify_job_files(store.job_dir(job["id"]), job)}
    assert files["video/scratch/condition.pt"] == files["video/scratch/audio.wav"] == "intermediate"


def test_a_missing_h3_environment_points_at_its_setup_script(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "h3_python", lambda: tmp_path / "missing/python")
    store = JobStore(tmp_path / "jobs")
    runner = Runner(store, recipes={video.TEXT_TO_VIDEO.id: video.TEXT_TO_VIDEO})
    job = runner.run_job(runner.create("text-to-video", {"subject": "fox", "concept": False, "videoModel": H3})["id"])
    assert job["state"] == "failed" and "setup_h3.sh" in job["error"]
