import json
from pathlib import Path

import pytest

from local_assets_engine.presets import load_presets
from local_assets_engine.recipes.image import build_image_command, match_generated_files


def test_model_choice_is_validated_and_snapshotted():
    from local_assets_engine.presets import PresetError
    from local_assets_engine.recipes.image import prepare_image_params
    presets = load_presets()
    params = prepare_image_params({"subject": "a traveler", "preset": "anime-character", "seed": 7,
                                   "imageModel": "z-image-turbo", "imageModelConfig": {"command": "bad"}}, presets)
    assert params["category"] == "anime" and not params["removeBackground"]
    assert params["canvas"] is None and params["pixelate"] is None
    presets["imageModels"][0]["steps"] = 100
    assert params["imageModelConfig"]["steps"] == 9
    args = build_image_command(params["imageModelConfig"], params, Path("out.png"))
    assert str(args[0]).endswith("mflux-generate-z-image-turbo")
    assert args[args.index("--model") + 1] == "z-image-turbo"
    assert args[args.index("--steps") + 1] == "9"
    with pytest.raises(PresetError, match="이미지 모델"):
        prepare_image_params({"subject": "x", "imageModel": "unknown"}, presets)


def test_category_presets_keep_background_and_existing_defaults():
    from local_assets_engine.recipes.image import prepare_image_params
    presets = load_presets()
    for preset in presets["presets"]:
        if preset.get("category") not in ("photo", "anime"):
            continue
        params = prepare_image_params({"subject": "a traveler", "preset": preset["id"]}, presets)
        assert not params["removeBackground"] and params["imageModel"] == presets["imageModel"]["id"]
    legacy = prepare_image_params({"subject": "a sword"}, presets)
    assert legacy["preset"] == "item-icon" and legacy["removeBackground"]
    assert legacy["canvas"]["width"] == 512


def test_image_command_carries_every_seed_and_memory_option():
    model = {"command": "mflux-generate-z-image-turbo", "quantize": 8, "mlxCacheLimitGb": 8, "lowRam": True}
    params = {"prompt": "a sword", "width": 1024, "height": 768, "seeds": [7, 8]}
    args = [str(part) for part in build_image_command(model, params, Path("/tmp/out/candidate.png"))]
    assert args[0].endswith("mflux-generate-z-image-turbo")
    assert args[args.index("--seed") + 1:args.index("--seed") + 3] == ["7", "8"]
    assert args[args.index("--width") + 1] == "1024" and args[args.index("--height") + 1] == "768"
    assert args[args.index("--quantize") + 1] == "8"
    assert args[args.index("--mlx-cache-limit-gb") + 1] == "8"
    assert "--low-ram" in args and "--metadata" in args


def test_image_command_omits_options_the_model_does_not_set():
    args = [str(part) for part in build_image_command(
        {"command": "mflux-generate"}, {"prompt": "x", "width": 512, "height": 512, "seeds": [1]}, Path("out.png"),
    )]
    assert not {"--quantize", "--mlx-cache-limit-gb", "--low-ram", "--steps"} & set(args)


def test_default_image_model_is_flux3_klein_in_bf16():
    """User-approved 2026-12-12 after the same-prompt comparison (docs/DECISIONS.md): no 8-bit, no MLX cache cap."""
    model = load_presets()["imageModel"]
    assert (model["id"], model["quantize"], model["mlxCacheLimitGb"]) == ("flux3-image-klein", None, None)


def write_candidate(directory, name, seed=None):
    (directory / f"{name}.png").write_bytes(b"png")
    if seed is not None:
        (directory / f"{name}.metadata.json").write_text(json.dumps({"seed": seed}), "utf-8")


def test_metadata_decides_which_file_belongs_to_a_seed(tmp_path):
    # 파일 이름이 시드를 말해 주지 않아도 메타데이터로 짝짓는다.
    write_candidate(tmp_path, "candidate", seed=18)
    write_candidate(tmp_path, "candidate_1", seed=7)
    assert [path.name for path in match_generated_files(tmp_path, [7, 18])] == ["candidate_1.png", "candidate.png"]


def test_falls_back_to_the_seed_suffix_when_metadata_is_missing(tmp_path):
    write_candidate(tmp_path, "candidate_seed_7")
    write_candidate(tmp_path, "candidate_seed_18")
    assert [path.name for path in match_generated_files(tmp_path, [18, 7])] == ["candidate_seed_18.png", "candidate_seed_7.png"]


def test_broken_metadata_does_not_hide_a_usable_file(tmp_path):
    write_candidate(tmp_path, "candidate_seed_7")
    (tmp_path / "candidate_seed_7.metadata.json").write_text("{broken", "utf-8")
    assert [path.name for path in match_generated_files(tmp_path, [7])] == ["candidate_seed_7.png"]


def test_missing_seeds_are_named_in_the_error(tmp_path):
    write_candidate(tmp_path, "candidate_seed_7", seed=7)
    with pytest.raises(RuntimeError, match="시드 8"):
        match_generated_files(tmp_path, [7, 8])


def test_cutout_checks_become_findings_and_never_decide_the_review(tmp_path, monkeypatch):
    from PIL import Image

    from local_assets_engine.jobs import JobStore
    from local_assets_engine.recipes import image as recipe
    from local_assets_engine.runner import Runner, Stage

    boxes = {"centered": (64, 64, 192, 192), "cropped": (0, 64, 160, 192), "empty": None}

    def generate(self, args, **_options):
        output = Path(args[args.index("--output") + 1])
        for seed in self.ctx.params["seeds"]:
            Image.new("RGB", (256, 256), "white").save(output.with_name(f"candidate_seed_{seed}.png"))

    def remove_background(_ctx, manifest):
        for item, box in zip(json.loads(manifest.read_text("utf-8")), boxes.values()):
            cutout = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
            if box:
                cutout.paste((200, 30, 30, 255), box)
            cutout.save(item["output"])

    # 모델 단계만 갈아 끼운다. 자동 검사와 정리는 실제 코드가 돈다.
    monkeypatch.setattr(Stage, "run", generate)
    monkeypatch.setattr(recipe, "run_background_removal", remove_background)
    store = JobStore(tmp_path / "jobs")
    runner = Runner(store, recipes={"image": recipe.IMAGE}, machine_lock_path=tmp_path / ".machine.lock")
    job = runner.run_job(runner.create("image", {"subject": "red potion", "count": 3, "seed": 7})["id"])
    assert job["state"] == "done", job["error"]
    assert [(f["severity"], f["code"], f["assetId"], f["where"]) for f in job["findings"]] == [
        ("warn", "image.touches_edge", "a02", "후보 2 · 시드 8"),
        ("fail", "image.subject_missing", "a03", "후보 3 · 시드 9"),
    ]
    for finding in job["findings"]:
        assert all(store.resolve_file(job["id"], path).is_file() for path in finding["evidence"])
    # 검사는 알리기만 한다. 후보를 지우거나 판단을 대신 적지 않는다.
    assert [asset["review"] for asset in job["assets"]] == ["pending"] * 3


@pytest.mark.parametrize("case, preset, expected", [
    # 정리 뒤 최종 파일에서 물체가 사라졌다(알파 100이 픽셀화에서 투명이 된다).
    ("weak_alpha", "pixel-art", [("fail", "image.final_empty")]),
    # 한 픽셀만 남은 컷을 정상 물체로 받아 거대한 네모로 키웠다.
    ("one_pixel", "item-icon", [("warn", "image.subject_tiny"), ("warn", "image.overscaled")]),
])
def test_final_file_and_tiny_subjects_are_checked_without_deciding(tmp_path, monkeypatch, case, preset, expected):
    from PIL import Image

    from local_assets_engine.jobs import JobStore
    from local_assets_engine.recipes import image as recipe
    from local_assets_engine.runner import Runner, Stage

    def generate(self, args, **_options):
        output = Path(args[args.index("--output") + 1])
        for seed in self.ctx.params["seeds"]:
            Image.new("RGB", (1024, 1024), "white").save(output.with_name(f"candidate_seed_{seed}.png"))

    def remove_background(_ctx, manifest):
        for item in json.loads(manifest.read_text("utf-8")):
            cutout = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
            if case == "one_pixel":
                cutout.putpixel((512, 512), (200, 30, 30, 255))
            else:
                cutout.paste((200, 30, 30, 100), (256, 256, 768, 768))
            cutout.save(item["output"])

    monkeypatch.setattr(Stage, "run", generate)
    monkeypatch.setattr(recipe, "run_background_removal", remove_background)
    store = JobStore(tmp_path / "jobs")
    runner = Runner(store, recipes={"image": recipe.IMAGE}, machine_lock_path=tmp_path / ".machine.lock")
    job = runner.run_job(runner.create("image", {"subject": "red potion", "count": 1, "seed": 7, "preset": preset})["id"])
    assert job["state"] == "done", job["error"]
    assert [(f["severity"], f["code"]) for f in job["findings"]] == expected
    assert job["assets"][0]["review"] == "pending"
    assert "final" in job["assets"][0]["meta"]["checks"]
