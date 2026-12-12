import numpy as np
import pytest
from PIL import Image

from local_assets_engine import imaging
from local_assets_engine.presets import PresetError, build_prompt, find_preset, load_presets
from local_assets_engine.recipes.image import prepare_image_params
from local_assets_engine.recipes.mesh import prepare_mesh_params


def test_repository_presets_are_valid():
    data = load_presets()
    assert {preset["kind"] for preset in data["presets"]} == {"2d", "3d", "video"}
    assert find_preset(data, "prop-3d")["kind"] == "3d"
    assert find_preset(data, data["video"]["defaultPreset"], kind="video")["removeBackground"] is False
    with pytest.raises(PresetError):
        find_preset(data, "item-icon", kind="3d")


def test_build_prompt_collapses_whitespace_and_appends_style():
    preset = {"prompt": "{subject}, icon"}
    assert build_prompt(preset, "  red   potion ", " watercolor ") == "red potion, icon, watercolor"
    with pytest.raises(PresetError):
        build_prompt(preset, "   ")


def test_load_presets_rejects_template_without_subject(tmp_path):
    path = tmp_path / "presets.json"
    path.write_text('{"presets": [{"id": "x", "kind": "2d", "prompt": "no slot"}]}')
    with pytest.raises(PresetError):
        load_presets(path)


def test_image_params_use_consecutive_seeds_and_preset_outputs():
    params = prepare_image_params({"subject": "fire sword", "preset": "pixel-art", "count": 3, "seed": 7}, load_presets())
    assert params["seeds"] == [7, 8, 9]
    assert params["pixelate"] == {"size": 64, "colors": 24}
    no_cutout = prepare_image_params({"subject": "x", "preset": "pixel-art", "removeBackground": "false"}, load_presets())
    assert no_cutout["pixelate"] is None and no_cutout["canvas"] is None
    with pytest.raises(PresetError):
        prepare_image_params({"subject": "x", "count": 99}, load_presets())


def test_image_model_revisions_are_the_ones_mflux_loads():
    # mflux pins each built-in repo to one commit; the preset records that commit, so a mflux
    # upgrade that moves a pin shows up here instead of as quietly different weights.
    from mflux.models.common.resolution.model_revisions import ModelRevisions

    data = load_presets()
    for model in [data["imageModel"], *data["imageModels"]]:
        if model.get("revision"):
            assert ModelRevisions.PINNED[model["repo"]] == model["revision"], model["id"]


def test_mesh_params_validate_choices():
    presets = load_presets()
    params = prepare_mesh_params({"meshModel": "trellis2", "pipelineType": "1024", "textureSize": "2048", "meshSeed": 5}, presets)
    assert params.pop("meshModelConfig") == presets["mesh"]
    assert params.pop("backgroundRemovalConfig") == presets["backgroundRemoval"]
    assert params == {"meshModel": "trellis2", "pipelineType": "1024", "textureSize": 2048, "targetFaces": 1000000,
                      "sizeMeters": 1.0, "meshSeed": 5, "audit": False,
                      "gameFaces": 0, "gameTextureSize": 2048}
    with pytest.raises(PresetError):
        prepare_mesh_params({"meshModel": "trellis2", "pipelineType": "4096"}, load_presets())
    with pytest.raises(PresetError, match="fovDegrees"):
        prepare_mesh_params({"meshModel": "trellis2", "fovDegrees": 30}, presets)


def test_pixal3d_1024_cascade_is_the_default_mesh_model():
    """User-approved 2026-12-12 after the same-seed comparison with TRELLIS.2 1024 (docs/DECISIONS.md)."""
    presets = load_presets()
    params = prepare_mesh_params({"meshSeed": 5}, presets)
    assert (params["meshModel"], params["pipelineType"], params["fovDegrees"]) == ("pixal3d", "1024_cascade", 20.0)
    assert params["meshModelConfig"]["repo"] == "TencentARC/Pixal3D"
    # Output settings stay shared with TRELLIS.2.
    assert (params["textureSize"], params["targetFaces"], params["sizeMeters"]) == (4096, 1_000_000, 1.0)


def test_unknown_default_mesh_model_is_refused(tmp_path):
    import json

    from local_assets_engine.paths import PRESETS_PATH

    data = json.loads(PRESETS_PATH.read_text("utf-8"))
    data["defaultMeshModel"] = "hunyuan3d"
    path = tmp_path / "presets.json"
    path.write_text(json.dumps(data), "utf-8")
    with pytest.raises(PresetError, match="defaultMeshModel"):
        load_presets(path)


def test_pixal3d_takes_its_own_resolutions_and_a_camera_field_of_view():
    presets = load_presets()
    params = prepare_mesh_params({"meshModel": "pixal3d", "pipelineType": "1536_cascade", "meshSeed": 5}, presets)
    assert params["meshModelConfig"]["repo"] == "TencentARC/Pixal3D"
    assert (params["meshModel"], params["pipelineType"], params["fovDegrees"]) == ("pixal3d", "1536_cascade", 20.0)
    assert prepare_mesh_params({"meshModel": "pixal3d", "fovDegrees": 12.5}, presets)["fovDegrees"] == 12.5
    # 0 asks the camera estimator (MoGe-1); a fraction of a degree is a typo, not a lens.
    assert prepare_mesh_params({"meshModel": "pixal3d", "fovDegrees": 0}, presets)["fovDegrees"] == 0
    for bad in ({"pipelineType": "1024"}, {"fovDegrees": 0.5}, {"fovDegrees": -1}, {"fovDegrees": 170}):
        with pytest.raises(PresetError):
            prepare_mesh_params({"meshModel": "pixal3d", **bad}, presets)
    with pytest.raises(PresetError, match="3D 모델"):
        prepare_mesh_params({"meshModel": "hunyuan3d"}, presets)


def test_alternative_mesh_models_must_pin_code_weights_and_naf(tmp_path):
    import json

    from local_assets_engine.paths import PRESETS_PATH

    data = json.loads(PRESETS_PATH.read_text("utf-8"))
    for breaks in (lambda m: m["naf"].update(commit="main"), lambda m: m["naf"].update(weightsSha256="x"),
                   lambda m: m["code"].update(commit="v1"), lambda m: m.update(revision="main"),
                   lambda m: m["defaults"].update(pipelineType="512"), lambda m: m.update(id="trellis2"),
                   lambda m: m["cameraEstimator"].update(revision="main"),
                   lambda m: m["cameraEstimator"]["code"].update(commit="v1"),
                   lambda m: m["cameraEstimator"]["utils3d"].update(commit="main"),
                   lambda m: (m.pop("cameraEstimator"), m["defaults"].update(fovDegrees=0))):
        broken = json.loads(json.dumps(data))
        breaks(broken["meshModels"][0])
        path = tmp_path / "presets.json"
        path.write_text(json.dumps(broken), "utf-8")
        with pytest.raises(PresetError):
            load_presets(path)


def _block(size=200, box=(50, 60, 150, 140)):
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    image.paste((200, 30, 30, 255), box)
    return image


def test_fit_to_canvas_centers_object_inside_padding():
    fitted = imaging.fit_to_canvas(_block(), 100, 100, padding=0.1)
    assert fitted.size == (100, 100)
    assert imaging.alpha_bbox(fitted) == (10, 18, 90, 82)


def test_fit_to_canvas_rejects_empty_cutout():
    with pytest.raises(ValueError):
        imaging.fit_to_canvas(Image.new("RGBA", (10, 10)), 8, 8)


def test_pixelate_limits_size_palette_and_hardens_alpha():
    image = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    for x in range(16, 112):
        for y in range(16, 112):
            image.putpixel((x, y), (x * 2, y * 2, 128, 255))
    small = imaging.pixelate(image, 32, 8)
    assert small.size == (32, 32)
    pixels = np.asarray(small)
    assert set(np.unique(pixels[:, :, 3]).tolist()) <= {0, 255}
    assert len({tuple(color) for color in pixels[pixels[:, :, 3] == 255][:, :3].tolist()}) <= 8


def test_cutout_checks_and_transparency_detection():
    image = _block()
    assert imaging.has_transparency(image)
    assert not imaging.has_transparency(Image.new("RGB", (4, 4)))
    checks = imaging.cutout_checks(image)
    assert checks["objectFound"] and not checks["touchesEdge"]
    assert 0 < checks["coverage"] < 1


def test_only_a_real_cutout_counts_as_transparent_input():
    from PIL import Image
    import numpy as np

    almost = np.full((256, 256, 4), 255, dtype=np.uint8)
    almost[0, 0, 3] = 254  # 한 픽셀만 거의 불투명한 알파
    assert imaging.has_transparency(Image.fromarray(almost))
    assert not imaging.has_cutout(Image.fromarray(almost))
    cutout = np.zeros((256, 256, 4), dtype=np.uint8)
    cutout[64:192, 64:192] = (200, 30, 30, 255)
    assert imaging.has_cutout(Image.fromarray(cutout))
    assert not imaging.has_cutout(Image.new("RGB", (8, 8)))
