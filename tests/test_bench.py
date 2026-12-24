from local_assets_engine.bench import bench_rows, variant
from local_assets_engine.jobs import JobStore


def stage(name, seconds, peak=None, label=None):
    return {"name": name, "label": label or name, "state": "done", "seconds": seconds,
            "peakMemoryBytes": peak, "processes": []}


def test_generate_rows_are_grouped_per_model():
    job = {"params": {"imageModel": "flux2-klein-4b", "width": 1024, "height": 1024, "count": 2}}
    assert variant(job, stage("generate", 1)) == "flux2-klein-4b · 1024x1024 ×2"
    older = {"params": {"imageModel": "z-image-turbo", "width": 1024, "height": 1024, "count": 2}}
    assert variant(older, stage("generate", 1)) != variant(job, stage("generate", 1))


def test_mesh_and_post_rows_carry_their_own_settings():
    job = {"params": {"pipelineType": "512", "textureSize": 1024, "targetFaces": 30000}}
    assert variant(job, stage("mesh", 1)) == "512 · tex 1024"
    assert variant(job, stage("post", 1)) == "faces 30000"
    assert variant(job, stage("cutout", 1)) == ""


def test_previz_rows_separate_the_renderers():
    job = {"params": {"renderer": "eevee", "width": 960, "height": 540, "shots": [{}, {}]}}
    assert variant(job, stage("previz", 1)) == "eevee · 960x540 · 샷 2"
    cheap = {"params": {"renderer": "workbench", "width": 960, "height": 540, "shots": [{}, {}]}}
    assert variant(cheap, stage("previz", 1)) != variant(job, stage("previz", 1))


def test_rows_summarise_time_and_peak_memory(tmp_path):
    store = JobStore(tmp_path)
    params = {"imageModel": "flux2-klein-4b", "width": 1024, "height": 1024, "count": 2}
    for seconds, peak in [(40.0, 20 * 2**30), (60.0, 24 * 2**30)]:
        job = store.create("image", params, "t")
        store.update(job["id"], lambda record, s=seconds, p=peak: record.update(
            state="done", stages=[stage("generate", s, p, "이미지 생성")]))
    rows = bench_rows(store)
    assert len(rows) == 1
    row = rows[0]
    assert (row["runs"], row["medianSeconds"], row["maxSeconds"]) == (2, 50.0, 60.0)
    assert row["maxPeakMemoryBytes"] == 24 * 2**30
    assert row["label"] == "이미지 생성"


def test_video_and_quality_stages_separate_actual_cost_conditions(tmp_path):
    store = JobStore(tmp_path)
    for width, height, frames, steps, seconds in [(512, 288, 17, 4, 60), (1280, 704, 121, 50, 5400)]:
        job = store.create("text-to-video", {"videoModel": "wan", "width": width, "height": height,
                           "frames": frames, "steps": steps, "guidance": 5}, "t")
        store.update(job["id"], lambda j, s=seconds: j.update(state="done", stages=[stage("video", s)]))
    assert sorted(row["medianSeconds"] for row in bench_rows(store)) == [60, 5400]
    master = {"params": {"pipelineType": "512", "targetFaces": 1000000, "textureSize": 4096}}
    other = {"params": {"pipelineType": "512", "targetFaces": 10000, "textureSize": 1024}}
    for name in ("surface", "texture-master", "post-master", "optimize-master"):
        assert variant(master, stage(name, 1)) != variant(other, stage(name, 1))


def test_rows_carry_the_machine_wide_memory_that_decides_whether_36gb_held(tmp_path):
    store = JobStore(tmp_path)
    params = {"pipelineType": "1024", "textureSize": 4096}
    gib = 2**30
    for seconds, system in [(1205.3, {"peakSwapBytes": 18 * gib, "minFreePercent": 9, "peakTreeRssBytes": 15 * gib}),
                            (1472.2, {"peakSwapBytes": 0, "minFreePercent": 31}), (1338.7, None)]:
        job = store.create("image-to-3d", params, "t")
        record = {**stage("mesh", seconds, 37 * gib), "system": system}
        store.update(job["id"], lambda j, r=record: j.update(state="done", stages=[r]))
    [row] = bench_rows(store)
    assert (row["maxPeakMemoryBytes"], row["maxPeakSwapBytes"], row["minFreePercent"]) == (37 * gib, 18 * gib, 9)
    assert (row["runs"], row["systemRuns"], row["differs"]) == (3, 2, None)


def test_rows_say_how_much_of_the_measured_time_ran_under_heavy_thermal_pressure(tmp_path):
    store = JobStore(tmp_path)
    for seconds, system in [(5900.0, {"peakThermalPressure": 2, "thermalSamples": 90, "heavyThermalSamples": 72}),
                            (4800.0, {"peakThermalPressure": 1, "thermalSamples": 30, "heavyThermalSamples": 0}),
                            (5100.0, {"peakSwapBytes": 0, "minFreePercent": 20})]:
        job = store.create("text-to-video", {"videoModel": "minimax-h3"}, "t")
        record = {**stage("video", seconds), "system": system}
        store.update(job["id"], lambda j, r=record: j.update(state="done", stages=[r]))
    [row] = bench_rows(store)
    # 표본 120개 중 72개가 높음 이상: 이 줄의 시간 일부는 감속된 칩의 시간이다. 표본 없는 실행은 비율에서 빠진다.
    assert (row["maxThermalPressure"], row["heavyThermalPercent"], row["thermalRuns"], row["runs"]) == (2, 60, 2, 3)


def test_rows_with_the_same_label_say_what_sets_them_apart(tmp_path):
    store = JobStore(tmp_path)
    config = {"id": "flux2-klein-4b", "repo": "black-forest-labs/FLUX.2-klein-4B", "quantize": 8}
    base = {"imageModel": "flux2-klein-4b", "width": 1024, "height": 1024, "count": 1}
    for recipe, params in [("image", {**base, "imageModelConfig": config}), ("image", base),
                           ("text-to-3d", {**base, "imageModelConfig": config})]:
        job = store.create(recipe, params, "t")
        store.update(job["id"], lambda j: j.update(state="done", stages=[stage("generate", 20)]))
    mesh = {"repo": "microsoft/TRELLIS.2-4B", "revision": "af44b45f2e35a493886929c6d786e563ec68364d"}
    for config_revision in (mesh, {**mesh, "revision": "0123456789abcdef0123456789abcdef01234567"}):
        job = store.create("image-to-3d", {"pipelineType": "1024", "textureSize": 4096,
                                           "meshModelConfig": config_revision}, "t")
        store.update(job["id"], lambda j: j.update(state="done", stages=[stage("mesh", 600)]))
    rows = bench_rows(store)
    generate = [row for row in rows if row["stage"] == "generate"]
    assert len({row["variant"] for row in generate}) == 1 and len(generate) == 3
    notes = sorted(row["differs"] for row in generate)
    assert notes[0].startswith("image · imageModelConfig #") and notes[1] == "image · imageModelConfig 없음"
    assert notes[2].startswith("text-to-3d · imageModelConfig #")
    meshes = sorted(row["differs"] for row in rows if row["stage"] == "mesh")
    assert meshes == ["meshModelConfig.revision 01234567", "meshModelConfig.revision af44b45f"]


def test_the_cli_table_keeps_columns_aligned_with_korean_text():
    from local_assets_engine.cli import _width, bench_table

    gib = 2**30
    rows = [{"stage": "mesh", "variant": "1024 · tex 4096", "differs": "image-to-3d", "runs": 2,
             "medianSeconds": 1338.7, "maxSeconds": 1472.2, "maxPeakMemoryBytes": 37 * gib,
             "maxPeakSwapBytes": 18 * gib, "minFreePercent": 9, "systemRuns": 1},
            {"stage": "previz", "variant": "eevee · 960x540 · 샷 6", "differs": None, "runs": 1,
             "medianSeconds": 20.3, "maxSeconds": 20.3, "maxPeakMemoryBytes": None,
             "maxPeakSwapBytes": None, "minFreePercent": None, "systemRuns": 0}]
    rows[0].update(maxThermalPressure=2, heavyThermalPercent=60, thermalRuns=1)
    lines = bench_table(rows).splitlines()
    assert "스왑 최대(GB)" in lines[0] and "여유 최저(%)" in lines[0] and "열 높음(%)" in lines[0]
    assert "18.00*" in lines[1] and " 9*" in lines[1] and " 60*" in lines[1] and lines[1].endswith("image-to-3d")
    assert lines[-2].startswith("* 기기 메모리") and lines[-1].startswith("* 열 높음")
    # 오른쪽 정렬한 숫자 열(최대 메모리)의 끝이 줄마다 같은 화면 칸에 온다.
    def end(line, cell):
        return _width(line[:line.index(cell) + len(cell)])

    assert end(lines[0], "최대 메모리(GB)") == end(lines[1], "37.00")
    assert end(lines[0], "횟수") == end(lines[1], " 2 ") - 1 == end(lines[2], " 1 ") - 1
