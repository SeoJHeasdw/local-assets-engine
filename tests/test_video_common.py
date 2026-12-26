import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from local_assets_engine.workers import video_common as common

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = [ROOT / "engines" / name / ".venv/bin/python" for name in ("ltx-2", "minimax-h3")]


def test_in_place_frame_packing_matches_the_float_expression():
    frames = np.random.default_rng(5).normal(0.5, 0.6, (3, 8, 8, 3)).astype(np.float32)
    frames[0, 0, 0] = [0.5 / 255, 254.5 / 255, 1.0]
    expected = (np.clip(frames, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    assert common.to_bytes(frames.copy()).tobytes() == expected.tobytes()


def test_key_frames_are_the_first_middle_and_last(tmp_path):
    assert common.key_frames(9) == {"first": 0, "middle": 4, "last": 8}
    assert common.key_frames(124) == {"first": 0, "middle": 61, "last": 123}
    common.save_frame(np.full((4, 6, 3), 200, np.uint8), tmp_path / "last.png")
    with Image.open(tmp_path / "last.png") as saved:
        assert saved.size == (6, 4) and saved.getpixel((0, 0)) == (200, 200, 200)


@pytest.mark.parametrize("python", ENVIRONMENTS, ids=lambda path: path.parts[-4])
def test_saved_video_is_decoded_before_it_counts_as_written(tmp_path, python):
    """Runs where the workers run: each video environment decodes with its own bundled ffmpeg."""
    if not python.exists():
        pytest.skip("영상 환경이 설치되지 않았다")
    script = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(ROOT / 'src/local_assets_engine/workers')!r})
import imageio_ffmpeg, numpy as np
from video_common import verify_video
path = Path({str(tmp_path)!r}) / "ok.mp4"
writer = imageio_ffmpeg.write_frames(str(path), (64, 48), fps=8, codec="libx264", macro_block_size=None)
writer.send(None)
for _ in range(5):
    writer.send(np.zeros((48, 64, 3), np.uint8).tobytes())
writer.close()
refused = []
def refuse(path, *wanted):
    try:
        verify_video(path, *wanted)
    except SystemExit as error:
        refused.append(str(error))
truncated, empty = path.with_name("truncated.mp4"), path.with_name("empty.mp4")
truncated.write_bytes(path.read_bytes()[:1024])
empty.touch()
refuse(truncated, 5, 64, 48)
refuse(empty, 5, 64, 48)
refuse(path, 6, 64, 48)
refuse(path, 5, 48, 64)
print(json.dumps({{"ok": verify_video(path, 5, 64, 48), "refused": refused}}))
"""
    done = subprocess.run([str(python), "-I", "-c", script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.splitlines()[-1])
    assert result["ok"] == {"frames": 5, "width": 64, "height": 48, "bytes": (tmp_path / "ok.mp4").stat().st_size}
    truncated, empty, short, turned = result["refused"]
    assert "디코드할 수 없습니다" in truncated and "저장되지 않았습니다" in empty
    assert "5프레임" in short and "요청 64×48·6프레임" in short and "요청 48×64" in turned
