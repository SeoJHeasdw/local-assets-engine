"""What the video workers share: frame packing, key frames, timing and the check on the saved MP4.

``ltx_runner`` and ``h3_runner`` import this file inside their own environments, so it must not
import ``local_assets_engine``, and its top-level imports stay in the standard library.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any


def key_frames(count: int) -> dict[str, int]:
    return {"first": 0, "middle": (count - 1) // 2, "last": count - 1}


def to_bytes(frames):
    """[0, 1] float frames as 8-bit, computed in place: the same values as
    ``(np.clip(frames, 0, 1) * 255).round().astype(np.uint8)`` without two full float copies."""
    import numpy as np

    np.clip(frames, 0.0, 1.0, out=frames)
    np.multiply(frames, 255.0, out=frames)
    np.round(frames, out=frames)
    return frames.astype(np.uint8)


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
