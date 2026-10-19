"""Which code an engine runs: a content hash of the package and the presets.

``health.version`` stays at the package version, so it cannot tell an engine started before
a recipe was added from one started after. The app and the CLI compare this hash with the
checkout's current files before reusing an engine that is already running.
``electron-app/main/fingerprint.mjs`` computes the same value; the two must stay identical.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .paths import ROOT

# 저장소 기준 경로. 폴더는 아래의 모든 파일을, 파일은 그 자체를 센다.
SOURCES = ("src/local_assets_engine", "config/presets.json")


def _files(root: Path, relative: str) -> list[str]:
    path = root / relative
    if path.is_symlink():
        return []
    if path.is_file():
        return [relative]
    if not path.is_dir():
        return []
    found = []
    with os.scandir(path) as entries:
        for entry in entries:
            # 실행이 남기는 바이트코드와 Finder 파일은 코드가 아니다.
            if entry.name.startswith(".") or entry.name == "__pycache__" or entry.name.endswith(".pyc"):
                continue
            if entry.is_symlink():
                continue
            child = f"{relative}/{entry.name}"
            if entry.is_dir():
                found.extend(_files(root, child))
            elif entry.is_file():
                found.append(child)
    return found


def code_fingerprint(root: Path = ROOT) -> str:
    """16 hex digits over each file's relative path and SHA-256, in path order."""
    root = Path(root)
    digest = hashlib.sha256()
    for relative in sorted(name for source in SOURCES for name in _files(root, source)):
        content = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        digest.update(f"{relative}\0{content}\n".encode())
    return digest.hexdigest()[:16]


def build_info(root: Path = ROOT) -> dict[str, str]:
    return {"fingerprint": code_fingerprint(root), "root": str(Path(root))}
