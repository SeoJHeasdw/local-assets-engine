"""Shared test isolation from this machine's real engine state."""
import sys

import pytest

from local_assets_engine import paths, runner  # noqa: F401  runner가 가져간 이름도 바꾼다.

MACHINE_LANE = paths.generation_lock_path


@pytest.fixture(autouse=True)
def isolated_generation_lane(tmp_path_factory, monkeypatch):
    """Runners built without ``machine_lock_path`` use a per-test lane, not generation.lock.

    앱·CLI·다른 세션이 실제 생성을 돌리는 동안 그 잠금을 기다리면 테스트가 끝나지 않는다.
    한 테스트 안의 러너들은 한 기기처럼 같은 차선을 공유한다. 하위 프로세스는 각자 바꾼다.
    """
    lane = tmp_path_factory.mktemp("lane") / "generation.lock"

    def isolated():
        return lane

    isolated.isolated_lane = True
    for name, module in list(sys.modules.items()):
        if name != "local_assets_engine" and not name.startswith("local_assets_engine."):
            continue
        current = getattr(module, "generation_lock_path", None)
        # 테스트 중 처음 import된 모듈은 앞 테스트의 대체 함수를 쥐고 있을 수 있다.
        if current is MACHINE_LANE or getattr(current, "isolated_lane", False):
            monkeypatch.setattr(module, "generation_lock_path", isolated)
    return lane
