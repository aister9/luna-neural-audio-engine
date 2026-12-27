import threading
import time
from pathlib import Path

import pytest

from lnae.training import sharing
from lnae.training.sharing import Pace


def test_pace_rests_in_proportion_to_work(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    now, rests = [0.0], []
    monkeypatch.setattr(sharing.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(sharing.time, "sleep", rests.append)
    pace = Pace(0.6, tmp_path / "PAUSE")
    for work in (0.06, 0.3, 30.0):
        now[0] += work
        pace()
    assert rests == pytest.approx([0.04, 0.2, 1.0])  # 60% work, and never a rest above a second
    with pytest.raises(ValueError, match="share"):
        Pace(0)


def test_pause_file_holds_the_training(tmp_path: Path) -> None:
    file = tmp_path / "PAUSE"
    file.touch()
    threading.Timer(0.5, file.unlink).start()
    begin = time.perf_counter()
    Pace(1.0, file)()
    assert time.perf_counter() - begin > 0.4
