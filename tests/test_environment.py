from pathlib import Path

import pytest
import torch

from lnae.config import from_dict
from lnae.dsp import SynthConfig
from lnae.environment import exercise_cuda, inspect_environment


def test_report_matches_torch(tmp_path: Path) -> None:
    report = inspect_environment(tmp_path)
    assert report.cuda_available == torch.cuda.is_available()
    assert report.disk_free_gib > 0
    assert report.ram_gib and report.ram_gib > 1


def test_low_disk_is_a_problem(tmp_path: Path) -> None:
    report = inspect_environment(tmp_path, min_disk_gib=1e9)
    assert not report.ok and any("disk" in p for p in report.problems)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_kernels_agree_with_cpu() -> None:
    assert exercise_cuda() < 1e-5


def test_config_rejects_unknown_keys() -> None:
    assert from_dict(SynthConfig, {"sample_rate": 48000}).hop == 192
    with pytest.raises(ValueError, match="sampel_rate"):
        from_dict(SynthConfig, {"sampel_rate": 48000})
