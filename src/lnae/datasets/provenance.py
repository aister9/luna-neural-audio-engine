"""License tracking. A checkpoint inherits the restrictions of all its training data."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Provenance:
    dataset: str
    source: str
    license: str
    commercial_use: bool


def check_purpose(purpose: str, data: Iterable[Provenance]) -> None:
    """Refuse to train a commercial checkpoint on any dataset not cleared for it."""
    if purpose not in ("research", "commercial"):
        raise ValueError(f"purpose must be research or commercial, got {purpose!r}")
    blocked = [p.dataset for p in data if not p.commercial_use]
    if purpose == "commercial" and blocked:
        raise PermissionError(f"not cleared for commercial checkpoints: {blocked}")
