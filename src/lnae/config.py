"""Strict YAML -> dataclass loading, and seeding."""

from __future__ import annotations

import dataclasses
import random
import typing
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
import yaml

T = TypeVar("T")


def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Build a (nested) dataclass; unknown keys are errors, not silently ignored."""
    hints = typing.get_type_hints(cls)
    unknown = set(data) - set(hints)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for key, value in data.items():
        hint = hints[key]
        if dataclasses.is_dataclass(hint):
            value = from_dict(typing.cast(type, hint), value)
        elif isinstance(value, list):
            value = tuple(value)
        elif hint is float:
            value = float(value)  # YAML reads "1e-3" as a string
        kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path, cls: type[T]) -> T:
    with open(path, encoding="utf-8") as handle:
        return from_dict(cls, yaml.safe_load(handle) or {})


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
