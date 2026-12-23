"""ADSR envelopes and control-rate to audio-rate interpolation."""

from __future__ import annotations

import torch
from torch import Tensor


def adsr(
    times: Tensor, attack: Tensor, decay: Tensor, sustain: Tensor, release: Tensor, gate: Tensor
) -> Tensor:
    """Linear ADSR at note-relative `times` in seconds ([T] or [B, T]) -> [B, T].

    The other arguments are [B]. `gate` is the note-off time. Because evaluation depends
    only on absolute note time, any segment of a note gets the correct state. Releasing
    during attack or decay starts from the level reached at that moment.
    """
    attack, decay, sustain, release, gate = (
        p.unsqueeze(-1) for p in (attack, decay, sustain, release, gate)
    )

    def held(t: Tensor) -> Tensor:
        rise = (t / attack.clamp_min(1e-5)).clamp(0, 1)
        fall = ((t - attack) / decay.clamp_min(1e-5)).clamp(0, 1)
        return rise * (1 - (1 - sustain) * fall)

    fade = 1 - ((times - gate) / release.clamp_min(1e-5)).clamp(0, 1)
    return held(torch.minimum(times, gate)) * fade


def upsample_control(frames: Tensor, hop: int) -> Tensor:
    """Linearly interpolate [B, F] or [B, F, C] to (F - 1) * hop samples.

    Frame i lies exactly on sample i * hop. The last frame is only the right-hand
    end point, so consecutive blocks share one frame and join without a step.
    """
    if frames.shape[1] < 2:
        raise ValueError("need at least two control frames")
    left, right = frames[:, :-1].unsqueeze(2), frames[:, 1:].unsqueeze(2)
    ramp = torch.arange(hop, device=frames.device, dtype=frames.dtype) / hop
    ramp = ramp.view(1, 1, hop, *([1] * (frames.dim() - 2)))
    return (left + (right - left) * ramp).flatten(1, 2)
