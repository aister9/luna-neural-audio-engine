import math

import pytest
import torch

from lnae.datasets.functions import SIGNALS, make_splits
from lnae.models import MODEL_KINDS, FourierKANLayer, build_matched, count_parameters
from lnae.training.function_approximation import FunctionConfig, fit


def layer(n_in: int = 3, n_out: int = 5, order: int = 4) -> FourierKANLayer:
    return FourierKANLayer(n_in, n_out, order, torch.Generator().manual_seed(0))


def test_layer_matches_naive_definition() -> None:
    kan, x = layer(), torch.randn(7, 3)
    weight = kan.weight.view(5, 3, 2, 4)
    kx = x[:, None, :, None] * torch.arange(1, 5)
    naive = (weight[None, :, :, 0] * kx.cos() + weight[None, :, :, 1] * kx.sin()).sum((2, 3))
    assert torch.allclose(kan(x), naive + kan.bias, atol=1e-5)


def test_basis_is_shared_and_no_4d_tensor_is_saved() -> None:
    kan, shapes = layer(8, 100, 16), []

    def record(t: torch.Tensor) -> torch.Tensor:
        shapes.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        kan(torch.randn(32, 8, requires_grad=True))
    # weight is [100, 256]; anything batch-sized must not also grow with out_features
    assert max(math.prod(s) for s in shapes if s[0] == 32) == 32 * 8 * 32


def test_layer_gradcheck() -> None:
    kan = layer(2, 2, 3).double()
    kan.k = kan.k.double()
    assert torch.autograd.gradcheck(kan, torch.randn(3, 2, dtype=torch.float64, requires_grad=True))


def test_initial_output_variance_is_near_one() -> None:
    out = layer(64, 512, 16)(torch.randn(16, 64) * 3)
    assert out.var().item() == pytest.approx(1, rel=0.15)


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_initialisation_is_reproducible(kind: str) -> None:
    def build(seed: int) -> torch.Tensor:
        torch.rand(3)  # global RNG use must not matter
        model = build_matched(kind, [(0, 1)] * 4, 98, 64, 3, 16, seed)
        return torch.cat([p.flatten() for p in model.parameters()])

    assert torch.equal(build(1), build(1)) and not torch.equal(build(1), build(2))


@pytest.mark.parametrize(("n_in", "n_out", "width", "depth", "order"), [(4, 98, 64, 3, 16), (1, 1, 16, 2, 8)])
def test_parameter_counts_match(n_in: int, n_out: int, width: int, depth: int, order: int) -> None:
    counts = [count_parameters(build_matched(k, [(0, 1)] * n_in, n_out, width, depth, order, 0))
              for k in MODEL_KINDS]
    assert counts[1] == counts[2] == pytest.approx(counts[0], rel=0.02)


def test_inputs_are_normalised_from_physical_range() -> None:
    model = build_matched("fourier_kan", [(20, 100), (0, 4)], 1, 8, 1, 4, 0)
    out = model.normalize(torch.tensor([[20.0, 4.0], [60.0, 2.0]]))
    assert torch.allclose(out, torch.tensor([[-1.0, 1.0], [0.0, 0.0]]))


def test_kan_can_tell_the_ends_of_its_input_range_apart() -> None:
    model = build_matched("fourier_kan", [(0, 1)], 1, 8, 1, 4, 0)
    ends = model(torch.tensor([[0.0], [1.0]]))
    assert (ends[0] - ends[1]).abs() > 1e-3


def test_splits_are_identical_and_disjoint() -> None:
    a, b = make_splits("sine", 256, 0), make_splits("sine", 256, 0)
    assert all(torch.equal(a[s][0], b[s][0]) for s in a)
    assert len(torch.cat([a[s][0] for s in a]).unique()) == 768
    assert len(SIGNALS) == 5


@pytest.mark.parametrize("kind", ["fourier_kan", "siren"])
def test_model_learns_a_sine(kind: str) -> None:
    config = FunctionConfig(n_points=256, steps=300)
    assert fit(config, kind, "sine", 3e-3, 0, "cpu")[1]["test_nrmse"] < 0.1
