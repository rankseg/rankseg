"""Check the opt-in CUDA C++ path independently of Triton."""

import math

import pytest
import torch

from rankseg import RankSEG, rankseg_rma
from rankseg.functional import rankseg

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def decode(p, *, output_mode="multilabel", **kwargs):
    return rankseg_rma(p, output_mode=output_mode, dinkelbach=True, **kwargs)


def assert_optimal(p, mask, prune=0):
    dim = p.size(-1)
    x = p.double()
    mu = x.sum(-1)
    actual = 2 * (x * mask).sum(-1) / (mu + mask.sum(-1) + 1)
    prefix = x.sort(descending=True).values.cumsum(-1)
    k = torch.arange(1, dim + 1, device=x.device)
    optimum = (2 * prefix / (mu[..., None] + k + 1)).amax(-1)
    optimum = torch.where(x.amax(-1) > prune, optimum, 0.0)
    torch.testing.assert_close(actual, optimum, rtol=0, atol=1e-11)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dim", [1, 31, 1024, 1025, 8193, 65537, 1_048_576])
@requires_cuda
def test_full_sort_objective(dtype, dim):
    g = torch.Generator(device="cuda").manual_seed(3401)
    p = torch.rand((1, 5, dim), device="cuda", dtype=dtype, generator=g)
    p[0, 1].zero_()
    p[0, 2].fill_(0.5)
    p[0, 3].fill_(0.99)
    # Thousands of equal keys across tile boundaries, including partial tiles.
    p[0, 4] = (p[0, 4] * 4).floor() / 16 + 0.3125
    mask = decode(p, pruning_prob=0)
    assert_optimal(p, mask)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@requires_cuda
def test_exhaustive_small(dtype):
    p = (
        torch.tensor(
            [[0, 0, 0, 0], [1, 0.5, 0.25, 0.1], [0.1, 0.3, 0.3, 0.4], [0.7, 0.7, 0.7, 0.7]], dtype=dtype, device="cuda"
        )
        .view(4, 1, 2, 2)
        .transpose(2, 3)
    )
    mask = decode(p, pruning_prob=0)
    assert mask.shape == p.shape
    x = p.double().flatten(2).cpu()
    choices = ((torch.arange(16)[:, None] >> torch.arange(4)) & 1).double()

    def score(m):
        return (x * m).sum(-1) / (x.sum(-1) + m.sum(-1) + 1)

    torch.testing.assert_close(score(mask.cpu().flatten(2)).flatten(), score(choices).amax(1))


@pytest.mark.parametrize("policy", ["max_score", "void"])
@requires_cuda
def test_multiclass_and_pruning(policy):
    p = torch.tensor(
        [
            [[0.9, 0.8, 0.1, 0], [0.7, 0, 0.8, 0], [0.3, 0.3, 0.4, 0.4]],
            [[0.2, 0.1, 0.3, 0], [0.1, 0.4, 0.1, 0], [0.1, 0.1, 0.2, 0]],
        ],
        device="cuda",
    )
    opts = dict(output_mode="multiclass", unassigned_policy=policy)
    assert torch.equal(decode(p, **opts), rankseg_rma(p, **opts))
    assert not decode(p)[1].any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@requires_cuda
def test_multiclass_partial_tile(dtype):
    # Exercise all four offsets per thread, a partial tile and tied classes.
    g = torch.Generator(device="cuda").manual_seed(3401)
    p = torch.rand((2, 5, 1795), device="cuda", dtype=dtype, generator=g)
    p[:, 1] = p[:, 0]
    p[:, 2].zero_()
    for policy in ("max_score", "void"):
        opts = dict(output_mode="multiclass", unassigned_policy=policy)
        # Classes 0 and 1 are identical. The reference may pick either
        # after FP32 reductions, while CUDA breaks ties by lowest index.
        expected = rankseg_rma(p, **opts)
        assert torch.equal(decode(p, **opts), expected.masked_fill(expected == 1, 0))


@requires_cuda
def test_graph_dynamic_candidate_count():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        p = torch.ones((2, 3, 16387), device="cuda")
        decode(p, check_values=False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            mask = decode(p, check_values=False)
        for value in (0.0, 0.5, 1.0, None):
            p.uniform_() if value is None else p.fill_(value)
            graph.replay()
            assert torch.equal(mask, decode(p))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("value", [-0.1, 1.1, torch.nan, torch.inf, -torch.inf])
@requires_cuda
def test_fused_validation(dtype, value):
    p = torch.zeros(2, 3, 1025, device="cuda", dtype=dtype)
    if not math.isfinite(value):
        p[0, 0, 0] = -1  # A nonfinite value must take precedence across blocks.
    p[-1, -1, -1] = value
    message = "range" if math.isfinite(value) else "finite"
    with pytest.raises(ValueError, match=message):
        decode(p, pruning_prob=0.9)
    p.zero_()
    p[-1, -1, -1] = 1
    assert torch.equal(decode(p), decode(p, check_values=False))


@requires_cuda
def test_validation():
    with pytest.raises(ValueError, match="finite"):
        decode(torch.full((1, 1, 4), torch.nan, device="cuda"), check_values=True)
    assert decode(torch.empty(0, 3, 4, device="cuda")).shape == (0, 3, 4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@requires_cuda
def test_threshold_ties_and_concentrated_values(dtype):
    # Selecting 0.75 alone ties with selecting both. At t=0.25 the
    # strict threshold must omit the second key.
    tie = torch.tensor([[[0.75, 0.25]]], device="cuda", dtype=dtype)
    assert decode(tie).tolist() == [[[True, False]]]
    p = torch.full((4, 1, 8195), 0.49, device="cuda", dtype=dtype)
    p[0, :, 0] = 0.95
    p[1, :, ::2] = 0.0
    p[2, :, ::3] = torch.nextafter(p[2, :, ::3], torch.ones_like(p[2, :, ::3]))
    p[3, :, :] = torch.logspace(-30, -1, p.size(-1), device="cuda", dtype=dtype)
    actual = decode(p, pruning_prob=0)
    assert_optimal(p, actual)


@requires_cuda
def test_dinkelbach_dispatch():
    p = torch.rand(2, 3, 1025, device="cuda")
    opts = dict(dinkelbach=True, check_values=False)
    expected = rankseg_rma(p, **opts)
    assert torch.equal(rankseg(p, **opts), expected)
    assert torch.equal(RankSEG(**opts)(p), expected)
    assert torch.equal(rankseg_rma(p, dinkelbach=True), expected)


@pytest.mark.parametrize("opts", [{"metric": "iou"}, {"smooth": 1}])
@requires_cuda
def test_dinkelbach_rejects_other_objectives(opts):
    with pytest.raises(ValueError, match="Dinkelbach"):
        decode(torch.rand(1, 2, 32, device="cuda"), **opts)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@requires_cuda
def test_tiny_probabilities(dtype):
    # Only the larger probability should be selected.
    x = torch.tensor([[[1e-25, 1e-26, 0.0]]], device="cuda", dtype=dtype)
    assert decode(x, pruning_prob=0).tolist() == [[[True, False, False]]]


@requires_cuda
def test_dinkelbach_long_sequence():
    # Successive threshold sets contain 180, 95, 77, 76, 75 elements.
    row = 0.49 * (torch.arange(682, dtype=torch.float64, device="cuda") / 682) ** 7
    p = torch.stack([row, torch.zeros_like(row)])[None]
    mask, steps = decode(p, pruning_prob=0, return_iterations=True)
    assert steps.device == p.device and steps.tolist() == [[5, 0]]
    assert_optimal(p, mask)
    assert mask.sum() == 75


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@requires_cuda
def test_dinkelbach_certified_rows_and_pruning(dtype):
    p = torch.tensor([[[1.0, 0.8, 0.01, 0.0], [0.4, 0.2, 0.3, 0.1], [0.6, 0.45, 0.4, 0.0]]], dtype=dtype, device="cuda")
    mask, steps = decode(p, return_iterations=True)
    assert steps.tolist() == [[0, 0, 1]]
    assert mask[0, 0].tolist() == [True, True, False, False]
    for prune in (0.0, 0.5, 0.75, 1.0):
        assert_optimal(p, decode(p, pruning_prob=prune), prune)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@requires_cuda
def test_dinkelbach_exact_tile_sum_and_mixed_paths(dtype):
    # Include a full tile of 1s, tails, powers of two, and a row whose
    # threshold stays too small for the integer accumulator.
    p = torch.ones(3, 1, 2049, device="cuda", dtype=dtype)
    p[0, 0, 1024:] = torch.linspace(0.25, 0.5, 1025, device="cuda", dtype=dtype)
    p[1, 0] = torch.linspace(0.0, 0.002, 2049, device="cuda", dtype=dtype)
    p[2, 0] = torch.linspace(0.0, 1.0, 2049, device="cuda", dtype=dtype)
    actual = decode(p, pruning_prob=0)
    assert_optimal(p, actual)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@requires_cuda
def test_cooperative_mixed_rows(dtype):
    # More rows than resident blocks, with both early exits and long sequences.
    p = torch.zeros((1, 2049, 682), dtype=dtype, device="cuda")
    p[0, -1] = 0.49 * (torch.arange(682, dtype=dtype, device="cuda") / 682) ** 7
    p[0, 0, 0] = 1.0
    mask, steps = decode(p, pruning_prob=0, return_iterations=True)
    assert steps[0, -1].item() > 3
    assert not steps[0, :-1].any()
    assert_optimal(p, mask)


@requires_cuda
def test_benchmark_scores_whole_images():
    from scripts.benchmark_dinkelbach import measure

    # The second scanline has no value above 0.5 but belongs to an active class.
    p = torch.tensor([[[[0.9, 0.0], [0.45, 0.45]]]], device="cuda")
    for x in (p, p.flatten(2)):
        result = measure(x, "multilabel", repeats=1)
        assert result["fixed_max_gap"] < 1e-7
        assert result["dinkelbach_max_gap"] < 1e-12


@pytest.mark.parametrize("entry", [rankseg_rma, rankseg])
def test_dinkelbach_requires_cuda(entry):
    with pytest.raises(ValueError, match="CUDA tensor"):
        entry(torch.rand(1, 2, 8), dinkelbach=True)


@pytest.mark.parametrize("kwargs", [{"check_values": False}, {"return_iterations": True}])
def test_dinkelbach_options_require_explicit_selection(kwargs):
    with pytest.raises(ValueError, match="dinkelbach"):
        rankseg_rma(torch.rand(1, 2, 8), **kwargs)


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_dinkelbach_requires_bool(value):
    with pytest.raises(TypeError, match="dinkelbach must be a bool"):
        rankseg_rma(torch.rand(1, 2, 8), dinkelbach=value)


@pytest.mark.parametrize("screening", [True, "auto"])
def test_dinkelbach_rejects_conflicting_screening(screening):
    with pytest.raises(ValueError, match="safe_screening=False"):
        rankseg_rma(torch.rand(1, 2, 8), dinkelbach=True, safe_screening=screening)


@pytest.mark.parametrize("screening", [False, True, "auto"])
def test_dinkelbach_false_preserves_dispatch(screening):
    p = torch.rand(1, 2, 8)
    expected = rankseg_rma(p, safe_screening=screening)
    actual = rankseg_rma(p, safe_screening=screening, dinkelbach=False)
    assert torch.equal(actual, expected)
