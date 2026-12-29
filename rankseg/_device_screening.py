"""Optional CUDA C++ implementation of the fixed-bound RankDice-RMA decoder."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _load_cuda():
    from torch.utils.cpp_extension import load

    load(name="rankseg_device_screening", sources=[str(Path(__file__).with_name("screening.cu"))],
         extra_cuda_cflags=["-O3", "-lineinfo"], is_python_module=False)
    return torch.ops.rankseg_cuda.decode


def _decode_dinkelbach(probs, output_mode, pruning_prob, unassigned_policy, void_index, return_iterations):
    """Launch after rankseg_rma validates and promotes the input."""
    multi = output_mode == "multiclass"
    shape = probs.shape
    flat = probs.flatten(2).contiguous()
    counts = torch.empty(shape[:2], device=probs.device, dtype=torch.int32) if return_iterations else None
    result = _load_cuda()(flat, pruning_prob, multi, unassigned_policy == "void", void_index, counts)
    result = result.reshape((shape[0], *shape[2:]) if multi else shape)
    return (result, counts) if return_iterations else result
