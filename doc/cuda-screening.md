# Cooperative Dinkelbach decoding for Dice-RMA

Use `rankseg_rma` with `dinkelbach=True` for unsmoothed Dice on CUDA.
Leave `safe_screening=False` when enabling Dinkelbach. The default path, original SafeTI (`True`) and automatic screening (`"auto"`)
keep their existing behavior. The Dinkelbach path requires a GPU that supports
cooperative launches.

```python
import torch
from rankseg import rankseg_rma

p = torch.rand(2, 3, 1024, 1024, device="cuda")
baseline = rankseg_rma(p, safe_screening=True)
labels = rankseg_rma(p, dinkelbach=True)  # int64, (2, 1024, 1024)
masks = rankseg_rma(p, dinkelbach=True, output_mode="multilabel")  # bool, same shape as p
```

Use a CUDA-enabled PyTorch environment with Ninja, a compatible CUDA toolkit
(including nvcc and CUB), and a supported host C++ compiler. The first call
builds the extension in the PyTorch extension cache. Warm up on the target
device before timing or capturing a CUDA graph. The extension uses the current stream.

Inputs have shape `(B, C, *spatial)`. By default the decoder checks
that probabilities are finite and in [0, 1]. If the input already satisfies this
contract, pass `check_values=False` to skip the host synchronization for
validation. Use this option during CUDA graph capture. Half and bfloat16 inputs are
promoted to float32. Noncontiguous inputs may require a device copy.
The default pruning rule skips a class if its maximum probability is at most
0.5. Set `pruning_prob=0` to optimize every nonzero class. Multiclass mode
supports both `max_score` and `void` for unassigned positions.

## Dinkelbach backend

```python
labels, scans = rankseg_rma(p, dinkelbach=True, return_iterations=True)
```

Start with the guarded SafeTI lower bound. For the current threshold $t$,
select $S=\{i:p_i>t\}$ and update
$t' = \sum_{i\in S} p_i / (\mu + 1 + |S|)$.
With $F(t)=\sum_i\max(p_i-t,0)-t(\mu+1)$, the step size is $F(t)/(\mu+1+|S|)$. In exact arithmetic each update
below the root increases the threshold and is bounded by the optimum,
since it is the half-score of a feasible set. These sets are nested.
Unchanged cardinality implies the same set and a fixed point. The solver
also stops when the update no longer increases in floating-point arithmetic.

Two certificates avoid redundant scans.

- With pruning threshold at most the guarded high threshold, any forced
  element implies the row is active. Track the maximum outside the forced
  set $H$. If it is below the guarded half-score of $H$, the solution is
  already $H$. The maximum-probability singleton bound is redundant when
  $H$ is nonempty because adding forced entries cannot decrease its score.
- Reduce the minimum selected probability alongside sum and count. If the
  new threshold is strictly below that minimum, no selected value can
  leave. Since the threshold increased, no other value can enter.

Every scan runs in parallel across 1024-element tiles. For FP32
thresholds at least $2^{-8}$, all selected values are exact multiples of
$2^{-31}$. Their scaled tile sum fits in the low 42 bits of a 64-bit
accumulator, leaving room for the count. For FP64 thresholds at least
$1/4$, each selected value minus $1/4$ is a multiple of $2^{-54}$.
The scaled sum is bounded by $1024(3/4)2^{54}<2^{64}$. Add back the
quarter per element when converting the tile total to double. Smaller
thresholds use double precision throughout. Integer tile sums are exact,
but subsequent FP64 arithmetic can still round.

Dinkelbach requires CUDA cooperative launch support. A resident grid
iterates until every row has converged. Each pass synchronizes the grid
after computing tile statistics and again after updating row thresholds.
Resolved rows skip further reductions while all blocks participate in
both barriers. The host never reads the convergence state.

The optional CUDA int32 tensor of shape (batch, classes) counts actual
threshold scans. It excludes initial statistics and mask reconstruction.
Both pruned rows and rows certified by the initial statistics report zero.
Omit `return_iterations` for ordinary decoding.

## Reproduction

```sh
python -m pytest -o addopts= -q tests/test_device_screening.py
python -m scripts.benchmark_device_screening > rma-safeti-dinkelbach.json
```

The benchmark uses original SafeTI with validation and cooperative Dinkelbach
with `check_values=False` on known-valid probability tensors. It
collects scan counts outside timed calls, excludes compilation and data
generation, and reports median latency in microseconds and incremental
peak PyTorch memory in MiB. For multilabel output, it checks both objective
values against a double-precision full-sort reference with the same pruning rule.
