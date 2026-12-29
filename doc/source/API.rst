.. _api:

.. meta::
   :description: Browse the rankseg API documentation.

=================
API
=================

Module Interface
================

.. autoapisummary::

   rankseg.RankSEG
   rankseg.functional.rankseg


Integration Interface
=====================

.. autoapisummary::

   rankseg.integration.transformers.postprocess
   rankseg.integration.transformers.restore_semantic_probs
   rankseg.integration.sam.Sam1
   rankseg.integration.sam.Sam2
   rankseg.integration.sam.Sam3


Algorithms
==========

.. autoapisummary::

   rankseg.rankdice_ba
   rankseg.rankseg_rma
   rankseg.rankseg_dep


.. _dep-spatial-dependence:

DEP spatial dependence
----------------------

.. versionadded:: 0.0.9

``solver="DEP"`` models spatially localized label dependence when optimizing
Dice :cite:p:`wang2026rankseg`. It uses the same model probabilities as RMA;
no retraining is required. RMA remains the default solver.

.. code-block:: python

   from rankseg import RankSEG
   from rankseg.functional import rankseg

   # Multiclass logits: [B, C, H, W], with C >= 2.
   probs = logits.float().softmax(dim=1)
   decoder = RankSEG(metric="dice", solver="DEP", theta=300.0)
   labels = decoder(probs)  # [B, H, W], int64, no overlapping classes

   # The functional interface accepts the same options.
   labels = rankseg(probs, solver="DEP", theta=300.0)

   # Independent masks retain overlaps between classes.
   masks = rankseg(probs, solver="DEP", output_mode="multilabel")
   # masks: [B, C, H, W], bool

If the model already returns probabilities, pass them directly without another
softmax. For a single foreground channel, apply sigmoid to logits and use
``output_mode="multilabel"``. Predictions stay on the input device; DEP supports
CPU and CUDA without requiring the optional Triton extra.

* Only ``metric="dice"`` and ``smooth=0`` are supported.
* ``theta`` defaults to ``300.0`` and is the Gaussian bandwidth in pixels on
  the input probability grid. Larger values make dependence decay more slowly
  with distance. It must be finite and non-negative. ``theta=0`` uses the delta
  kernel, removing dependence between distinct pixels; it is not an alias for
  the RMA solver and need not produce the same masks.
* ``pruning_prob`` defaults to ``0.5``. Classes whose maximum probability does
  not exceed it are skipped when constructing the binary masks.
* ``multiclass`` assigns one label per pixel; ``multilabel`` retains independent
  boolean masks. In multiclass mode, ``unassigned_policy`` and ``void_index``
  follow the same eligibility and abstention rules as RMA, using DEP increments.
* ``safe_screening`` is an RMA option and must be omitted for DEP.

DEP computes conditional volume means once, then iterates ranking and volume
search for each active class. It stops when consecutive best objective values
differ by less than ``1e-6``, with at most 10 iterations. If it does not converge,
it warns and returns the last iterate. The model is not run again during this
search. These iteration settings are internal constants, not public options.

Start with 2D images and compare with RMA on representative validation data.
DEP also accepts 3D tensors, but its bandwidth is measured in voxels and does
not account for physical voxel spacing. Improved 3D accuracy is not established;
keep RMA as the initial choice for that setting. DEP adds convolution and
iterative search, so measure latency on the intended input sizes.


Stable multiclass increments
----------------------------

RMA assigns overlapping pixels by the largest incremental objective score
among the classes whose binary masks selected them. Unassigned pixels retain
the existing ``max_score`` or ``void`` policy. Exactly equal computed scores
prefer the lowest eligible class index; there is no absolute-epsilon tie band
or raw-probability argmax fallback.

Let :math:`t` be the uniquely selected pixel count, :math:`S` their probability
sum, :math:`M` the full-image probability sum, and :math:`p` the candidate
pixel probability, all for one class. For Dice with ``smooth=0``, define
:math:`d=t+M+1`. The increment is evaluated as

.. math::

   2\left(\frac{S+p}{d+1}-\frac{S}{d}\right)
   = \left(p-\frac{S}{d}\right)\frac{2}{d+1}.

The threshold and scale are computed per class in both PyTorch and Triton.
The scale must be retained when comparing different classes. For IoU, with
:math:`a=S+s` and :math:`b=t+M-S+s`, the ordinary smoothing path uses

.. math::

   \frac{a+p}{b+1-p}-\frac{a}{b}
   = \frac{p-(a/b)(1-p)}{b+(1-p)}.

The empty, zero-probability class retains the ``0/0 := 0`` convention.
Positive-smoothing Dice and the very-large-smoothing scaled-score branches
keep their existing formulas. These algebraically equivalent expressions
avoid subtracting nearly equal overall objectives, improving float32 class
ordering on large volumes without float64 retries. They do not change binary
volume search, screening bounds, pruning or eligibility; final multiclass
labels can differ from older cancellation-prone computations.


Experimental RMA safe screening
-------------------------------

``safe_screening`` controls a sorting optimization for RMA Dice
with ``smooth=0``. The default is ``False`` (opt-in). It is accepted by
``rankseg_rma``, the functional interface, and ``RankSEG``:

.. code-block:: python

    from rankseg import RankSEG

    decoder = RankSEG(
        metric="dice", solver="RMA", smooth=0,
        output_mode="multilabel", safe_screening="auto",
    )
    masks = decoder(probs)

The three modes are:

* ``False`` (default): retain the original reference path.
* ``True``: force screening for eligible, nonempty inputs, regardless of size
  or candidate density. CUDA uses optional Triton kernels when available,
  otherwise the portable PyTorch implementation. Fully pruned inputs can still
  skip the candidate search.
* ``"auto"``: screen CPU inputs without a size cutoff. On CUDA, screen only
  when Triton is available and ``probs.numel() >= 1_280_000``; otherwise use
  optimized full sort. Other devices retain the original path.

The CUDA threshold is **1,280,000 probability values**, including batch and
class dimensions (B*C*D), not 1280*1024, bytes, spatial pixels alone, or the
number of foreground pixels. Equality selects screening. Dispatch reads only
tensor metadata and cached backend availability; it adds no probability scan,
device synchronization or runtime timing. Triton is loaded lazily on CUDA and
is never installed automatically. The threshold reflects a memory-conscious
policy targeting at least 0.8x full-sort speed (up to 25% more latency) on real
calibration inputs; it is not a per-input or cross-hardware guarantee. The
calibration used RTX 3090, batch size 1 and float32; other workloads should be
benchmarked independently. Incremental postprocessing memory savings do not
represent savings for the entire model/inference process.

Unlike the previous experimental boolean option, ``True`` no longer bypasses
small CUDA inputs. Use ``"auto"`` for automatic routing. Its optimized
full-sort branch is not the same implementation as ``False`` and does not
promise bitwise equivalence to it.

**Compatibility:** screening remains opt-in in this release. Omitting the
option is equivalent to ``safe_screening=False`` and retains the original
computation path. Explicitly select ``True`` or ``"auto"`` to opt in.
Neither enabling screening nor selecting optimized
full sort promises identical masks: floating-point reductions can alter close
binary decisions and, consequently, final multiclass assignments. IoU,
positive-smoothing Dice and non-RMA solvers keep their existing paths.

Retaining the original path is not a cross-run or cross-device bitwise
guarantee. CUDA floating-point cumulative sums can round differently between
executions, including on the original ``False`` path, and near-tied volume
scores can therefore produce slightly different masks.

For each sample and class, the unsmoothed Dice RMA objective is
:math:`2S/(k+\mu+1)`, where :math:`\mu` is the probability sum over the
**entire** image, :math:`S` is the selected probability sum, and :math:`k` is
the selected pixel count. Screening certifies some pixels as selected or
excluded, then sorts only the unresolved pixels. Different per-class lengths
are grouped into bounded padded workspaces; invalid padding never competes in
the volume search or writes into the output mask. Inactive classes contribute
no candidates. A single-row sort needs no padding.

Among the searched candidate volumes, use **direct argmax** of the computed
scores. Only exactly equal computed maxima prefer the smallest searched
volume. There is no epsilon comparison, near-tie pass or close-score full-sort
retry at inference time. Float16/bfloat16 inputs use float32 arithmetic.
Certified selected/excluded pixels remain fixed during the candidate search.

This does not change ``pruning_prob`` or multiclass assignment. In particular,
a pixel excluded from a class's independent binary mask can still be assigned
to that class by ``unassigned_policy="max_score"`` if no class selected the
pixel. Original probabilities and full-image sums are retained for that step.

The first implementation screens only Dice with ``smooth=0``. IoU and Dice
with positive smoothing use the original full-sort path even when screening
is requested. The positive-smoothing Dice RMA objective is a sum of two
fractions, so its screening bounds cannot be substituted from the unsmoothed
case.

.. warning::

   This option is experimental. Mathematical safe screening preserves the
   independent binary optimum, but floating-point reductions can change close
   score comparisons. This option accepts epsilon-scale objective differences
   and does **not** promise bitwise equality with the default masks. Epsilon
   tolerances are used in validation, not in inference decisions, and are not
   rigorous bounds on all floating-point reduction errors. Tests check the independent
   binary objectives against high-precision full-prefix oracles as well as
   pruning, scatter, padding and multiclass assignment behavior. Close binary
   objectives do not imply an epsilon bound on final multiclass Dice/IoU:
   changed binary masks can affect eligibility in the unchanged assignment
   rule. ``safe_screening=False`` retains the original full-sort reference.

Performance depends on image size, class count, precision, and the unresolved
set sizes. Once screening starts, all unresolved candidates are solved using
the direct-argmax volume rule, without full-sort retries based on candidate
count or fraction. Multi-row padded groups are limited to 1,048,576 elements;
longer individual rows run alone without padding. These grouping limits bound
padding overhead, not the size of a real candidate row or the underlying
sorting library's total allocation. Screening can still be slower on dense
candidate sets; allocation failures are not silently retried with full sort.
If validation has already established that every class is pruned, reuse its
global maximum and skip candidate construction. Multiclass ``max_score`` still
evaluates all classes using the original probabilities; it is not raw argmax.
Auto routing can bypass screening before candidate construction according to
the metadata rule above. There is no candidate-count or candidate-fraction
retry after screening starts. Benchmark representative data before enabling
this option; it is not a universal speedup. When Triton is available, CUDA screening fuses the full-image
sum, maximum and forced-positive statistics. For float32/float64 CUDA inputs
that enter this path and can be viewed as probability rows without copying,
finite-value and range validation share that statistics scan. Nonfinite errors
still take precedence over range errors, including in pruned classes. Validation
finishes before candidate construction, and the full binary mask allocation is
deferred until it is needed. The validation host transfer remains; this removes
a separate full-input read, not all synchronization. CPU, half-precision,
copy-requiring layouts and small-input bypasses keep ordinary validation.
Globally pruned inputs still skip candidate construction and sorting, but fused
validation has already calculated statistics and can cost more than validation
alone. Their multiclass fallback retains the original sum reduction.
The CUDA decoder stores the binary
mask, lower bounds and integer block candidate counts, without allocating a
second full-size candidate mask. GPU block offsets then pack indices in stable
row-major order: only nonempty blocks of retained rows reread probabilities and
replay the original candidate comparisons against the stored bounds. Bounds and
statistics are not recomputed, and neither candidate membership nor order
changes. Pruned and empty rows are skipped during packing.
The source probabilities remain unchanged throughout. This avoids dynamic
``nonzero`` allocation on the prepared screening path. A bounded host metadata
transfer still determines group sizes
and workspace allocation; this is not a synchronization-free implementation.
Within each CUDA candidate group, a fused gather reads the original probability
strides and copies statistics into the existing bounded sort workspace. Group
membership, candidate order, padding values and sort shapes are unchanged;
singleton groups retain one-dimensional sorting. The sort permutation then
writes decisions directly to the unique packed candidate indices. Padding never
writes to the image, and forced-positive and pruned positions are
untouched. This avoids per-candidate owner/position arrays, concatenated group
index copies and inverse-permutation masks; it does not change sorting or
scoring. CPU and no-Triton paths retain the portable implementation.
The candidate prefix sum remains a PyTorch operation, followed by fused scoring
and direct argmax. Multiclass output optionally fuses overlap classification and
uniquely selected pixel statistics, followed by incremental scoring, eligibility
and class argmax. It stores one byte per pixel for zero/unique/overlapping status,
with bounded partial reductions instead of full class-by-pixel integer copies,
unique masks or floating-point products. Unique counts use integer accumulation;
probability sums retain the working dtype. Unsupported kernel shapes use portable
assignment. A pixel selected by exactly one binary class must retain that class,
not the probability argmax. All-unique tiles therefore emit the selected class
IDs without probability loads or incremental scoring. For up to 254 classes,
the statistics pass also caches that unique class ID in the same one-byte
status buffer: zero means unassigned, one means overlapping, and two plus the
class index means unique. Exact integer packing combines the count and class
identity in one reduction; the unique probability-sum expression is unchanged.
All-unique assignment tiles decode these IDs without rereading the binary
masks or reducing across classes again. With 255 or 256 classes, the original
status encoding and mask-based identity lookup are retained. Mixed tiles keep
the original vectorized scoring path. High-class tiles isolate this scoring in a
device function to limit register pressure, without an extra kernel launch.
Overlapping and unassigned pixels keep the same score expression, eligibility,
tie order and all-pruned/void handling. This shortcut preserves labels exactly
for identical binary masks and statistics; it does not treat screened-negative
pixels as ineligible for the unassigned-pixel fallback.
Full-image sums always include screened-negative pixels, but both
full-image and unique-pixel fused reductions can round differently from
``torch.sum``. This can change near-tied final labels; bitwise identity is not
guaranteed. The existing floating-point CUDA prefix scan can also vary across
repeated calls on long candidate rows. Dense binary masks and the final class-index output still require
memory even when screening removes almost all sorting candidates, so screening
proportions are not percentages of total memory saved.
Without Triton, screening uses pure PyTorch;
Triton is not a base dependency. The optional ``rankseg[cuda]`` extra declares
it on Linux x86-64; see :ref:`cuda-installation` for installation and version
compatibility. CPU execution does not load the CUDA backend. First-use kernel compilation is excluded
from warmed benchmark timings. No iterative threshold solver is used.

From a repository checkout, run the paired synthetic benchmark with:

.. code-block:: bash

    python -m scripts.benchmark_rma_screening --device cuda --force-screening --output /tmp/rma-screening.json

``--force-screening`` disables the small-input performance bypasses for the
benchmark process only, so screening is actually measured at every requested
size. Workspace-budget fallbacks still apply. Add ``--torch-screening`` to
measure the portable implementation without fused kernels.

The benchmark records pixel differences and checks independent binary objective
regret against a float64 full-prefix oracle before timing. Its measured check
allows four float32 epsilons (16 for float64, where the oracle also rounds),
for arithmetic roundoff;
this is a regression threshold, not a universal analytical error guarantee.
It alternates method order and reports median synchronized wall-clock latency
(including host overhead). CUDA memory is incremental peak allocated memory with the input
already resident. Probability generation and warm-up are excluded. Synthetic
``all_pruned`` cases measure early class-pruning savings, not the two-sided
pixel certificates in isolation. This is not a clinical/model-accuracy study.


Cooperative Dinkelbach decoding on CUDA
---------------------------------------

For RMA Dice with ``smooth=0``, set ``dinkelbach=True`` and leave
``safe_screening=False``. The default is ``dinkelbach=False``.
The functional interface and ``RankSEG`` also accept this flag.

.. code-block:: python

    import torch
    from rankseg import rankseg_rma

    p = torch.rand(2, 3, 1024, 1024, device="cuda")
    labels = rankseg_rma(p, dinkelbach=True)
    masks = rankseg_rma(p, dinkelbach=True, output_mode="multilabel")

This path requires a GPU with cooperative launch support, CUDA-enabled PyTorch,
a compatible CUDA toolkit (including nvcc and CUB), Ninja and a host C++
compiler. PyTorch builds and caches the extension on first use. Warm up on
the target device before timing or capturing a CUDA graph.

For each class retained by pruning, start at the SafeTI lower bound and
iterate with :math:`\mu = \sum_i p_i`:

.. math::

    S_k = \{i : p_i > t_k\}, \qquad
    t_{k+1} = \frac{\sum_{i \in S_k} p_i}{\mu + 1 + |S_k|}.

Each update takes half the Dice-RMA score of the selected mask. In exact
arithmetic the threshold increases until the selected set stabilizes at an
optimum. The GPU also stops if rounding prevents further increases. A
cooperative grid reduces probabilities and counts, then updates thresholds
without a host convergence check. Multiclass output uses the existing
assignment rule after solving the independent class problems.

By default, classes with maximum probability at most 0.5 are skipped.
Set ``pruning_prob=0`` to process every nonzero class. Half and bfloat16
inputs are promoted to float32. Noncontiguous inputs may require a copy.

Two options are available directly on ``rankseg_rma``:

* ``check_values=True`` checks that probabilities are finite and in [0, 1].
  For prevalidated inputs, ``check_values=False`` skips the host synchronization
  for this check. Use this setting during CUDA graph capture.
* ``return_iterations=True`` returns the output and a CUDA int32 tensor of
  shape ``(batch, classes)`` counting threshold scans. Initial statistics
  and mask reconstruction are excluded. Pruned classes and classes solved
  by the initial statistics report zero.

From a repository checkout, compare SafeTI and Dinkelbach with input
validation enabled for both:

.. code-block:: bash

    python -m scripts.benchmark_dinkelbach


Distribution Interface
======================

.. autoapisummary::

   rankseg.RefinedNormalPB
   rankseg.RefinedNormal


.. toctree::
   :hidden:

   autoapi/rankseg/rankseg/index
