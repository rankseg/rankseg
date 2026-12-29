// Cooperative Dinkelbach decoding for unsmoothed Dice-RMA.
#include <algorithm>
#include <climits>
#include <limits>
#include <optional>

#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_reduce.cuh>
#include <cooperative_groups.h>

namespace {
constexpr int NT = 256;
constexpr int ITEMS = 4;
constexpr int TILE = NT * ITEMS;

template <class T>
struct Totals {
    T sum, high_sum, maximum;
    int high_count;
    __device__ Totals operator+(const Totals& b) const {
        return {sum + b.sum, high_sum + b.high_sum, max(maximum, b.maximum), high_count + b.high_count};
    }
};
using Stats = Totals<double>;
struct Row {
    double sum, base, denom, low, cutoff;
    int count;
    bool active;
};
using Reduce = cub::BlockReduce<Stats, NT>;
template <class T, bool certify = false>
__global__ void statistics(const T* p, int d, int tiles, T high, Stats* partial, int* error) {
    int row = blockIdx.x / tiles;
    int start = (blockIdx.x % tiles) * TILE;
    p += int64_t(row) * d;
    // Reduce one tile in input precision, then accumulate tile totals in FP64.
    Totals<T> s{};
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int i = start + threadIdx.x + NT * j;
        T x = i < d ? p[i] : T(0);
        // Valid inputs never contend on the flag. Nonfinite errors take priority.
        if (error && !(x >= 0 && x <= 1)) atomicMax(error, isfinite(x) ? 1 : 2);
        s.sum += x;
        // When pruning at 0.5, any forced entry already proves activity.
        // Track the greatest remaining key instead to certify sparse rows.
        s.maximum = max(s.maximum, certify && x > high ? T(0) : x);
        if (x > high) {
            s.high_sum += x;
            ++s.high_count;
        }
    }
    using Local = cub::BlockReduce<Totals<T>, NT>;
    __shared__ typename Local::TempStorage tmp;
    s = Local(tmp).Sum(s);
    if (!threadIdx.x) partial[blockIdx.x] = {s.sum, s.high_sum, s.maximum, s.high_count};
}

__global__ void bounds(const Stats* partial, int d, int tiles, double prune, double guard, Row* rows,
                       bool certify) {
    Stats s{};
    for (int i = threadIdx.x; i < tiles; i += NT) s = s + partial[int64_t(blockIdx.x) * tiles + i];
    __shared__ Reduce::TempStorage tmp;
    s = Reduce(tmp).Sum(s);
    if (!threadIdx.x) {
        double denom = s.sum + s.high_count + 1;
        double low = fmax(s.maximum / (s.sum + 2), fmax(s.high_sum / denom, s.sum / (d + s.sum + 1)));
        bool forced = certify && s.high_count > 0;
        double cutoff = forced && s.maximum < s.high_sum / denom - guard ? 0.5 + guard : 2.;
        rows[blockIdx.x] = {
            s.sum, s.high_sum, denom, fmax(0., low - guard), cutoff, 0, forced || s.maximum > prune};
    }
}

// Round down so x > cutoff is unchanged for every representable float x.
template <class T>
__device__ T input_cutoff(double cutoff) {
    if constexpr (sizeof(T) == 4) return __double2float_rd(cutoff);
    return cutoff;
}

template <class T>
__global__ void reconstruct(const T* p, const Row* rows, bool* out, int d, int tiles) {
    int r = blockIdx.x / tiles;
    int start = (blockIdx.x % tiles) * TILE;
    T cutoff = input_cutoff<T>(rows[r].cutoff);
    for (int j = 0; j < ITEMS; ++j) {
        int i = start + NT * j + threadIdx.x;
        int64_t pos = int64_t(r) * d + i;
        if (i < d) out[pos] = p[pos] > cutoff;
    }
}

// Multiclass: accumulate the probability mass and size of each class's
// uncontested selections. Reuse the original statistics scratch space.
template <class T>
__global__ void unique_stats(const T* p, const Row* rows, int d, int classes, int tiles,
                             Stats* partial) {
    int b = blockIdx.x / tiles;
    int start = (blockIdx.x % tiles) * TILE;
    int64_t base = int64_t(b) * classes * d;
    // Reuse each class threshold across the tile and retain the owner's
    // probability in registers for the reduction below.
    int owner[ITEMS];
    T mass[ITEMS]{};
    for (int j = 0; j < ITEMS; ++j) owner[j] = -1;
    for (int c = 0; c < classes; ++c) {
        T cutoff = input_cutoff<T>(rows[b * classes + c].cutoff);
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            int i = start + threadIdx.x + j * NT;
            T x = i < d ? p[base + int64_t(c) * d + i] : T(0);
            if (i < d && x > cutoff) {
                owner[j] = owner[j] == -1 ? c : -2;
                mass[j] = x;
            }
        }
    }
    __shared__ Reduce::TempStorage tmp;
    for (int c = 0; c < classes; ++c) {
        Stats s{};
        for (int j = 0; j < ITEMS; ++j) {
            if (owner[j] == c) {
                s.sum += mass[j];
                ++s.high_count;
            }
        }
        s = Reduce(tmp).Sum(s);
        if (!threadIdx.x) partial[int64_t(b * classes + c) * tiles + blockIdx.x % tiles] = s;
        __syncthreads();
    }
}

__global__ void assignment_params(const Stats* partial, Row* rows, int tiles) {
    Stats s{};
    for (int i = threadIdx.x; i < tiles; i += NT) s = s + partial[int64_t(blockIdx.x) * tiles + i];
    __shared__ Reduce::TempStorage tmp;
    s = Reduce(tmp).Sum(s);
    if (!threadIdx.x) {
        Row& row = rows[blockIdx.x];
        double denom = row.sum + s.high_count + 1;
        row.base = s.sum / denom;
        row.denom = 2. / (denom + 1);
    }
}

template <class T>
__global__ void assign(const T* p, const Row* rows, int64_t* out, int d, int classes, int tiles,
                       bool use_void, int64_t void_label) {
    int b = blockIdx.x / tiles;
    int start = (blockIdx.x % tiles) * TILE;
    int best_priority[ITEMS], label[ITEMS]{};
    double best[ITEMS];
    for (int j = 0; j < ITEMS; ++j) {
        best_priority[j] = -1;
        best[j] = -INFINITY;
    }
    for (int c = 0; c < classes; ++c) {
        int r = b * classes + c;
        const Row& row = rows[r];
        T cutoff = input_cutoff<T>(row.cutoff);
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
            int i = start + threadIdx.x + j * NT;
            if (i >= d) continue;
            T x = p[int64_t(r) * d + i];
            // Prefer selected classes, then unpruned, then all if none active.
            int priority = x > cutoff ? 2 : int(row.active);
            double score = (double(x) - row.base) * row.denom;
            if (priority > best_priority[j] || (priority == best_priority[j] && score > best[j])) {
                label[j] = c;
                best[j] = score;
                best_priority[j] = priority;
            }
        }
    }
    for (int j = 0; j < ITEMS; ++j) {
        int i = start + threadIdx.x + j * NT;
        if (i < d) out[int64_t(b) * d + i] = use_void && best_priority[j] < 2 ? void_label : label[j];
    }
}

using Key = unsigned long long;
// A threshold step can certify convergence without rescanning the same set:
// if its new ratio is below the smallest selected value, nothing leaves.
struct Selection {
    double mass;
    int count;
    double smallest;
    __device__ Selection operator+(const Selection& b) const {
        return {mass + b.mass, count + b.count, min(smallest, b.smallest)};
    }
};

struct PackedSelection {
    unsigned long long total;
    float smallest;
    __device__ PackedSelection operator+(const PackedSelection& b) const {
        return {total + b.total, min(smallest, b.smallest)};
    }
};

struct WideSelection {
    Key sum, smallest;
    int count;
    __device__ WideSelection operator+(const WideSelection& b) const {
        return {sum + b.sum, min(smallest, b.smallest), count + b.count};
    }
};

template <class T>
__device__ __forceinline__ void select_tile(int tile, const T* p, int d, int tiles, const Row* rows, Selection* parts) {
    int r = tile / tiles;
    if (!rows[r].active || rows[r].cutoff != 2.) return;
    T t = input_cutoff<T>(rows[r].low);
    int start = (tile % tiles) * TILE;
    p += int64_t(r) * d;
    if constexpr (sizeof(T) == 4) {
        // Every FP32 value in [2^-8,1] is an exact multiple of 2^-31.
        // 1024 scaled values use at most 42 bits; pack the count above.
        if (t >= 0x1p-8f) {
            static_assert(TILE <= 1024);
            constexpr int SHIFT = 42;
            PackedSelection acc{0, 2.f};
#pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                int i = start + NT * j + threadIdx.x;
                float x = i < d ? p[i] : 0;
                if (x > t) {
                    acc.total += (1ull << SHIFT) + __float2uint_rn(x * 0x1p31f);
                    acc.smallest = min(acc.smallest, x);
                }
            }
            using PackedReduce = cub::BlockReduce<PackedSelection, NT>;
            __shared__ PackedReduce::TempStorage tmp;
            acc = PackedReduce(tmp).Sum(acc);
            if (!threadIdx.x)
                parts[tile] = {double(acc.total & ((1ull << SHIFT) - 1)) * 0x1p-31,
                                     int(acc.total >> SHIFT), acc.smallest};
            return;
        }
    }
    if constexpr (sizeof(T) == 8) {
        // X in [1/4,1] has 54 or fewer fractional bits. Subtract a
        // quarter before summation so 1024 terms still fit in uint64.
        if (t >= 0.25) {
            constexpr Key unit = Key(1) << 52;
            WideSelection w{0, Key(__double_as_longlong(2.)), 0};
#pragma unroll
            for (int j = 0; j < ITEMS; ++j) {
                int i = start + NT * j + threadIdx.x;
                Key k = i < d ? __double_as_longlong(p[i]) : 0;
                if (k > Key(__double_as_longlong(t)) && k <= Key(__double_as_longlong(1.))) {
                    Key mantissa = (k & (unit - 1)) | unit;
                    w.sum += (mantissa << ((k >> 52) - 1021)) - unit;
                    w.smallest = min(w.smallest, k);
                    ++w.count;
                }
            }
            using WideSelectionReduce = cub::BlockReduce<WideSelection, NT>;
            __shared__ WideSelectionReduce::TempStorage tmp;
            w = WideSelectionReduce(tmp).Sum(w);
            if (!threadIdx.x)
                parts[tile] = {double(w.sum) * 0x1p-54 + 0.25 * w.count, w.count,
                                     __longlong_as_double(w.smallest)};
            return;
        }
    }
    Selection selected{0, 0, 2};
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        int i = start + NT * j + threadIdx.x;
        T x = i < d ? p[i] : T(0);
        if (x > t) {
            selected.mass += x;
            ++selected.count;
            selected.smallest = min(selected.smallest, double(x));
        }
    }
    using Sum = cub::BlockReduce<Selection, NT>;
    __shared__ typename Sum::TempStorage tmp;
    selected = Sum(tmp).Sum(selected);
    if (!threadIdx.x) parts[tile] = selected;
}

__device__ __forceinline__ void update_row(int r, Row* rows, const Selection* parts, int tiles, int pass, int* iterations) {
    if (!rows[r].active || rows[r].cutoff != 2.) return;
    Selection selected{0, 0, 2};
    for (int j = threadIdx.x; j < tiles; j += NT) selected = selected + parts[int64_t(r) * tiles + j];
    using Sum = cub::BlockReduce<Selection, NT>;
    __shared__ Sum::TempStorage tmp;
    selected = Sum(tmp).Sum(selected);
    if (!threadIdx.x) {
        Row& row = rows[r];
        double next = selected.mass / (row.sum + 1 + selected.count);
        // Nested sets with equal counts are identical. Also stop on a
        // non-increasing update to avoid floating-point cycles.
        if (row.count == selected.count || next <= row.low || next < selected.smallest)
            row.cutoff = next;
        row.low = next;
        row.count = selected.count;
        if (iterations) iterations[r] = pass + 1;
    }
}

// All blocks must reach both barriers, including blocks with no active tiles.
// Rows are immutable between the second barrier and the next first barrier,
// so each block can independently make the same termination decision.
template <class T>
__global__ void cooperative_solve(const T* p, int n, int d, int tiles, Row* rows,
                                  Selection* parts, int* iterations) {
    auto grid = cooperative_groups::this_grid();
    for (int pass = 0; ; ++pass) {
        bool pending = false;
        for (int64_t r = threadIdx.x; r < n; r += NT)
            pending |= rows[r].active && rows[r].cutoff == 2.;
        if (!__syncthreads_or(pending)) return;

        for (int64_t i = blockIdx.x; i < n * tiles; i += gridDim.x) {
            select_tile(int(i), p, d, tiles, rows, parts);
            __syncthreads();  // Reuse CUB block reduction storage.
        }
        grid.sync();
        for (int64_t r = blockIdx.x; r < n; r += gridDim.x) {
            update_row(int(r), rows, parts, tiles, pass, iterations);
            __syncthreads();
        }
        grid.sync();
    }
}

template <class T>
void launch_cooperative(const T* p, int n, int d, int tiles, Row* rows, Selection* parts,
                        int* iterations, cudaStream_t stream) {
    int device, supported, sms, blocks_per_sm;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
    TORCH_CHECK(supported, "dinkelbach requires CUDA cooperative launch support");
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, cooperative_solve<T>, NT, 0));
    const int blocks = std::min(n * tiles, sms * blocks_per_sm);
    void* args[] = {&p, &n, &d, &tiles, &rows, &parts, &iterations};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
        reinterpret_cast<void*>(cooperative_solve<T>), blocks, NT, args, 0, stream));
}

template <class T>
at::Tensor launch(const at::Tensor& x, double prune, bool multi, bool use_void, int64_t void_label, bool check_values,
                  int* iterations) {
    const int batches = x.size(0), classes = x.size(1), d = x.size(2);
    const int n = batches * classes, tiles = (d - 1) / TILE + 1, blocks = n * tiles;
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto scratch = [&](int64_t bytes) { return at::empty({bytes}, x.options().dtype(at::kByte)); };
    auto state = scratch(int64_t(n) * sizeof(Row));
    auto work = scratch(int64_t(blocks) * sizeof(Stats));
    auto* rows = static_cast<Row*>(state.data_ptr());
    auto* partial = static_cast<Stats*>(work.data_ptr());
    const T* p = x.data_ptr<T>();
    double guard = 32 * std::numeric_limits<T>::epsilon(), high = 0.5 + guard;
    bool certify = prune <= high;
    at::Tensor status;
    if (check_values) status = at::zeros({}, x.options().dtype(at::kInt));
    int* error = check_values ? status.data_ptr<int>() : nullptr;
    if (certify)
        statistics<T, true><<<blocks, NT, 0, stream>>>(p, d, tiles, T(high), partial, error);
    else
        statistics<<<blocks, NT, 0, stream>>>(p, d, tiles, T(high), partial, error);
    bounds<<<n, NT, 0, stream>>>(partial, d, tiles, prune, guard, rows, certify);
    if (check_values) {
        int code = status.item<int>();
        TORCH_CHECK_VALUE(code != 2, "probs must contain only finite values");
        TORCH_CHECK_VALUE(code != 1, "probs must be in the range [0, 1]");
    }
    static_assert(sizeof(Selection) <= sizeof(Stats));
    launch_cooperative(p, n, d, tiles, rows, reinterpret_cast<Selection*>(partial), iterations, stream);
    at::Tensor out;
    if (multi) {
        out = at::empty({batches, d}, x.options().dtype(at::kLong));
        unique_stats<<<batches * tiles, NT, 0, stream>>>(p, rows, d, classes, tiles, partial);
        assignment_params<<<n, NT, 0, stream>>>(partial, rows, tiles);
        assign<<<batches * tiles, NT, 0, stream>>>(p, rows, out.data_ptr<int64_t>(), d, classes, tiles,
                                                   use_void, void_label);
    } else {
        out = at::empty_like(x, x.options().dtype(at::kBool));
        reconstruct<<<blocks, NT, 0, stream>>>(p, rows, out.data_ptr<bool>(), d, tiles);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor decode(const at::Tensor& x, double prune, bool multi, bool use_void, int64_t void_label, bool check_values,
                  const std::optional<at::Tensor>& counts) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 3, "expected contiguous CUDA (B,C,D)");
    TORCH_CHECK(x.size(1) > 0 && x.size(2) > 0 && x.size(2) <= INT_MAX - TILE &&
                    x.size(0) * x.size(1) <= INT_MAX / ((x.size(2) - 1) / TILE + 1),
                "unsupported CUDA grid size");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kDouble,
                "expected float32 or float64");
    c10::cuda::CUDAGuard guard(x.device());
    int* iterations = nullptr;
    if (counts) {
        TORCH_CHECK(counts->device() == x.device() &&
                        counts->is_contiguous() && counts->scalar_type() == at::kInt &&
                        counts->numel() == x.size(0) * x.size(1),
                    "expected a contiguous CUDA int32 iteration count per row");
        counts->zero_();
        iterations = counts->data_ptr<int>();
    }
    if (!x.size(0))
        return multi ? at::empty({0, x.size(2)}, x.options().dtype(at::kLong))
                     : at::empty_like(x, x.options().dtype(at::kBool));
    if (x.scalar_type() == at::kFloat)
        return launch<float>(x, prune, multi, use_void, void_label, check_values, iterations);
    return launch<double>(x, prune, multi, use_void, void_label, check_values, iterations);
}
}  // namespace

TORCH_LIBRARY(rankseg_dinkelbach, m) {
    m.def(
        "decode(Tensor x, float prune, bool multi, bool use_void, int void_label, bool check_values, "
        "Tensor(a!)? counts=None) -> "
        "Tensor");
}
TORCH_LIBRARY_IMPL(rankseg_dinkelbach, CUDA, m) { m.impl("decode", &decode); }
