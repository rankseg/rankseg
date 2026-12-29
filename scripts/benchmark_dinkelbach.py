"""Paired GPU benchmark. Run with python -m scripts.benchmark_dinkelbach."""

import argparse
import json
import statistics
import time

import torch

from rankseg import rankseg_rma
from scripts.benchmark_rma_screening import make_probabilities


def measure(p, mode, repeats):
    opts = dict(output_mode=mode, dinkelbach=True, check_values=True)
    calls = {
        "fixed": lambda: rankseg_rma(p, safe_screening=True, output_mode=mode, check_values=True),
        "dinkelbach": lambda: rankseg_rma(p, **opts),
    }
    samples = {name: [] for name in calls}
    with torch.no_grad():
        fixed = calls["fixed"]()
        dink, scans = rankseg_rma(p, **opts, return_iterations=True)
        result = dict(
            output_mode=mode, differing_pixels=int((fixed != dink).sum()), dinkelbach_iterations=scans.tolist()
        )
        if mode == "multilabel":
            x = p.flatten(2).double()
            mu = x.sum(-1)
            k = torch.arange(1, x.size(-1) + 1, device=x.device)
            best = (2 * x.sort(descending=True).values.cumsum(-1) / (mu[..., None] + k + 1)).amax(-1)
            best = torch.where(x.amax(-1) > 0.5, best, 0.0)
            for name, mask in (("fixed", fixed), ("dinkelbach", dink)):
                mask = mask.flatten(2)
                actual = 2 * (x * mask).sum(-1) / (mu + mask.sum(-1) + 1)
                result[name + "_max_gap"] = float((best - actual).abs().max())
            del x, mu, k, best, actual, mask
        del fixed, dink, scans
        for i in range(-5, repeats):
            for name in calls if i % 2 == 0 else reversed(calls):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                out = calls[name]()
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1000
                del out
                if i >= 0:
                    samples[name].append(elapsed)
        for name, call in calls.items():
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            out = call()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - base
            del out
            result[name] = dict(us=statistics.median(samples[name]), peak_mib=peak / 2**20, samples_us=samples[name])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--dims", type=int, nargs="+", default=[65536, 524288, 1048576])
    args = parser.parse_args()
    torch.set_num_threads(4)
    results = []
    for dtype in (torch.float32, torch.float64):
        for dim in args.dims:
            for scenario in ("sparse_resolved", "softmax_sparse", "all_pruned", "uniform", "ragged"):
                p = make_probabilities(scenario, dim, dtype, 3401).cuda()
                for mode in ("multilabel", "multiclass"):
                    results.append(dict(dtype=str(dtype), dim=dim, scenario=scenario, **measure(p, mode, args.repeats)))
    print(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(),
                torch=torch.__version__,
                seed=3401,
                check_values=True,
                warmup=5,
                repeats=args.repeats,
                results=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
