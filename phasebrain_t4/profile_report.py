"""Summarize measured CUDA kernel work in a PyTorch Chrome trace."""

from collections import defaultdict
import json
import math
from pathlib import Path


def kernels(path):
    trace = json.loads(Path(path).read_text(encoding="utf-8"))
    times = defaultdict(list)
    for event in trace["traceEvents"]:
        category = str(event.get("cat", "")).lower()
        duration = event.get("dur")
        if (event.get("ph") == "X" and category == "kernel"
                and isinstance(duration, (int, float)) and math.isfinite(duration)
                and duration > 0):
            times[str(event.get("name", "unknown"))].append(duration)
    total = sum(map(sum, times.values()))
    ordered = sorted(times.items(), key=lambda kv: (-sum(kv[1]), kv[0]))
    return {
        "status": "ok" if ordered else "no_cuda_kernel_events",
        "total_kernel_us": total,
        "scope": "sum of kernel durations; overlapping intervals may be counted twice",
        "kernels": [
            {"name": name, "calls": len(items), "total_us": sum(items), "max_us": max(items),
             "fraction_of_kernel_work": sum(items) / total}
            for name, items in ordered[:30]
        ],
    }
