"""Cost and footprint measurement (task 5.3, R6.6, R7.1, R7.3).

Latency and throughput are medians over repeated batches after warm-up, on a
fixed workload. Dollars per 1,000 decisions come from measured time or token
counts, multiplied by a price the caller passes in and records; nothing here
assumes a list price. Energy is reported only when a reader for it is given.
"""
from __future__ import annotations

import os
import statistics
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence


@dataclass
class Footprint:
    method: str
    task: str
    hardware: str
    batch_size: int
    n_batches: int
    warmup_batches: int
    latency_ms_median: float           # per batch
    latency_ms_per_decision: float
    decisions_per_second: float
    peak_memory_mb: Optional[float]
    model_size_mb: Optional[float]
    energy_j_per_1k: Optional[float] = None
    energy_note: str = "not measured (no power reading available on this hardware)"
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def dir_size_mb(path) -> float:
    p = Path(path)
    if p.is_file():
        return p.stat().st_size / 1e6
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def measure(predict: Callable[[Sequence], object], inputs: Sequence, *, method: str, task: str,
            hardware: str, batch_size: int = 16, n_batches: int = 20, warmup_batches: int = 3,
            model_path=None, track_python_memory: bool = True,
            peak_memory_reader: Optional[Callable[[], float]] = None,
            energy_reader: Optional[Callable[[], float]] = None,
            clock: Callable[[], float] = time.perf_counter) -> Footprint:
    """Run `predict` on consecutive batches of `inputs` (cycled if needed).

    peak_memory_reader: returns peak MB (e.g. torch.cuda.max_memory_allocated / 1e6);
      when absent, Python heap peak from tracemalloc is used (CPU baselines).
    energy_reader: returns cumulative joules; when given, energy per 1k is reported.
    """
    if not inputs:
        raise ValueError("empty workload")
    if batch_size < 1 or n_batches < 1 or warmup_batches < 0:
        raise ValueError("invalid batch settings")

    def batch(i):
        start = (i * batch_size) % len(inputs)
        b = [inputs[(start + j) % len(inputs)] for j in range(batch_size)]
        return b

    for i in range(warmup_batches):
        predict(batch(i))

    use_trace = track_python_memory and peak_memory_reader is None
    if use_trace:
        tracemalloc.start()
    e0 = energy_reader() if energy_reader else None
    times = []
    for i in range(n_batches):
        b = batch(warmup_batches + i)
        t0 = clock()
        predict(b)
        times.append(clock() - t0)
    e1 = energy_reader() if energy_reader else None
    if use_trace:
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak / 1e6
    else:
        peak_mb = peak_memory_reader() if peak_memory_reader else None

    med = statistics.median(times)
    per_dec = med / batch_size
    fp = Footprint(method=method, task=task, hardware=hardware, batch_size=batch_size,
                   n_batches=n_batches, warmup_batches=warmup_batches,
                   latency_ms_median=med * 1e3, latency_ms_per_decision=per_dec * 1e3,
                   decisions_per_second=(1 / per_dec) if per_dec > 0 else float("inf"),
                   peak_memory_mb=peak_mb,
                   model_size_mb=dir_size_mb(model_path) if model_path else None)
    if e0 is not None and e1 is not None:
        fp.energy_j_per_1k = (e1 - e0) / (n_batches * batch_size) * 1000
        fp.energy_note = "measured"
    return fp


def usd_per_1k_from_time(decisions_per_second: float, usd_per_hour: float) -> float:
    """Instance cost per 1,000 decisions at the measured throughput."""
    if decisions_per_second <= 0:
        raise ValueError("throughput must be positive")
    return usd_per_hour / 3600 / decisions_per_second * 1000


def usd_per_1k_from_tokens(input_tokens: int, output_tokens: int, n_decisions: int,
                           usd_per_m_input: float, usd_per_m_output: float,
                           cached_input_tokens: int = 0, usd_per_m_cached: float = 0.0) -> float:
    """API cost per 1,000 decisions from the tokens actually billed."""
    if n_decisions <= 0:
        raise ValueError("n_decisions must be positive")
    if cached_input_tokens > input_tokens:
        raise ValueError("cached tokens cannot exceed input tokens")
    usd = ((input_tokens - cached_input_tokens) * usd_per_m_input
           + cached_input_tokens * usd_per_m_cached
           + output_tokens * usd_per_m_output) / 1e6
    return usd / n_decisions * 1000


def cost_record(usd_per_1k_paid: float, usd_per_1k_standard: float, tier: str, price_source: str) -> dict:
    """Paid tier and Standard-tier equivalent, both reported (cost policy in steering)."""
    return {"usd_per_1k_paid": usd_per_1k_paid, "usd_per_1k_standard": usd_per_1k_standard,
            "pricing_tier": tier, "price_source": price_source}


def cpu_count() -> int:
    return os.cpu_count() or 1
