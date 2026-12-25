"""Medición de tiempos y estimación (no medición) de energía."""

from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np

from src.config import ASSUMED_POWER_W


@contextmanager
def stopwatch(store: dict, key: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        store[key] = store.get(key, 0.0) + (time.perf_counter() - t0)


def latency_ms(fn, args_list, warmup: int = 3, repeats: int = 1) -> dict:
    """Mediana y percentil 95 de fn(*args) en milisegundos sobre varias entradas."""
    for a in args_list[:warmup]:
        fn(*a)
    t = []
    for _ in range(repeats):
        for a in args_list:
            t0 = time.perf_counter()
            fn(*a)
            t.append((time.perf_counter() - t0) * 1000.0)
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
            "n": len(t)}


def energy_kwh(seconds: float, power_w: tuple[float, float] | None = None) -> tuple[float, float]:
    """Energía (kWh) para una potencia supuesta (mín, máx). Es una estimación, no una lectura."""
    lo, hi = power_w or ASSUMED_POWER_W
    return seconds * lo / 3.6e6, seconds * hi / 3.6e6
