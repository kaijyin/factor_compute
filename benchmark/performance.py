#!/usr/bin/env python3
"""Compare sequential single-factor execution with equivalent NumPy code."""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Case:
    name: str
    fields: tuple[str, ...]
    expression: str
    numpy_compute: Callable[[tuple[np.ndarray, ...], int], np.ndarray]


def numpy_ts_mean(inputs: tuple[np.ndarray, ...], window: int) -> np.ndarray:
    data = inputs[0]
    result = np.empty_like(data)
    sums = np.zeros(data.shape[1], dtype=np.float64)
    counts = np.zeros(data.shape[1], dtype=np.int64)

    for row_index, row in enumerate(data):
        if row_index >= window:
            expired = data[row_index - window]
            valid = ~np.isnan(expired)
            sums[valid] -= expired[valid]
            counts[valid] -= 1

        valid = ~np.isnan(row)
        sums[valid] += row[valid]
        counts[valid] += 1
        np.divide(
            sums,
            counts,
            out=result[row_index],
            where=counts > 0,
        )
        result[row_index, counts == 0] = np.nan

    return result


def numpy_add(inputs: tuple[np.ndarray, ...], window: int) -> np.ndarray:
    del window
    left, right = inputs
    result = np.empty_like(left)
    for row_index in range(left.shape[0]):
        np.add(left[row_index], right[row_index], out=result[row_index])
    return result


def numpy_cs_zscore(inputs: tuple[np.ndarray, ...], window: int) -> np.ndarray:
    del window
    data = inputs[0]
    result = np.empty_like(data)
    for row_index, row in enumerate(data):
        valid = ~np.isnan(row)
        valid_count = int(np.count_nonzero(valid))
        mean = np.mean(row[valid]) if valid_count else 0.0
        result[row_index] = row - mean
        if valid_count > 1:
            stddev = np.std(row[valid], ddof=0)
            if not np.isclose(stddev, 0.0):
                result[row_index] /= stddev
    return result


def load_factor_compute(module_dir: Path | None):
    if module_dir is not None:
        sys.path.insert(0, str(module_dir.resolve()))
    try:
        return importlib.import_module("factor_compute")
    except ImportError as error:
        hint = (
            "Build the Python bindings and set PYTHONPATH, or pass "
            "--module-dir build_release/build/Release."
        )
        raise RuntimeError(hint) from error


def make_data(
    timestamps: int,
    stocks: int,
    nan_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    left = rng.standard_normal((timestamps, stocks))
    right = rng.standard_normal((timestamps, stocks))
    if nan_ratio > 0:
        left[rng.random(left.shape) < nan_ratio] = np.nan
        right[rng.random(right.shape) < nan_ratio] = np.nan
    return left, right


def create_executor(factor_compute, case: Case, stocks: int):
    graph = factor_compute.BuildFactorGraph(
        fields=list(case.fields),
        factor_expressions=[case.expression],
    )
    config = factor_compute.ExecutorConfig()
    config.init_args = factor_compute.InitArgs(stocks, 1)
    config.strategy = factor_compute.ExecutorStrategy.kSequential
    return factor_compute.CreateExecutor(graph, config)


def run_factor_compute_rebind(
    factor_compute,
    case: Case,
    inputs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, float]:
    timestamps, stocks = inputs[0].shape
    executor = create_executor(factor_compute, case, stocks)
    result = np.empty((timestamps, stocks), dtype=np.float64)

    start = time.perf_counter()
    for row_index in range(timestamps):
        executor.SetInput([source[row_index] for source in inputs])
        executor.SetOutput([result[row_index]])
        executor.Execute()
    elapsed = time.perf_counter() - start
    return result, elapsed


def run_factor_compute_execute_only(
    factor_compute,
    case: Case,
    inputs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, float]:
    timestamps, stocks = inputs[0].shape
    executor = create_executor(factor_compute, case, stocks)
    input_buffers = [np.empty(stocks, dtype=np.float64) for _ in inputs]
    output_buffer = np.empty(stocks, dtype=np.float64)
    result = np.empty((timestamps, stocks), dtype=np.float64)
    executor.SetInput(input_buffers)
    executor.SetOutput([output_buffer])

    execute_nanoseconds = 0
    for row_index in range(timestamps):
        for target, source in zip(input_buffers, inputs):
            np.copyto(target, source[row_index])
        start = time.perf_counter_ns()
        executor.Execute()
        execute_nanoseconds += time.perf_counter_ns() - start
        result[row_index] = output_buffer

    return result, execute_nanoseconds / 1e9


def timed_numpy(
    case: Case,
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    result = case.numpy_compute(inputs, window)
    return result, time.perf_counter() - start


def format_rate(elapsed: float, timestamps: int, stocks: int) -> str:
    nanoseconds_per_value = elapsed * 1e9 / (timestamps * stocks)
    return f"{elapsed:9.4f} s  {nanoseconds_per_value:9.2f} ns/value"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamps", type=int, default=10_000)
    parser.add_argument("--stocks", type=int, default=5_000)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--nan-ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument(
        "--module-dir",
        type=Path,
        help="Directory containing factor_compute*.so",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.timestamps <= 0 or args.stocks <= 0 or args.window <= 0:
        raise ValueError("timestamps, stocks, and window must be positive")
    if not 0.0 <= args.nan_ratio <= 1.0:
        raise ValueError("nan-ratio must be between 0 and 1")

    factor_compute = load_factor_compute(args.module_dir)
    left, right = make_data(
        args.timestamps,
        args.stocks,
        args.nan_ratio,
        args.seed,
    )
    cases = (
        Case(
            "ts_mean",
            ("left",),
            f"ts_mean(left,{args.window})",
            numpy_ts_mean,
        ),
        Case("add", ("left", "right"), "add(left,right)", numpy_add),
        Case(
            "cs_zscore",
            ("left",),
            "cs_zscore(left)",
            numpy_cs_zscore,
        ),
    )

    print(
        f"data: timestamps={args.timestamps}, stocks={args.stocks}, "
        f"window={args.window}, nan_ratio={args.nan_ratio}"
    )
    print("mode: one factor per graph, sequential executor")
    print(
        f"{'factor':<12} {'NumPy':>28} {'fc rebind':>28} "
        f"{'fc execute-only':>28} {'rebind/np':>10} {'exec/np':>9}"
    )

    for case in cases:
        inputs = (left, right) if len(case.fields) == 2 else (left,)
        numpy_result, numpy_elapsed = timed_numpy(case, inputs, args.window)
        rebind_result, rebind_elapsed = run_factor_compute_rebind(
            factor_compute,
            case,
            inputs,
        )
        execute_only_result, execute_only_elapsed = (
            run_factor_compute_execute_only(
                factor_compute,
                case,
                inputs,
            )
        )
        np.testing.assert_allclose(
            rebind_result,
            numpy_result,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            execute_only_result,
            numpy_result,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
        rebind_ratio = rebind_elapsed / numpy_elapsed
        execute_only_ratio = execute_only_elapsed / numpy_elapsed
        print(
            f"{case.name:<12} "
            f"{format_rate(numpy_elapsed, args.timestamps, args.stocks):>28} "
            f"{format_rate(rebind_elapsed, args.timestamps, args.stocks):>28} "
            f"{format_rate(execute_only_elapsed, args.timestamps, args.stocks):>28} "
            f"{rebind_ratio:9.2f}x {execute_only_ratio:8.2f}x"
        )


if __name__ == "__main__":
    main()
