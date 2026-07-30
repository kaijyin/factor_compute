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
    numpy_compute: Callable[
        [tuple[np.ndarray, ...], int],
        tuple[np.ndarray, float],
    ]


def numpy_ts_mean(
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[np.ndarray, float]:
    data = inputs[0]
    result = np.empty_like(data)
    sums = np.zeros(data.shape[1], dtype=np.float64)
    counts = np.zeros(data.shape[1], dtype=np.int64)

    start = time.perf_counter()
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

    return result, time.perf_counter() - start


def numpy_ts_mean_non_incremental(
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[np.ndarray, float]:
    data = inputs[0]
    result = np.empty_like(data)

    start = time.perf_counter()
    for row_index in range(data.shape[0]):
        window_start = max(0, row_index - window + 1)
        window_data = data[window_start : row_index + 1]
        valid = ~np.isnan(window_data)
        counts = np.count_nonzero(valid, axis=0)
        sums = np.nansum(window_data, axis=0)
        np.divide(
            sums,
            counts,
            out=result[row_index],
            where=counts > 0,
        )
        result[row_index, counts == 0] = np.nan

    return result, time.perf_counter() - start


def numpy_add(
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[np.ndarray, float]:
    del window
    left, right = inputs
    result = np.empty_like(left)

    start = time.perf_counter()
    for row_index in range(left.shape[0]):
        np.add(left[row_index], right[row_index], out=result[row_index])
    return result, time.perf_counter() - start


def numpy_cs_zscore(
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[np.ndarray, float]:
    del window
    data = inputs[0]
    result = np.empty_like(data)

    start = time.perf_counter()
    for row_index, row in enumerate(data):
        valid = ~np.isnan(row)
        valid_count = int(np.count_nonzero(valid))
        mean = np.mean(row[valid]) if valid_count else 0.0
        result[row_index] = row - mean
        if valid_count > 1:
            stddev = np.std(row[valid], ddof=0)
            if not np.isclose(stddev, 0.0):
                result[row_index] /= stddev
    return result, time.perf_counter() - start


def numpy_ts_mean_add(
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[np.ndarray, float]:
    left, right = inputs
    result = np.empty_like(left)
    ring = np.empty((window, left.shape[1]), dtype=np.float64)
    sums = np.zeros(left.shape[1], dtype=np.float64)
    counts = np.zeros(left.shape[1], dtype=np.int64)

    start = time.perf_counter()
    for row_index in range(left.shape[0]):
        current = np.add(left[row_index], right[row_index])
        slot = row_index % window
        if row_index >= window:
            expired = ring[slot]
            valid = ~np.isnan(expired)
            sums[valid] -= expired[valid]
            counts[valid] -= 1
        ring[slot] = current
        valid = ~np.isnan(current)
        sums[valid] += current[valid]
        counts[valid] += 1
        np.divide(sums, counts, out=result[row_index], where=counts > 0)
        result[row_index, counts == 0] = np.nan
    return result, time.perf_counter() - start


def numpy_cs_zscore_ts_mean_add(
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[np.ndarray, float]:
    left, right = inputs
    result = np.empty_like(left)
    ring = np.empty((window, left.shape[1]), dtype=np.float64)
    sums = np.zeros(left.shape[1], dtype=np.float64)
    counts = np.zeros(left.shape[1], dtype=np.int64)
    rolling_mean = np.empty(left.shape[1], dtype=np.float64)

    start = time.perf_counter()
    for row_index in range(left.shape[0]):
        current = np.add(left[row_index], right[row_index])
        slot = row_index % window
        if row_index >= window:
            expired = ring[slot]
            valid = ~np.isnan(expired)
            sums[valid] -= expired[valid]
            counts[valid] -= 1
        ring[slot] = current
        valid = ~np.isnan(current)
        sums[valid] += current[valid]
        counts[valid] += 1
        np.divide(sums, counts, out=rolling_mean, where=counts > 0)
        rolling_mean[counts == 0] = np.nan

        valid = ~np.isnan(rolling_mean)
        valid_count = int(np.count_nonzero(valid))
        mean = np.mean(rolling_mean[valid]) if valid_count else 0.0
        result[row_index] = rolling_mean - mean
        if valid_count > 1:
            stddev = np.std(rolling_mean[valid], ddof=0)
            if not np.isclose(stddev, 0.0):
                result[row_index] /= stddev
    return result, time.perf_counter() - start


def numpy_complex_5(
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[np.ndarray, float]:
    left, right = inputs
    result = np.empty_like(left)
    ring = np.empty((window, left.shape[1]), dtype=np.float64)
    sums = np.zeros(left.shape[1], dtype=np.float64)
    counts = np.zeros(left.shape[1], dtype=np.int64)
    rolling_mean = np.empty(left.shape[1], dtype=np.float64)

    start = time.perf_counter()
    for row_index in range(left.shape[0]):
        current = np.abs(left[row_index]) + right[row_index] * 2.0
        slot = row_index % window
        if row_index >= window:
            expired = ring[slot]
            valid = ~np.isnan(expired)
            sums[valid] -= expired[valid]
            counts[valid] -= 1
        ring[slot] = current
        valid = ~np.isnan(current)
        sums[valid] += current[valid]
        counts[valid] += 1
        np.divide(sums, counts, out=rolling_mean, where=counts > 0)
        rolling_mean[counts == 0] = np.nan

        valid = ~np.isnan(rolling_mean)
        valid_count = int(np.count_nonzero(valid))
        mean = np.mean(rolling_mean[valid]) if valid_count else 0.0
        result[row_index] = rolling_mean - mean
        if valid_count > 1:
            stddev = np.std(rolling_mean[valid], ddof=0)
            if not np.isclose(stddev, 0.0):
                result[row_index] /= stddev
    return result, time.perf_counter() - start


def numpy_complex_8(
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[np.ndarray, float]:
    left, right = inputs
    result = np.empty_like(left)
    ring_first = np.empty((window, left.shape[1]), dtype=np.float64)
    ring_second = np.empty((window, left.shape[1]), dtype=np.float64)
    sums_first = np.zeros(left.shape[1], dtype=np.float64)
    sums_second = np.zeros(left.shape[1], dtype=np.float64)
    counts_first = np.zeros(left.shape[1], dtype=np.int64)
    counts_second = np.zeros(left.shape[1], dtype=np.int64)
    mean_first = np.empty(left.shape[1], dtype=np.float64)
    mean_second = np.empty(left.shape[1], dtype=np.float64)
    combined = np.empty(left.shape[1], dtype=np.float64)

    start = time.perf_counter()
    for row_index in range(left.shape[0]):
        current_first = np.abs(left[row_index]) + right[row_index] * 2.0
        current_second = left[row_index] - right[row_index]
        slot = row_index % window
        if row_index >= window:
            expired_first = ring_first[slot]
            valid_first = ~np.isnan(expired_first)
            sums_first[valid_first] -= expired_first[valid_first]
            counts_first[valid_first] -= 1
            expired_second = ring_second[slot]
            valid_second = ~np.isnan(expired_second)
            sums_second[valid_second] -= expired_second[valid_second]
            counts_second[valid_second] -= 1

        ring_first[slot] = current_first
        valid_first = ~np.isnan(current_first)
        sums_first[valid_first] += current_first[valid_first]
        counts_first[valid_first] += 1
        np.divide(
            sums_first,
            counts_first,
            out=mean_first,
            where=counts_first > 0,
        )
        mean_first[counts_first == 0] = np.nan

        ring_second[slot] = current_second
        valid_second = ~np.isnan(current_second)
        sums_second[valid_second] += current_second[valid_second]
        counts_second[valid_second] += 1
        np.divide(
            sums_second,
            counts_second,
            out=mean_second,
            where=counts_second > 0,
        )
        mean_second[counts_second == 0] = np.nan

        np.add(mean_first, mean_second, out=combined)
        valid = ~np.isnan(combined)
        valid_count = int(np.count_nonzero(valid))
        mean = np.mean(combined[valid]) if valid_count else 0.0
        result[row_index] = combined - mean
        if valid_count > 1:
            stddev = np.std(combined[valid], ddof=0)
            if not np.isclose(stddev, 0.0):
                result[row_index] /= stddev
    return result, time.perf_counter() - start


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


def create_scaled_executor(
    factor_compute,
    factor_name: str,
    factor_count: int,
    stocks: int,
    window: int,
):
    if factor_name == "complex_5":
        fields = ["left", "right"]
        source_indices = [0, 1]
        shared_expression = (
            "cs_zscore("
            f"ts_mean(add(abs(left),multiply(right,2)),{window})"
            ")"
        )
    elif factor_name == "complex_8":
        fields = ["left", "right"]
        source_indices = [0, 1]
        shared_expression = (
            "cs_zscore(add("
            f"ts_mean(add(abs(left),multiply(right,2)),{window}),"
            f"ts_mean(subtract(left,right),{window})))"
        )
    else:
        raise ValueError(f"unsupported factor: {factor_name}")

    expressions: list[str] = []
    for index in range(factor_count):
        if index == 0:
            expressions.append(shared_expression)
        else:
            expressions.append(f"add({shared_expression},{index})")

    graph = factor_compute.BuildFactorGraph(
        fields=fields,
        factor_expressions=expressions,
    )
    config = factor_compute.ExecutorConfig()
    config.init_args = factor_compute.InitArgs(stocks, 1)
    config.strategy = factor_compute.ExecutorStrategy.kSequential
    executor = factor_compute.CreateExecutor(graph, config)
    return executor, source_indices, graph.GetNodeCount()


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


def benchmark_factor_scale(
    factor_compute,
    factor_name: str,
    factor_count: int,
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[float, int]:
    timestamps, stocks = inputs[0].shape
    executor, source_indices, graph_node_count = create_scaled_executor(
        factor_compute,
        factor_name,
        factor_count,
        stocks,
        window,
    )
    input_buffers = [
        np.empty(stocks, dtype=np.float64) for _ in source_indices
    ]
    output_buffers = [
        np.empty(stocks, dtype=np.float64) for _ in range(factor_count)
    ]
    executor.SetInput(input_buffers)
    executor.SetOutput(output_buffers)

    execute_nanoseconds = 0
    for row_index in range(timestamps):
        for target, source_index in zip(input_buffers, source_indices):
            np.copyto(target, inputs[source_index][row_index])
        start = time.perf_counter_ns()
        executor.Execute()
        execute_nanoseconds += time.perf_counter_ns() - start

    return execute_nanoseconds / 1e9, graph_node_count


def benchmark_numpy_scale(
    case: Case,
    factor_count: int,
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> float:
    elapsed = 0.0
    for _ in range(factor_count):
        _, factor_elapsed = case.numpy_compute(inputs, window)
        elapsed += factor_elapsed
    return elapsed


def timed_numpy(
    case: Case,
    inputs: tuple[np.ndarray, ...],
    window: int,
) -> tuple[np.ndarray, float]:
    return case.numpy_compute(inputs, window)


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
        "--factor-counts",
        default="1,5,10",
        help="Comma-separated factor counts for the scaling benchmark",
    )
    parser.add_argument(
        "--include-rebind",
        action="store_true",
        help="Also benchmark SetInput + SetOutput + Execute for every row",
    )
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
    factor_counts = tuple(
        sorted(
            {
                int(value)
                for value in args.factor_counts.split(",")
                if value
            }
        )
    )
    if not factor_counts or any(count <= 0 for count in factor_counts):
        raise ValueError("factor-counts must contain positive integers")

    factor_compute = load_factor_compute(args.module_dir)
    left, right = make_data(
        args.timestamps,
        args.stocks,
        args.nan_ratio,
        args.seed,
    )
    cases = (
        Case(
            "ts_mean_noninc",
            ("left",),
            f"ts_mean(left,{args.window})",
            numpy_ts_mean_non_incremental,
        ),
        Case(
            "ts_mean_inc",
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
    complexity_cases = (
        (
            1,
            Case("1_add", ("left", "right"), "add(left,right)", numpy_add),
        ),
        (
            2,
            Case(
                "2_mean_add",
                ("left", "right"),
                f"ts_mean(add(left,right),{args.window})",
                numpy_ts_mean_add,
            ),
        ),
        (
            3,
            Case(
                "3_z_mean_add",
                ("left", "right"),
                f"cs_zscore(ts_mean(add(left,right),{args.window}))",
                numpy_cs_zscore_ts_mean_add,
            ),
        ),
        (
            5,
            Case(
                "5_complex",
                ("left", "right"),
                "cs_zscore("
                f"ts_mean(add(abs(left),multiply(right,2)),{args.window})"
                ")",
                numpy_complex_5,
            ),
        ),
        (
            8,
            Case(
                "8_complex",
                ("left", "right"),
                "cs_zscore(add("
                f"ts_mean(add(abs(left),multiply(right,2)),{args.window}),"
                f"ts_mean(subtract(left,right),{args.window})))",
                numpy_complex_8,
            ),
        ),
    )
    complex_scale_cases = (
        Case("complex_5", ("left", "right"), "", numpy_complex_5),
        Case("complex_8", ("left", "right"), "", numpy_complex_8),
    )

    print(
        f"data: timestamps={args.timestamps}, stocks={args.stocks}, "
        f"window={args.window}, nan_ratio={args.nan_ratio}"
    )
    print("mode: one factor per graph, sequential executor")
    if args.include_rebind:
        print(
            f"{'factor':<12} {'NumPy':>28} {'fc rebind':>28} "
            f"{'fc execute-only':>28} {'rebind speedup':>15} "
            f"{'exec speedup':>13}"
        )
    else:
        print(
            f"{'factor':<12} {'NumPy':>28} "
            f"{'fc execute-only':>28} {'exec speedup':>13}"
        )

    for case in cases:
        inputs = (left, right) if len(case.fields) == 2 else (left,)
        numpy_result, numpy_elapsed = timed_numpy(case, inputs, args.window)
        execute_only_result, execute_only_elapsed = (
            run_factor_compute_execute_only(
                factor_compute,
                case,
                inputs,
            )
        )
        np.testing.assert_allclose(
            execute_only_result,
            numpy_result,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
        execute_only_speedup = numpy_elapsed / execute_only_elapsed
        if args.include_rebind:
            rebind_result, rebind_elapsed = run_factor_compute_rebind(
                factor_compute,
                case,
                inputs,
            )
            np.testing.assert_allclose(
                rebind_result,
                numpy_result,
                rtol=1e-10,
                atol=1e-10,
                equal_nan=True,
            )
            rebind_speedup = numpy_elapsed / rebind_elapsed
            print(
                f"{case.name:<12} "
                f"{format_rate(numpy_elapsed, args.timestamps, args.stocks):>28} "
                f"{format_rate(rebind_elapsed, args.timestamps, args.stocks):>28} "
                f"{format_rate(execute_only_elapsed, args.timestamps, args.stocks):>28} "
                f"{rebind_speedup:14.2f}x "
                f"{execute_only_speedup:12.2f}x"
            )
        else:
            print(
                f"{case.name:<12} "
                f"{format_rate(numpy_elapsed, args.timestamps, args.stocks):>28} "
                f"{format_rate(execute_only_elapsed, args.timestamps, args.stocks):>28} "
                f"{execute_only_speedup:12.2f}x"
            )

    print()
    print("single-factor complexity: fixed bindings, compute loop only")
    print(
        f"{'case':<16} {'operators':>10} {'NumPy':>28} "
        f"{'factor_compute':>28} {'speedup':>10}"
    )
    for operator_count, case in complexity_cases:
        inputs = (left, right)
        numpy_result, numpy_elapsed = timed_numpy(
            case,
            inputs,
            args.window,
        )
        factor_result, factor_elapsed = run_factor_compute_execute_only(
            factor_compute,
            case,
            inputs,
        )
        np.testing.assert_allclose(
            factor_result,
            numpy_result,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        )
        speedup = numpy_elapsed / factor_elapsed
        print(
            f"{case.name:<16} {operator_count:10d} "
            f"{format_rate(numpy_elapsed, args.timestamps, args.stocks):>28} "
            f"{format_rate(factor_elapsed, args.timestamps, args.stocks):>28} "
            f"{speedup:9.2f}x"
        )

    print()
    print("complex-factor count scaling: fixed bindings, compute loop only")
    print(
        f"{'factor':<12} {'count':>7} {'operators/factor':>17} "
        f"{'nodes':>7} {'NumPy independent':>28} "
        f"{'factor_compute':>28} {'speedup':>10}"
    )
    for case in complex_scale_cases:
        operator_count = 5 if case.name == "complex_5" else 8
        inputs = (left, right)
        for factor_count in factor_counts:
            numpy_elapsed = benchmark_numpy_scale(
                case,
                factor_count,
                inputs,
                args.window,
            )
            factor_elapsed, graph_node_count = benchmark_factor_scale(
                factor_compute,
                case.name,
                factor_count,
                inputs,
                args.window,
            )
            speedup = numpy_elapsed / factor_elapsed
            total_values = (
                args.timestamps * args.stocks * factor_count
            )
            print(
                f"{case.name:<12} {factor_count:7d} "
                f"{operator_count:17d} {graph_node_count:7d} "
                f"{format_rate(numpy_elapsed, 1, total_values):>28} "
                f"{format_rate(factor_elapsed, 1, total_values):>28} "
                f"{speedup:9.2f}x"
            )


if __name__ == "__main__":
    main()
