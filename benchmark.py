"""Measure serial vs parallel performance and build the AI training dataset.

Run from the project folder:
    python benchmark.py            full benchmark (several minutes)
    python benchmark.py --quick    smaller benchmark
"""

import argparse
import csv
import platform
import statistics
from datetime import datetime
from pathlib import Path

from parallel_hashing import available_processors, run_parallel
from performance_metrics import compute_metrics
from serial_hashing import generate_passwords, run_serial

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "performance_data.csv"

PLANS = {
    "quick": {
        "operations": [10, 100, 1000, 10000, 50000],
        "rounds": [1, 20, 100, 500],
        "repeats": 1,
        "max_total_work": 5_000_000,
    },
    "full": {
        "operations": [10, 100, 500, 1000, 5000, 10000, 25000, 50000, 100000],
        "rounds": [1, 5, 20, 100, 500],
        "repeats": 3,
        "max_total_work": 10_000_000,
    },
}


def process_options():
    """Process counts to benchmark on this computer."""
    cpus = available_processors()
    return sorted({n for n in (2, 4, cpus) if 2 <= n <= max(4, cpus)})


def machine_info():
    return {
        "cpu_count": available_processors(),
        "os": platform.system(),
        "python_version": platform.python_version(),
    }


def compare(operations, processes, rounds=1, repeats=1, passwords=None):
    """Run both modes, check the hashes match, and return metrics.

    With repeats > 1 the median time of each mode is used.
    """
    if passwords is None:
        passwords = generate_passwords(operations)
    serial_times, parallel_times = [], []
    for _ in range(repeats):
        serial_hashes, ts = run_serial(passwords, rounds=rounds)
        parallel_hashes, tp = run_parallel(passwords, processes, rounds=rounds)
        if serial_hashes != parallel_hashes:
            raise RuntimeError("Serial and parallel hashes do not match")
        serial_times.append(ts)
        parallel_times.append(tp)
    result = compute_metrics(
        len(passwords), processes,
        statistics.median(serial_times), statistics.median(parallel_times),
    )
    result["rounds"] = rounds
    return result


def build_configurations(mode):
    plan = PLANS[mode]
    return [
        (n, r, p)
        for n in plan["operations"]
        for r in plan["rounds"]
        for p in process_options()
        if n * r <= plan["max_total_work"]
    ]


def run_benchmark(mode="full", progress=None, output=DATASET_PATH):
    """Benchmark every configuration and save the CSV.

    `progress(done, total, message)` is called after each configuration.
    The file is replaced only after the whole run succeeds.
    """
    configs = build_configurations(mode)
    repeats = PLANS[mode]["repeats"]
    info = machine_info()
    rows = []
    for i, (operations, rounds, processes) in enumerate(configs, start=1):
        result = compare(operations, processes, rounds, repeats)
        rows.append({
            **result, **info, "repeats": repeats,
            "measured_at": datetime.now().isoformat(timespec="seconds"),
        })
        if progress:
            progress(i, len(configs),
                     f"{operations:,} passwords x {rounds} rounds, "
                     f"{processes} processes -> {result['better']}")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="smaller benchmark")
    args = parser.parse_args()
    path = run_benchmark(
        "quick" if args.quick else "full",
        progress=lambda d, t, m: print(f"[{d}/{t}] {m}", flush=True),
    )
    print(f"\nSaved dataset to {path}")
    print("Next step: python ai_prediction.py")


if __name__ == "__main__":  # required for multiprocessing on Windows
    main()
