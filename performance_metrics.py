"""Speedup, efficiency, cost, overhead and throughput."""


def compute_metrics(operations, processes, serial_time, parallel_time):
    """Return the standard parallel-computing metrics.

    speedup    S = Ts / Tp
    efficiency E = S / p
    cost       C = p * Tp
    overhead   To = C - Ts
    throughput   = operations / time   (hashes per second)
    """
    if operations < 1 or processes < 1:
        raise ValueError("operations and processes must be positive")
    if serial_time <= 0 or parallel_time <= 0:
        raise ValueError("execution times must be positive")

    speedup = serial_time / parallel_time
    cost = processes * parallel_time
    return {
        "operations": operations,
        "processes": processes,
        "serial_time": serial_time,
        "parallel_time": parallel_time,
        "speedup": speedup,
        "efficiency": speedup / processes,
        "cost": cost,
        "overhead": cost - serial_time,
        "serial_throughput": operations / serial_time,
        "parallel_throughput": operations / parallel_time,
        "better": "Parallel" if parallel_time < serial_time else "Serial",
    }
