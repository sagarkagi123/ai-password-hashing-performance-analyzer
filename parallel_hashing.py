"""Parallel execution: split the passwords into chunks and hash them in
several processes at the same time."""

import multiprocessing as mp
import os
import time

from serial_hashing import DEFAULT_SALT, hash_batch

CHUNKS_PER_PROCESS = 4  # a few chunks per worker helps balance the load


def available_processors():
    return os.cpu_count() or 1


def split_into_chunks(items, number_of_chunks):
    """Split a list into at most `number_of_chunks` parts of similar size."""
    if not items:
        return []
    number_of_chunks = max(1, min(number_of_chunks, len(items)))
    size, extra = divmod(len(items), number_of_chunks)
    chunks, start = [], 0
    for i in range(number_of_chunks):
        end = start + size + (1 if i < extra else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


def run_parallel(passwords, processes, salt=DEFAULT_SALT, rounds=1):
    """Hash using a process pool. Returns (hashes, elapsed_seconds).

    The timer includes starting the processes, sending data to them and
    collecting results. This is the real overhead of parallel computing.
    "spawn" is the Windows start method; using it everywhere keeps behaviour
    consistent across operating systems.
    """
    if processes < 1:
        raise ValueError("processes must be at least 1")
    start = time.perf_counter()
    tasks = [(chunk, salt, rounds)
             for chunk in split_into_chunks(passwords, processes * CHUNKS_PER_PROCESS)]
    context = mp.get_context("spawn")
    with context.Pool(processes=processes) as pool:
        results = pool.starmap(hash_batch, tasks)
        pool.close()
        pool.join()
    hashes = [h for chunk in results for h in chunk]
    return hashes, time.perf_counter() - start
