"""Input generation, SHA-256 hashing and serial (one process) execution."""

import hashlib
import random
import string
import time

DEFAULT_SALT = "demo-salt"
ALPHABET = string.ascii_letters + string.digits + "!@#$%&*"


def generate_passwords(count, length=12, seed=42):
    """Create `count` random test passwords. The same seed gives the same list."""
    rng = random.Random(seed)
    return ["".join(rng.choices(ALPHABET, k=length)) for _ in range(count)]


def hash_password(password, salt=DEFAULT_SALT, rounds=1):
    """Salted SHA-256, applied `rounds` times (more rounds = more CPU work)."""
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    digest = hashlib.sha256((salt + password).encode("utf-8")).digest()
    for _ in range(rounds - 1):
        digest = hashlib.sha256(digest).digest()
    return digest.hex()


def hash_batch(passwords, salt=DEFAULT_SALT, rounds=1):
    """Hash a list of passwords, keeping their order."""
    return [hash_password(p, salt, rounds) for p in passwords]


def run_serial(passwords, salt=DEFAULT_SALT, rounds=1):
    """Hash everything sequentially. Returns (hashes, elapsed_seconds)."""
    start = time.perf_counter()
    hashes = hash_batch(passwords, salt, rounds)
    return hashes, time.perf_counter() - start
