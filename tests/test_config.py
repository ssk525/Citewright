"""The `shared` cache must build its object once, even under concurrent first calls."""

import time
from concurrent.futures import ThreadPoolExecutor

from citewright.config import shared


def test_shared_builds_once_when_threads_ask_together():
    built = []

    @shared
    def slow(name):
        time.sleep(0.05)  # slow enough that all four threads arrive before it finishes
        built.append(name)
        return object()

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(slow, ["x"] * 4))
    assert built == ["x"]
    assert len(set(map(id, results))) == 1
