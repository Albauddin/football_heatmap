
import time
import math

from collections import defaultdict
from contextlib import contextmanager


class PipelineProfiler:

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.measurements = defaultdict(list)

    @contextmanager
    def measure(self, name):
        if not self.enabled:
            yield
            return

        start = time.perf_counter()

        try:
            yield

        finally:
            elapsed = time.perf_counter() - start
            self.measurements[name].append(elapsed * 1000)

    def report(self):
        if not self.enabled:
            return

        print("\nPipeline latency profile")
        print("-" * 100)

        print(
            f"{'Component':<22}"
            f"{'Calls':>8}"
            f"{'Avg ms':>12}"
            f"{'Min ms':>12}"
            f"{'Max ms':>12}"
            f"{'P95 ms':>12}"
            f"{'Total ms':>15}"
        )

        print("-" * 100)

        for name, values in self.measurements.items():

            count = len(values)
            total = sum(values)
            average = total / count

            sorted_values = sorted(values)

            p95_index = math.ceil(count * 0.95) - 1
            p95 = sorted_values[p95_index]

            print(
                f"{name:<22}"
                f"{count:>8}"
                f"{average:>12.2f}"
                f"{min(values):>12.2f}"
                f"{max(values):>12.2f}"
                f"{p95:>12.2f}"
                f"{total:>15.2f}"
            )

        print("-" * 100)
