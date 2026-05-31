import time
from contextlib import contextmanager
from typing import Dict, Any, Generator

class LatencyTracker:
    """
    Tracks execution latency across multiple stages of the RAG pipeline.
    """
    def __init__(self):
        self.latencies: Dict[str, float] = {}
        self.start_times: Dict[str, float] = {}

    def start(self, stage: str):
        """Start tracking a stage."""
        self.start_times[stage] = time.perf_counter()

    def stop(self, stage: str):
        """Stop tracking a stage and record its elapsed time in milliseconds."""
        if stage in self.start_times:
            elapsed = (time.perf_counter() - self.start_times[stage]) * 1000.0
            self.latencies[stage] = round(elapsed, 2)
            del self.start_times[stage]

    @contextmanager
    def measure(self, stage: str) -> Generator[None, None, None]:
        """
        Context manager syntax to track a block of code.
        Example:
            with tracker.measure("dense_retrieval"):
                 perform_dense_retrieval()
        """
        self.start(stage)
        try:
            yield
        finally:
            self.stop(stage)

    def get_report(self) -> Dict[str, float]:
        """Returns the logged stages and their execution times in ms."""
        # Calculate end_to_end total if stages are logged
        if self.latencies and "total" not in self.latencies:
            self.latencies["total"] = round(sum(self.latencies.values()), 2)
        return self.latencies
