"""
Latency Metrics for Cloud-Native Arrhythmia Monitoring

Implements lightweight latency and throughput monitoring utilities
for real-time ECG inference pipelines (e.g., AWS SageMaker endpoints).

Designed for:
- Low-overhead instrumentation
- Real-time inference monitoring
- Healthcare latency requirements
"""

import time
import numpy as np
from collections import deque
from typing import Dict


class LatencyMonitor:
    """
    Tracks inference latency statistics over a rolling window.
    """

    def __init__(self, window_size: int = 100):
        """
        Args:
            window_size (int): Number of recent samples to track
        """
        self.window_size = window_size
        self.latencies_ms = deque(maxlen=window_size)

    def record(self, latency_ms: float):
        """
        Records a single inference latency.

        Args:
            latency_ms (float): Latency in milliseconds
        """
        self.latencies_ms.append(latency_ms)

    def summary(self) -> Dict[str, float]:
        """
        Computes latency statistics.

        Returns:
            Dict[str, float]: Latency metrics
        """
        if not self.latencies_ms:
            return {
                "count": 0,
                "mean_ms": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
            }

        latencies = np.array(self.latencies_ms)

        return {
            "count": len(latencies),
            "mean_ms": float(np.mean(latencies)),
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
        }


# ---------------------------------------------------------
# Timing Utilities
# ---------------------------------------------------------

class Timer:
    """
    Context manager for timing inference calls.
    """

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        self.elapsed_ms = (self.end_time - self.start_time) * 1000


# ---------------------------------------------------------
# Example Usage
# ---------------------------------------------------------

if __name__ == "__main__":
    monitor = LatencyMonitor(window_size=50)

    # Simulate inference calls
    for _ in range(100):
        with Timer() as t:
            time.sleep(np.random.uniform(0.005, 0.02))  # Simulated inference

        monitor.record(t.elapsed_ms)

    print("Latency Summary:")
    for k, v in monitor.summary().items():
        print(f"{k}: {v:.2f}")
