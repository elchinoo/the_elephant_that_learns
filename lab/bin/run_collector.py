"""
run_collector — start the metrics sampler that feeds lab_metrics.

    python bin/run_collector.py

Leave it running in its own terminal alongside the workload. The dashboard and
the ML models read whatever this collects.
"""

import _bootstrap_path  # noqa: F401

from lab import collector

if __name__ == "__main__":
    collector.run()
