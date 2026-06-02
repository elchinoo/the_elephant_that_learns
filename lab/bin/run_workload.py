"""
run_workload — start the continuous, knob-driven load generator.

    python bin/run_workload.py

Leave it running in its own terminal for the whole exercise. Change the load
live from the dashboard, or with bin/control.py.
"""

import _bootstrap_path  # noqa: F401

from lab import workload

if __name__ == "__main__":
    workload.run()
