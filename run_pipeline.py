"""Reproduces every number in RESULTS.md from a fresh clone.

Runs each phase script in sequence via `python -m src.X`, exactly the commands
documented as "Reproduce:" throughout RESULTS.md, and stops on the first failure.

Not included: `src.mlflow_tracking`. It re-runs the same nested CV a second time
purely to persist already-computed numbers to the MLflow tracking store -- it
doesn't produce any number that isn't already in RESULTS.md, so it's a separate,
optional step (see README) rather than part of the default reproduction path, to
keep this script's runtime reasonable.
"""

import subprocess
import sys
import time

STEPS = [
    "src.data_ingestion",
    "src.leakage_audit",
    "src.train",
    "src.evaluate",
    "src.interpret",
    "src.monitoring",
]


def main() -> int:
    overall_start = time.time()
    for step in STEPS:
        print(f"\n{'=' * 90}\nRUNNING: python -m {step}\n{'=' * 90}")
        step_start = time.time()
        result = subprocess.run([sys.executable, "-m", step])
        elapsed = time.time() - step_start
        if result.returncode != 0:
            print(f"\nFAILED: python -m {step} exited with code {result.returncode} "
                  f"after {elapsed:.1f}s")
            return result.returncode
        print(f"\nOK: python -m {step} finished in {elapsed:.1f}s")

    total_elapsed = time.time() - overall_start
    print(f"\n{'=' * 90}\nPIPELINE COMPLETE in {total_elapsed:.1f}s -- "
          f"see RESULTS.md for the numbers this should have reproduced.\n{'=' * 90}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
