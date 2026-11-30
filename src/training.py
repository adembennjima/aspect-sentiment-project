"""Launch the existing GPU training programs from one documented entry point.

The historical scripts retain their original settings and outputs. This launcher
checks input files and runs exactly one script; it does not retrain a model when
called with ``--check``.
"""

import argparse
import subprocess
import sys

from models.utils import JOBS, missing_inputs, project_root


def main(argv: list[str] | None = None) -> int:
    """Check prerequisites, then optionally start one model training script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=sorted(JOBS))
    parser.add_argument(
        "--check", action="store_true",
        help="verify processed input files without starting GPU training",
    )
    args = parser.parse_args(argv)

    root = project_root()
    job = JOBS[args.component]
    absent = missing_inputs(job, root)
    if absent:
        parser.error("missing training inputs: " + ", ".join(absent))

    if args.check:
        print(f"{args.component}: inputs present; training script: {job.script}")
        return 0

    print(f"Starting {args.component} training with {job.script}", flush=True)
    subprocess.run([sys.executable, job.script], cwd=root, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
