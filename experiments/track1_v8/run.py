"""Run the revision pilot in a dedicated local directory, starting from source archives."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from fetch import prepare

HERE = Path(__file__).resolve().parent
STAGES = (
    "extract",
    "temporal_source",
    "lesson_source",
    "feedback",
    "paired_source",
    "core",
    "revision",
    "prospective",
    "response",
    "teaching",
    "clocked",
    "evidence",
    "paired",
    "interactive",
    "panel",
    "verify_constraints",
    "audit",
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--output",
        type=Path,
        default=HERE / "runs" / "pilot",
        help="Dedicated directory for both source archives and regenerated results",
    )
    cli.add_argument(
        "--download",
        action="store_true",
        help="Allow fetching missing archives from GitHub",
    )
    args = cli.parse_args()
    out = args.output.resolve()
    if out == HERE or out in HERE.parents:
        cli.error(
            "Please use a dedicated run directory, separate from the source files."
        )
    out.mkdir(parents=True, exist_ok=True)
    prepare(out, args.download)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    # Validation uses assertions even if the caller has enabled optimization.
    env.pop("PYTHONOPTIMIZE", None)
    for stage in STAGES:
        print(f"\n-- {stage} --", flush=True)
        subprocess.run(
            [sys.executable, "-u", str(HERE / f"{stage}.py")],
            cwd=out,
            env=env,
            check=True,
        )
    print(f"Verified pilot results in {out}")


if __name__ == "__main__":
    main()
