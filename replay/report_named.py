"""Report only aggregate method events. No model calls or private examples."""

import argparse
import json
from pathlib import Path

from teaching_pilot.named_audit import report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--quarters", nargs="+", type=int, choices=(1, 2, 3, 4))
    parser.add_argument(
        "--matched",
        action="store_true",
        help="Use units where all methods and streams are finished.",
    )
    parser.add_argument(
        "--limit", type=int, help="Restrict to the first N unit IDs in each track."
    )
    args = parser.parse_args()
    print(
        json.dumps(report(args.root, args.quarters, args.matched, args.limit), indent=2)
    )
