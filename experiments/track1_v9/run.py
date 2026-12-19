"""Rebuild the Track 1 revision clinic and course-end comparisons."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
V8 = HERE.parent / "track1_v8"
sys.path.insert(0, str(V8))
from fetch import SOURCES, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "runs" / "pilot")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow downloading the pinned ProgFeed archive",
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if out in (HERE, V8) or out in HERE.parents:
        parser.error("Use a dedicated output directory.")
    if not shutil.which("c++"):
        parser.error("A C++17 compiler named c++ is needed for exact order search.")
    out.mkdir(parents=True, exist_ok=True)
    repo, sha, name = SOURCES[0]
    dest = out / name
    if not dest.exists():
        if not args.download:
            parser.error(f"Place {name} in {out} or use --download")
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            target = Path(tmp) / name
            urllib.request.urlretrieve(
                f"https://codeload.github.com/{repo}/zip/{sha}", target
            )
            verify(target, sha)
            target.replace(dest)
    verify(dest, sha)
    env = dict(
        os.environ, PYTHONPATH=str(V8), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0"
    )
    env.pop("PYTHONOPTIMIZE", None)
    stages = [
        (V8, ("extract", "temporal_source", "lesson_source", "feedback", "response")),
        (
            HERE,
            (
                "study",
                "clinic",
                "workshop",
                "exact",
                "retention",
                "bounds",
                "paired_lab",
                "views",
                "notebook",
                "session",
                "verify",
                "demo",
            ),
        ),
    ]
    for root, names in stages:
        for mod in names:
            print(f"-- {mod} --", flush=True)
            subprocess.run(
                [sys.executable, "-u", str(root / (mod + ".py"))],
                cwd=out,
                env=env,
                check=True,
            )
    print("Verified course pilot in", out)


if __name__ == "__main__":
    main()
