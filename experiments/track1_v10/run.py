"""Build the bounded Swift pilot under a dedicated output directory."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://owncloud.mpi-sws.org/index.php/s/Pgn3Q9N592Z8MgZ/download"
DIGEST = "b582da91b05e16dbda0fb14b52118e41b6f0f566a457c8991a0fa2859179c6af"


def check(p):
    with p.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected Swift archive. Check the data release.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE / "runs" / "pilot")
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    out = args.output.resolve()
    if out == HERE or out in HERE.parents:
        cli.error("Choose a dedicated output directory.")
    out.mkdir(exist_ok=True, parents=True)
    archive = out / "swift.tar.gz"
    if archive.exists():
        check(archive)
    else:
        if not args.download:
            cli.error("Provide swift.tar.gz in the run directory, or use --download.")
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            p = Path(tmp) / archive.name
            with urllib.request.urlopen(URL, timeout=120) as src, p.open("wb") as sink:
                shutil.copyfileobj(src, sink)
            check(p)
            p.replace(archive)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONOPTIMIZE", None)
    for mod in (
        "extract_stream",
        "split",
        "features",
        "pilot",
        "transfer",
        "follow",
        "checks",
        "robustness",
    ):
        print("Running", mod, flush=True)
        subprocess.run(
            [sys.executable, "-u", str(HERE / (mod + ".py"))],
            env=env,
            cwd=out,
            check=True,
        )
    print("Verified Swift replay in", out)


if __name__ == "__main__":
    main()
