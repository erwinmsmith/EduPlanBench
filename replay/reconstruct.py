"""Build in a separate directory and refuse mismatched inputs before parsing."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def checksum(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    for file, sha in json.loads(Path("sources.sha256.json").read_text()).items():
        if checksum(Path(file)) != sha:
            raise ValueError("different dataset: " + file)
    if list(Path("bank").glob("T*.jsonl")):
        raise FileExistsError("rebuild in a fresh directory")
    subprocess.run([sys.executable, "-m", "eduplan_v3.build", "1", "2"], check=True)
    subprocess.run([sys.executable, "-m", "eduplan_v3.xes"], check=True)
    for file, sha in json.loads(Path("expected.sha256.json").read_text()).items():
        if checksum(Path(file)) != sha:
            raise ValueError("different task bank: " + file)
    print("all three banks verified")
