"""Run two bounded, local, public-data pilots and write aggregate tables only."""

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import curriculum
import math_trial
import programming

SOURCES = {
    "assist.zip": (
        "kirkvanacore/Non-Cognitive-Interventions_ASSSITments",
        "2708d9d1622a2cb36ad531eaf73c7dec77dd4c97",
        {
            "motivational_v1.csv": "5c9702d13aa39301ddd1e7873552d2f796565ea7be8f9995d60fbc935a0a65cf",
            "motivational_v1_new.csv": "06bc75a518a48d338834622816c200ad52b921851092cbec5468ccca31068e33",
        },
    ),
    "db.zip": (
        "umass-ml4ed/progFeed-dataset-public",
        "e020c7c013187dba7b4130991eadc539d115526a",
        {
            "all_submissions_consolidated.csv": "228124c59a5b5a87dec983b43099ec31abe6ca1dcfba45e3aaddc3d83382895b"
        },
    ),
}


def verify(path, commit, sha):
    with zipfile.ZipFile(path) as archive:
        if archive.comment != commit.encode("ascii"):
            raise ValueError("Archive revision mismatch")
        for name, expected in sha.items():
            (member,) = [
                p
                for p in archive.namelist()
                if p.endswith("/" + name)
                and (name == "all_submissions_consolidated.csv" or "/raw0.2/" in p)
            ]
            with archive.open(member) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Digest mismatch for {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    for name, (repo, commit, sha) in SOURCES.items():
        file = root / name
        if file.exists():
            verify(file, commit, sha)
        elif args.download:
            with TemporaryDirectory(dir=root) as folder:
                tmp = Path(folder) / name
                urllib.request.urlretrieve(
                    f"https://codeload.github.com/{repo}/zip/{commit}", tmp
                )
                verify(tmp, commit, sha)
                tmp.replace(file)
        else:
            raise FileNotFoundError(f"Provide {file} or use --download")
    prog = programming.read(root / "db.zip")
    summaries = (
        math_trial.run(root / "assist.zip")
        | programming.run(prog)
        | curriculum.run(prog)
    )
    for name, rows in summaries.items():
        pd.DataFrame(rows).to_csv(
            root / (name + ".csv"), index=False, float_format="%.10g"
        )
    print(f"Wrote {len(summaries)} aggregate tables to {root}")


if __name__ == "__main__":
    main()
