"""Obtain and verify the two pinned GitHub source archives for local replay."""

import urllib.request
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCES = (
    (
        "umass-ml4ed/progFeed-dataset-public",
        "e020c7c013187dba7b4130991eadc539d115526a",
        "db.zip",
    ),
    ("kpresler/SQLRepair", "1566aea64f695213538f210405effbf198a1b10e", "sql.zip"),
)


def verify(path, sha):
    with zipfile.ZipFile(path) as archive:
        if archive.comment != sha.encode("ascii"):
            raise ValueError(f"{path} does not identify the pinned commit {sha}")


def prepare(directory: Path, download: bool):
    for repo, sha, name in SOURCES:
        dest = directory / name
        if dest.exists():
            verify(dest, sha)
            continue
        if not download:
            raise FileNotFoundError(f"Missing {dest}. Run with --download first.")
        with TemporaryDirectory(dir=directory) as folder:
            temp = Path(folder) / name
            print(f"Downloading {repo} at {sha}", flush=True)
            urllib.request.urlretrieve(
                f"https://codeload.github.com/{repo}/zip/{sha}", temp
            )
            verify(temp, sha)
            temp.replace(dest)
