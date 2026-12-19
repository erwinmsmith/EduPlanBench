"""Extract anonymous paired outcomes after the server has verified all episodes."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from eduplan_v3.clinic.flash import PANEL, filename, jobs, read, version
from scope_results import score


def extract(bank, folder, path):
    source = bank / (PANEL + ".gz")
    if version(source) != (folder / "version").read_text():
        raise ValueError("Version changed")
    _, tasks, _, _, _ = read(source, PANEL)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "view",
                "method",
                "student",
                "task",
                "agenda",
                "n",
                "malformed",
                "order",
                "met",
                "Overall",
                "GSR",
                "PR",
            ]
        )
        for job in jobs(len(tasks)):
            i, v, m = job
            with gzip.open(filename(folder, job)) as file:
                r = json.load(file)
            t = tasks[i]
            assert (r["index"], r["view"], r["method"]) == job and r["cases"] == len(
                t.marks
            )
            seq = [s["case"] for s in r["trace"]]
            assert len(set(seq)) == len(seq)
            w.writerow(
                [
                    v,
                    m,
                    t.owner[1],
                    i,
                    t.request.module.name,
                    r["cases"],
                    int(bool(r["error"])),
                    " ".join(map(str, seq)),
                    "".join(str(int(x["met"])) for x in r["trace"]),
                    *score(r),
                ]
            )
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("bank", "folder", "path"):
        p.add_argument(k, type=Path)
    extract(**vars(p.parse_args()))
