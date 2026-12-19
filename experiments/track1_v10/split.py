"""Separate first-observed installations without duplicating a person across folds."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def when(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


START = when("2020-02-01")
ENDS = {"feb": when("2020-03-01"), "mar": when("2020-04-01")}
WEEKS = {"feb": when("2020-02-03"), "mar": when("2020-03-02")}


def main():
    first = {}
    arms = defaultdict(set)
    dates = Counter()
    counts = Counter()
    with gzip.open("events.csv.gz", "rt") as f:
        for row in csv.reader(f):
            u, arm, install, test, learn, q, reply, t, y = row
            t = int(t)
            install = int(install)
            if u not in first or t < first[u][0]:
                first[u] = (t, install, arm)
            arms[u].add(arm)
            dates[t // 86400] += 1
            counts[learn, arm] += 1
    tag = {}
    for u, (t, install, arm) in first.items():
        if t < START:
            tag[u] = "train"
        else:
            for label, begin in WEEKS.items():
                if begin <= install < begin + 7 * 86400 and t < ENDS[label]:
                    tag[u] = label
    print("events", counts, "users", len(arms), "dates", len(dates))
    print(
        "earliest install cohort",
        Counter(tag.values()),
        "switches",
        Counter(k for u, k in tag.items() if len(arms[u]) != 1),
    )
    for k in WEEKS:
        print(k, Counter(first[u][2] for u, n in tag.items() if n == k))
    streams = {k: open(k + ".csv", "w", newline="") for k in ["train", *WEEKS]}
    writers = {k: csv.writer(f) for k, f in streams.items()}
    cutoff = dict(train=START, **ENDS)
    with gzip.open("events.csv.gz", "rt") as f:
        for row in csv.reader(f):
            label = tag.get(row[0])
            if label and int(row[7]) < cutoff[label]:
                writers[label].writerow(row)
    for f in streams.values():
        f.close()
    meta = {
        datetime.fromtimestamp(t * 86400, timezone.utc).date().isoformat(): v
        for t, v in dates.items()
    }
    Path("dates.json").write_text(json.dumps(meta, sort_keys=True))


if __name__ == "__main__":
    main()
