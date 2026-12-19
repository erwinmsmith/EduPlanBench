"""Stream the pinned trial archive. Store only pseudonymous lesson records locally."""

import calendar
import csv
import gzip
import hashlib
import io
import json
import re
import tarfile
from datetime import datetime
from functools import cache
from pathlib import Path


@cache
def prefix(s):
    return calendar.timegm(datetime.strptime(s, "%b %d %Y").timetuple())


def timestamp(s):
    assert s.endswith(" GMT+0000 (UTC)")
    return prefix(s[4:15]) + int(s[16:18]) * 3600 + int(s[19:21]) * 60 + int(s[22:24])


@cache
def token(x):
    return hashlib.sha256(("review-v10/" + x).encode()).hexdigest()[:24]


def extract():
    sizes = {}
    last = ""
    with (
        tarfile.open("swift.tar.gz", "r|gz") as archive,
        gzip.open("events.csv.gz", "wt", compresslevel=1) as dest,
    ):
        writer = csv.writer(dest)
        for entry in archive:
            if not entry.isfile():
                continue
            name = Path(entry.name).name
            if not re.fullmatch("stats_[0-9]{8}.csv", name):
                continue
            assert name > last, (last, name)
            last = name
            if name > "stats_20200331.csv":
                break
            stream = csv.reader(
                io.StringIO(archive.extractfile(entry).read().decode("utf-8-sig"))
            )
            head = next(stream)
            names = (
                "set",
                "user",
                "algorithm",
                "dateinstallation",
                "test",
                "learn",
                "question",
                "reply",
                "datecreated",
                "correct",
            )
            idx = [head.index(k) for k in names]
            total = keep = 0
            for r in stream:
                total += 1
                if r[idx[0]] != "B":
                    continue
                _, user, arm, install, test, learn, item, reply, t, correct = (
                    r[i] for i in idx
                )
                if not user or not test or not item or not install:
                    continue
                assert correct in ("0", "1") and learn in ("0", "1")
                writer.writerow(
                    [
                        token(user),
                        arm,
                        timestamp(install),
                        token(test),
                        learn,
                        item,
                        reply,
                        timestamp(t),
                        correct,
                    ]
                )
                keep += 1
            sizes[name] = [total, keep]
            if len(sizes) % 10 == 0:
                print(name, total, keep, flush=True)
    Path("flow.json").write_text(json.dumps(sizes))
    print(
        len(sizes), sum(n for n, _ in sizes.values()), sum(n for _, n in sizes.values())
    )


if __name__ == "__main__":
    extract()
