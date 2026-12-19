"""Generate small Track 1 banks from the original MOOCCubeX files, offline."""

import gzip
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .core import Evidence

SUBJECTS = {"math": "数学", "cs": "计算机科学与技术", "psy": "心理学"}
LOCAL = timezone(timedelta(hours=8))
RANGES = json.loads(Path(__file__).with_name("ranges.json").read_text())
HASHES = {
    "entities/course.json": "ed7fba469a102a825afd5369da8b4fabc1f24fc1b9a13bdec1106bec27b052fc",
    "relations/concept-video.txt": "a021e23182e5619684abbdd47dbeabee8965b49b0a0aebb04af7249c7de7439c",
    "relations/video_id-ccid.txt": "394ff5298516d9f710acec6d666668765927c90d7e816968d1e8b4caa6358c4e",
    "entities/video.json": "ccf4547a2fdfca775aefb9052cd046b26d222026621b7c4a2a2fb719643acf86",
}


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Data version mismatch {path.name}")


def bank():
    key = "bank/T1.jsonl"
    check(Path(key), json.loads(Path("expected.sha256.json").read_text())[key])
    with open(key) as f:
        return {t["id"]: t for t in map(json.loads, f)}


def catalog(base, tasks, subtitles):
    """Join by exact domain, goal and CCID. Distinct editions of one
    identical set of resources give only one workshop for this target."""
    targets = {
        (SUBJECTS[t["public"]["subject"]], t["goal"]): tid for tid, t in tasks.items()
    }
    concepts = defaultdict(set)
    with (base / "relations/concept-video.txt").open() as data:
        for row in data:
            tag, ccid = row.rstrip().split("\t")
            name, domain = tag[2:].rsplit("_", 1)
            if (domain, name) in targets:
                concepts[ccid].add(targets[domain, name])
    tags = {}
    for ccid, clip in subtitles(concepts):
        for tid in concepts[ccid]:
            goal = tasks[tid]["goal"]
            spans = tuple(
                (a, b)
                for a, b, t in zip(
                    clip["start"], clip["end"], clip["text"], strict=True
                )
                if goal in t and a < b
            )
            if spans:
                tags[ccid, tid] = spans
    videos = {}
    with (base / "relations/video_id-ccid.txt").open() as data:
        for row in data:
            key, ccid = row.strip().split()
            if ccid in concepts:
                videos[key] = ccid
    groups = {}
    with (base / "entities/course.json").open() as data:
        for course in map(json.loads, data):
            units = defaultdict(dict)
            for item in course["resource"]:
                ccid = videos.get(item["resource_id"])
                heads = item["titles"]
                if not ccid or not heads or not heads[0]:
                    continue
                for tid in concepts[ccid]:
                    if (ccid, tid) in tags:
                        units[tid, heads[0]].setdefault(
                            ccid, " / ".join(str(s) for s in heads[1:] if s)
                        )
            for (tid, chapter), resources in units.items():
                if len(resources) < 2:
                    continue
                key = tid, tuple(sorted(resources))
                if key not in groups:
                    groups[key] = {
                        "course": course["name"],
                        "chapter": chapter,
                        "order": list(resources),
                        "names": list(resources.values()),
                    }
    return videos, groups, tags


def read_videos(path, concepts):
    with path.open("rb") as f:
        for line in f:
            record = json.loads(line)
            if record["ccid"] in concepts:
                yield record["ccid"], record


def samples(path, split, videos, *, blocks=None):
    # Discard both partial edge records. Never store names, user IDs or raw rows.
    with path.open("rb") as f:
        for a, b, expected in (RANGES[split] if blocks is None else blocks):
            f.seek(a)
            blob = f.read(b - a + 1)
            if hashlib.sha256(blob).hexdigest() != expected:
                raise ValueError("Unexpected user-video range")
            lines = blob.splitlines()[1:-1]
            rows = []
            for line in lines:
                seq = json.loads(line)["seq"]
                selected = [
                    (v["video_id"], v["segment"])
                    for v in seq
                    if v["video_id"] in videos
                ]
                if selected:
                    rows.append(selected)
            yield len(lines), rows


def build(tasks, index, parts, *, strict=True):
    videos, groups, tags = index
    lookup = defaultdict(list)
    for key, meta in groups.items():
        for i, v in enumerate(meta["order"]):
            lookup[v].append((key, i))
    updates = defaultdict(lambda: defaultdict(dict))
    source_count = 0
    for n, students in parts:
        for learner, records in enumerate(students, source_count):
            for video, segments in records:
                if video not in videos:
                    continue
                v = videos[video]
                for seg in segments:
                    lo, hi = seg["start_point"], seg["end_point"]
                    if hi <= lo:
                        continue
                    day = (
                        datetime.fromtimestamp(seg["local_start_time"], LOCAL)
                        .date()
                        .toordinal()
                    )
                    for key, pos in lookup[v]:
                        bit = 1 << pos
                        support = not strict or any(
                            lo <= a and hi >= b for a, b in tags[v, key[0]]
                        )
                        daily = updates[key][day]
                        daily[learner] = daily.get(learner, Evidence()).union(
                            Evidence(bit, bit if support else 0)
                        )
        source_count += n
    workshops = []
    handles = defaultdict(dict)
    origin = min((d for vals in updates.values() for d in vals), default=0)
    for key, events in sorted(updates.items()):
        tid, _ = key
        anon = handles[tid]
        # Private goal-scoped linkage. A planner must not see these internal keys.
        series = []
        for day, delta in sorted(events.items()):
            series.append(
                [
                    day - origin,
                    [
                        [anon.setdefault(w, len(anon)), e.touched, e.anchor]
                        for w, e in sorted(delta.items())
                    ],
                ]
            )
        workshops.append(
            dict(
                tid=tid,
                unit=hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16],
                **groups[key],
                series=series,
            )
        )
    return {
        # Include the static catalog even for materials without a future view.
        "library": [[key[0], list(key[1])] for key in sorted(groups)],
        "rows": source_count,
        "goals": len(tasks),
        "linked_goals": len({t for t, _ in groups}),
        "workshops": workshops,
    }


def save(directory, split, data):
    directory.mkdir(exist_ok=True, parents=True)
    with gzip.open(directory / (split + ".json.gz"), "wt") as f:
        json.dump(data, f, ensure_ascii=False)


def generate(root, output):
    for key, digest in HASHES.items():
        check(root / key, digest)
    tasks = bank()
    index = catalog(
        root,
        tasks,
        lambda concepts: read_videos(root / "entities/video.json", concepts),
    )
    for split in RANGES:
        parts = list(samples(root / "relations/user-video.json", split, index[0]))
        save(output, split, build(tasks, index, parts))
        save(output, split + "_broad", build(tasks, index, parts, strict=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.root, args.output)
