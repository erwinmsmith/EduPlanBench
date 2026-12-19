"""Build a public course catalog and private learner deltas for the T1 pilot."""

import gzip
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from ..bridge.source import (
    HASHES,
    LOCAL,
    RANGES,
    SUBJECTS,
    bank,
    check,
    read_videos,
    save,
)

EXTRA = {
    "relations/concept-problem.txt": "7f8aaeb76fd78efbcf3bc1194d484b888d3dc1602e0229601ef6007577617406",
    "relations/exercise-problem.txt": "273aee7255dd8ad8d8b9e69b480d0867955422ed44b0d6d6af4ccc43c170e661",
}
VARIANTS = ("assessed", "tagged")


def ranges():
    blocks = json.loads(Path(__file__).with_name("replication.json").read_text())
    expected = [3179221944 * (4 * i + 3) // 64 for i in range(16)]
    if [a for a, b, h in blocks] != expected or any(
        b - a + 1 != 4194304 for a, b, h in blocks
    ):
        raise ValueError("Unexpected sample geometry")
    if any(
        a <= r and l <= b
        for a, b, _ in blocks
        for old in RANGES.values()
        for l, r, _ in old
    ):
        raise ValueError("Sample overlap")
    previous = {**RANGES, "replication": blocks}
    extra = json.loads(Path(__file__).with_name("followup.json").read_text())
    expected = [3179221944 * (5 * i + 1) // 80 for i in range(16)]
    if [a for a, b, h in extra] != expected or any(
        b - a + 1 != 2097152 for a, b, h in extra
    ):
        raise ValueError("Follow-up geometry")
    if any(
        a <= r and l <= b
        for a, b, _ in extra
        for old in previous.values()
        for l, r, _ in old
    ):
        raise ValueError("Follow-up overlap")
    return {**previous, "followup": extra}


def relation(root, name):
    with (root / "relations" / (name + ".txt")).open() as f:
        for line in f:
            left, right = line.rstrip().split("\t")
            name_, domain = left[2:].rsplit("_", 1)
            yield (domain, name_), right


def question_index(root):
    questions = defaultdict(set)
    for key, q in relation(root, "concept-problem"):
        questions[q].add(key)
    exercises = defaultdict(set)
    with (root / "relations/exercise-problem.txt").open() as f:
        for line in f:
            ex, q = line.split()
            if q in questions:
                exercises[ex].update(questions[q])
    return exercises


def tokenizer():
    import jieba

    cut = jieba.Tokenizer()
    with cut.get_dict_file() as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        jieba.__version__ != "0.42.1"
        or digest != "7197c3211ddd98962b036cdf40324d1ea2bfaa12bd028e68faa70111a88e12a8"
    ):
        raise ValueError("Unexpected tokenizer or dictionary")

    def boundaries(text):
        ends = {0}
        pos = 0
        for word in cut.cut(text, HMM=False):
            pos += len(word)
            ends.add(pos)
        if pos != len(text):
            raise ValueError("Token offsets changed")
        return ends

    return boundaries


def mentions(record, names, boundaries=None):
    found = defaultdict(list)
    for a, b, text in zip(record["start"], record["end"], record["text"], strict=True):
        if a < b:
            matches = [(d, x) for d, x in names if x and x in text]
            if not matches:
                continue
            ends = boundaries(text) if boundaries else None
            for domain, x in matches:
                if ends is None or any(
                    m.start() in ends and m.end() in ends
                    for m in re.finditer(re.escape(x), text)
                ):
                    found[domain, x].append((a, b))
    return dict(found)


def course_links(courses, cues, targets):
    """Keep the course witness. Never join an anchor in course A to a case in B."""
    routes = defaultdict(dict)
    for title, lectures, assessed in courses:
        source = defaultdict(list)
        for v in lectures:
            for key in cues.get(v, {}):
                source[key].append(v)
        for key, cases in source.items():
            if key not in targets:
                continue
            subject, goal = key
            tid = targets[key]
            for b in cases:
                for context in cues[b]:
                    domain, x = context
                    if domain != subject or x in goal or goal in x:
                        continue
                    for a in source[context]:
                        if a == b:
                            continue
                        edge = (x, a, b)
                        prior = routes[tid].get(edge)
                        if prior is None or (not prior[1] and context in assessed):
                            routes[tid][edge] = (title, context in assessed)
    return routes


def catalog(root, tasks, *, literal=False):
    boundaries = None if literal else tokenizer()
    for f, h in {**HASHES, **EXTRA}.items():
        check(root / f, h)
    targets = {
        (SUBJECTS[t["public"]["subject"]], t["goal"]): tid for tid, t in tasks.items()
    }
    potential = {v for tag, v in relation(root, "concept-video") if tag in targets}
    exercises = question_index(root)
    with (root / "relations/video_id-ccid.txt").open() as f:
        ids = dict(line.split() for line in f)
    courses = []
    library = {}
    with (root / "entities/course.json").open() as f:
        for item in map(json.loads, f):
            assets = [i["resource_id"] for i in item["resource"]]
            lectures = list(dict.fromkeys(ids[i] for i in assets if i in ids))
            if potential.isdisjoint(lectures):
                continue
            assessed = set()
            for i in assets:
                if i in exercises:
                    assessed.update(exercises[i])
            courses.append((item["name"], lectures, assessed))
            for v in lectures:
                library.setdefault(v, len(library))
    names = defaultdict(set)
    for tag, v in relation(root, "concept-video"):
        if v in library and tag[0] in SUBJECTS.values():
            names[v].add(tag)
    cues = {}
    titles = {}
    bounds = {}
    for v, rec in read_videos(root / "entities/video.json", names):
        cues[v] = mentions(rec, names[v], boundaries)
        titles[v] = rec["name"]
        if cues[v]:
            bounds[v] = [min(rec["start"]), max(rec["end"])]
    routes = course_links(courses, cues, targets)
    result = {}
    watch = defaultdict(set)
    for tid, links in sorted(routes.items()):
        domain = SUBJECTS[tasks[tid]["public"]["subject"]]
        goal = tasks[tid]["goal"]
        used = sorted({v for x, a, b in links for v in (a, b)}, key=library.get)
        pos = {v: i for i, v in enumerate(used)}
        entries = []
        intervals = defaultdict(dict)
        for (x, a, b), (title, verified) in sorted(
            links.items(), key=lambda kv: (pos[kv[0][2]], pos[kv[0][1]], kv[0][0])
        ):
            entries.append([x, pos[a], pos[b], title, verified])
            watch[a].add((domain, x))
            watch[b]
            for v, key in ((a, x), (b, x), (b, goal)):
                intervals[pos[v]][key] = cues[v][domain, key]
        result[tid] = {
            "items": [
                {"name": titles[v], "spans": intervals[i]} for i, v in enumerate(used)
            ],
            "links": entries,
        }
        for i, v in enumerate(used):
            result[tid]["items"][i].update(ccid=v, bounds=bounds[v])
    return (
        result,
        {k: v for k, v in ids.items() if v in watch},
        {v: {tag: cues[v][tag] for tag in watch[v]} for v in watch},
    )


def build(tasks, index, parts):
    catalog, ids, watch = index
    refs = defaultdict(list)
    for tid, entry in catalog.items():
        for i, item in enumerate(entry["items"]):
            refs[item["ccid"]].append(
                (tid, i, SUBJECTS[tasks[tid]["public"]["subject"]])
            )
    episodes = []
    groups = []
    n = 0
    for count, records in parts:
        n += count
        for learner in records:
            timeline = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
            for item, segments in learner:
                if item not in ids:
                    continue
                v = ids[item]
                for seg in segments:
                    lo, hi = seg["start_point"], seg["end_point"]
                    if hi <= lo:
                        continue
                    day = (
                        datetime.fromtimestamp(seg["local_start_time"], LOCAL)
                        .date()
                        .toordinal()
                    )
                    hits = {}
                    for key, spans in watch[v].items():
                        for j, (a, b) in enumerate(spans):
                            if lo <= a and b <= hi:
                                hits[key] = j
                                break
                    for tid, i, domain in refs[v]:
                        delta = timeline[tid][day][i]
                        for (d, x), j in hits.items():
                            if domain == d and x in catalog[tid]["items"][i]["spans"]:
                                delta.setdefault(x, j)
            # Private block sizes let us audit repeated use of one source row.
            if timeline:
                groups.append(len(timeline))
            for tid, by_day in sorted(timeline.items()):
                start = min(by_day)
                series = [
                    [
                        day - start,
                        [
                            [i, sorted(hits.items())]
                            for i, hits in sorted(today.items())
                        ],
                    ]
                    for day, today in sorted(by_day.items())
                ]
                episodes.append({"tid": tid, "series": series})
    return {"rows": n, "episodes": episodes, "groups": groups}


def generate(root, out, *, literal=False):
    from ..bridge.source import samples

    tasks = bank()
    index = catalog(root, tasks, literal=literal)
    save(out, "catalog", index[0])
    for split, blocks in ranges().items():
        parts = samples(
            root / "relations/user-video.json", split, index[1], blocks=blocks
        )
        save(out, split, build(tasks, index, parts))


def load(folder, name):
    with gzip.open(folder / (name + ".json.gz"), "rt") as f:
        return json.load(f)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--literal", action="store_true", help="Reproduce the original substring audit"
    )
    args = p.parse_args()
    generate(args.root, args.output, literal=args.literal)
