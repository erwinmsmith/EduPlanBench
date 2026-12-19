"""Strict same-student courses. No selection on eventual target attainment."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ..bridge.source import LOCAL, bank, check, save
from ..curriculum.qualify import restrict
from ..curriculum.source import (
    assemble,
    descriptors,
    item_index,
    lectures,
    raw_items,
    subtitle_index,
)
from ..pathway.source import PROBLEMS, catalog, digest, sample
from ..portfolio.source import ranges


def slices():
    old = descriptors()
    earlier = [*ranges().values(), *[s["video"] for s in old.values()]]
    for split in ("holdout", "replication"):
        new = json.loads(Path(__file__).with_name(split + ".json").read_text())
        for a, b, sha in new["video"]:
            if any(l <= b and a <= r for part in earlier for l, r, _ in part):
                raise ValueError("Overlapping video blocks")
            earlier.append([(a, b, sha)])
        old[split] = new
    return old


def prepare(data):
    rubric = json.loads(
        (Path(__file__).parent.parent / "curriculum/skills.json").read_text()
    )
    strict = restrict(data, rubric)
    strict["stems_by_key"] = {h: digest(t) for h, t in data["stems"].items()}
    return strict


def playbacks(seq, ids, courses):
    first = {}
    visits = defaultdict(list)
    for i, segs in seq:
        v = ids[i]
        for s in segs:
            a, b = s["start_point"], s["end_point"]
            if b <= a:
                continue
            start = s["local_start_time"]
            day = datetime.fromtimestamp(start, LOCAL).date()
            for c in courses[v]:
                first[c] = min(first.get(c, day), day)
            if s["speed"] > 0:
                visits[v].append((start, a, b, s["speed"]))
    return first, visits


def observed_cues(visits, cues, base):
    """A complete timed cue inside an actual playback segment. Not proof of attention."""
    spans = []
    for x, options in sorted(cues.items()):
        for v, windows, _ in options:
            for start, a, b, speed in visits.get(v, ()):
                for lo, hi in windows:
                    if a <= lo < hi <= b:
                        spans.append(
                            (
                                x,
                                v,
                                start - base + (lo - a) / speed,
                                start - base + (hi - a) / speed,
                            )
                        )
    return sorted(set(spans))


def records_for(records, index, aliases, observed, data):
    ids, courses = index[:2]
    groups = defaultdict(dict)
    for k, g in data["graphs"].items():
        groups[g["course"], g["subject"]][k] = g
    stats = Counter()
    tracks = []
    for row, (seq, answers) in enumerate(records):
        stats.update(rows=1, with_answers=int(bool(answers)), submitted=len(answers))
        first, visits = playbacks(seq, ids, courses)
        attempts = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for stamp, q, y in answers:
            i = int(q[3:])
            if i not in observed:
                continue
            h, title = observed[i]
            dt = datetime.fromisoformat(stamp).replace(tzinfo=LOCAL)
            for c, d, u, j, t in aliases.get(h, ()):
                if i != j and (
                    not t or t != title or c not in first or first[c] >= dt.date()
                ):
                    continue
                attempts[c, d][dt][h].append((u, y, i == j))
        base = min((t for days in attempts.values() for t in days), default=None)
        if base is None:
            continue
        for group, days in sorted(attempts.items()):
            events = []
            for dt, items in sorted(days.items()):
                delta = {}
                for h, rows in sorted(items.items()):
                    if len({(u, y) for u, y, _ in rows}) != 1:
                        stats["ambiguous"] += 1
                        continue
                    u, y, _ = rows[0]
                    delta[h] = (u, y, any(same for _, _, same in rows))
                if delta:
                    events.append(
                        (
                            (dt - base).total_seconds(),
                            (dt.date() - base.date()).days,
                            delta,
                        )
                    )
            for k, g in sorted(groups[group].items()):
                series = []
                for tick, day, items in events:
                    selected = {
                        h: [y, direct]
                        for h, (u, y, direct) in items.items()
                        if h in g["nodes"] and u == g["nodes"][h][0]
                    }
                    if selected:
                        series.append([tick, day, selected])
                if not series:
                    continue
                # Retain alternate course graphs even if observationally identical.
                # Never look at an eventual destination or future grades for inclusion.
                cues = {}
                for rank, key in g["materials"].items():
                    windows = observed_cues(
                        visits, data["materials"][key]["cues"], base.timestamp()
                    )
                    if windows:
                        cues[rank] = windows
                tracks.append({"row": row, "graph": k, "series": series, "plays": cues})
    return {"tracks": tracks, "stats": dict(stats)}


def build(out, index, lect, items, samples):
    wanted = {
        int(q[3:])
        for n, records in samples.values()
        for seq, answers in records
        for t, q, y in answers
    }
    questions, observed = item_index(lect, index[-1], items, wanted)
    data, aliases = assemble(lect, questions)
    data = prepare(data)
    save(out, "catalog", data)
    for name, (n, records) in samples.items():
        part = records_for(records, index, aliases, observed, data)
        part["stats"]["video_rows"] = n
        save(out, name, part)


def generate(root, out):
    tasks = bank()
    index = catalog(root, tasks)
    check(root / "entities/problem.json", PROBLEMS)
    samples = {k: sample(root, spec, index[0]) for k, spec in slices().items()}
    with (root / "entities/course.json").open() as f:
        lect = lectures(
            map(json.loads, f), index[0], subtitle_index(root, index[0]), tasks
        )
    build(out, index, lect, raw_items(root / "entities/problem.json"), samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    generate(args.root, args.output)
