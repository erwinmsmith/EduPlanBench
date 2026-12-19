"""Build a local, de-identified pathway bank. No network calls or model calls."""

import argparse
import bisect
import hashlib
import html
import json
import re
import unicodedata
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from ..bridge.source import LOCAL, SUBJECTS, bank, check, save
from ..portfolio.source import EXTRA, HASHES, relation, tokenizer

PROBLEMS = "49691aac699f0acd197bf48fd78bb8f4e5253aad550b30dc607c3a00c44b7977"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", html.unescape(str(text))).split())


def fingerprint(stem, options, answer):
    if not stem or not re.sub("<[^>]*>", "", normalized(stem)).strip():
        return None
    # Preserve option labels and keyed answer. They are used only for deduplication.
    opts = (
        sorted((k, normalized(v)) for k, v in options.items())
        if isinstance(options, dict)
        else normalized(options)
    )
    return digest([normalized(stem), opts, normalized(answer)])


def blocks(path, descriptors):
    with path.open("rb") as f:
        for a, b, expected in descriptors:
            f.seek(a)
            raw = f.read(b - a + 1)
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Source version mismatch {path.name}")
            yield raw


def attach_answers(path, users, *, page=262144):
    """Seek sorted submissions by key. Read the line crossing each right boundary.
    The page size affects I/O only. No raw identifiers or hit offsets are exported.
    """
    keys = sorted(users)
    pending = [(0, (path.stat().st_size - 1) // page, 0, len(keys))]
    receipts = []
    with path.open("rb") as f:
        while pending:
            low, high, left, right = pending.pop()
            if low > high or left >= right:
                continue
            j = (low + high) // 2
            pos = j * page
            f.seek(pos)
            raw = f.read(page) + f.readline().rstrip(b"\n")
            rows = [
                json.loads(line) for line in raw.split(b"\n")[int(pos > 0) :] if line
            ]
            if not rows:
                # A final partial page may contain only the tail owned by its predecessor.
                pending.extend([(low, j - 1, left, right), (j + 1, high, left, right)])
                continue
            ids = [r["user_id"] for r in rows]
            if ids != sorted(ids):
                raise ValueError("Unexpected submission ordering")
            matched = False
            for r in rows:
                if (
                    r["user_id"] in users
                    and r["submit_time"]
                    and r["is_correct"] in (0, 1)
                ):
                    users[r["user_id"]][1].append(
                        [r["submit_time"], r["problem_id"], r["is_correct"]]
                    )
                    matched = True
            if matched:
                receipts.append(
                    [pos, pos + len(raw) - 1, hashlib.sha256(raw).hexdigest()]
                )
            pending.append(
                (low, j - 1, left, bisect.bisect_right(keys, ids[0], left, right))
            )
            pending.append(
                (j + 1, high, bisect.bisect_left(keys, ids[-1], left, right), right)
            )
    return sorted(receipts)


def sample(root, spec, frame):
    # The frame is independent of any answers and outcomes.
    users = {}
    n = 0
    observed = set()
    for raw in blocks(root / "relations/user-video.json", spec["video"]):
        for line in raw.splitlines()[1:-1]:
            record = json.loads(line)
            n += 1
            if record["user_id"] in observed:
                raise ValueError("Duplicate source user")
            observed.add(record["user_id"])
            seq = [
                (v["video_id"], v["segment"])
                for v in record["seq"]
                if v["video_id"] in frame
            ]
            if seq:
                users[record["user_id"]] = (seq, [])
    receipts = attach_answers(root / "relations/user-problem.json", users)
    if digest(receipts) != spec["answer_receipt"]:
        raise ValueError("Submission lookup does not match pilot source")
    return n, [(seq, sorted(qs)) for seq, qs in users.values()]


def problem_rows(path):
    with path.open("rb") as f:
        for r in map(json.loads, f):
            yield (
                int(str(r["problem_id"]).removeprefix("Pm_")),
                r["exercise_id"],
                r.get("content"),
                r.get("option"),
                r.get("answer"),
            )


def graph_keys(tasks):
    return {
        (SUBJECTS[t["public"]["subject"]], x)
        for t in tasks.values()
        for x in t["private"]["required"]
    }


def matches(text, words, cut):
    found = [x for x in words if x in text]
    if not found:
        return set()
    ends = cut(text)
    return {
        x
        for x in found
        if any(
            m.start() in ends and m.end() in ends
            for m in re.finditer(re.escape(x), text)
        )
    }


def catalog(root, tasks):
    """Official concept-video route plus a separately named course-field expansion."""
    for path, h in {**HASHES, **EXTRA}.items():
        check(root / path, h)
    cut = tokenizer()
    targets = graph_keys(tasks)
    vocab = defaultdict(set)
    for d, x in targets:
        vocab[d].add(x)
    tags = defaultdict(lambda: defaultdict(set))
    for (domain, x), v in relation(root, "concept-video"):
        if domain in vocab and x:
            tags[v][domain].add(x)
    with (root / "relations/video_id-ccid.txt").open() as f:
        ids = dict(line.split() for line in f)
    offerings = defaultdict(list)
    exercises = defaultdict(set)
    frame = set()
    with (root / "entities/course.json").open() as f:
        for course in map(json.loads, f):
            cid = course["id"]
            items = course["resource"]
            domains = set(course["field"]) & vocab.keys()
            videos = {ids[r["resource_id"]] for r in items if r["resource_id"] in ids}
            if any(
                tags[v].get(d, set()) & words
                for v in videos
                if v in tags
                for d, words in vocab.items()
            ):
                frame.update(videos)
            for r in items:
                i = r["resource_id"]
                chapter = r["titles"][0] if r["titles"] else None
                if i in ids:
                    offerings[ids[i]].append((cid, chapter, domains))
                elif i.startswith("Ex_") and chapter:
                    exercises[i].add((cid, chapter))
    terms = defaultdict(set)
    for (domain, x), q in relation(root, "concept-problem"):
        if domain in vocab:
            terms[int(q[3:])].add((domain, x))
    # Fast prefilter only. Final membership uses full word boundaries.
    patterns = {
        d: re.compile("|".join(map(re.escape, sorted(words))))
        for d, words in vocab.items()
    }
    info = {}
    routes = defaultdict(list)
    chapters = defaultdict(list)
    with (root / "entities/video.json").open("rb") as f:
        for rec in map(json.loads, f):
            v = rec["ccid"]
            if v not in offerings:
                continue
            text = rec["text"]
            for d, words in vocab.items():
                official = tags.get(v, {}).get(d, set())
                expanded = any(d in ds for k, c, ds in offerings[v])
                if not (official & words or expanded) or not patterns[d].search(
                    " ".join(text)
                ):
                    continue
                candidates = (words if expanded else words & official) | official
                timed = defaultdict(list)
                for a, b, line in zip(rec["start"], rec["end"], text, strict=True):
                    if a < b:
                        for x in matches(line, candidates, cut):
                            timed[x].append((a, b))
                for x in sorted(words & timed.keys()):
                    if x not in official and not expanded:
                        continue
                    info[v] = {
                        "name": rec["name"],
                        "duration": round(1000 * (max(rec["end"]) - min(rec["start"]))),
                    }
                    routes[d, x].append((v, x in official, timed[x]))
                    for k, c, ds in offerings[v]:
                        if c and (x in official or d in ds):
                            chapters[k, c].append(
                                (
                                    d,
                                    x,
                                    v,
                                    x in official,
                                    sorted((official & timed.keys()) | {x}),
                                )
                            )
    kept = {i: v for i, v in ids.items() if v in frame}
    watched = defaultdict(set)
    for v in frame:
        for k, _, _ in offerings[v]:
            watched[v].add(k)
    ex = {
        i: sorted(links & chapters.keys())
        for i, links in exercises.items()
        if not links.isdisjoint(chapters)
    }
    return kept, dict(watched), info, dict(routes), dict(chapters), ex, dict(terms)


def questions(index, rows, wanted):
    """Only the static exercise catalog can propose a link. Logs only resolve item identity."""
    _, _, _, _, chapters, ex, terms = index
    cut = tokenizer()
    aliases = {}
    links = defaultdict(set)
    for i, e, body, opts, answer in rows:
        if i not in wanted and e not in ex:
            continue
        key = fingerprint(body, opts, answer)
        if not key:
            continue
        if i in wanted:
            aliases[i] = key
        if e not in ex:
            continue
        stem = re.sub("<[^>]*>", " ", normalized(body))
        # Wrong options are not evidence for the topic. Use the stem or an official tag.
        for k, c in ex[e]:
            choices = chapters[k, c]
            words = {w for d, x, v, o, ws in choices for w in ws}
            present = matches(stem, words, cut)
            for d, x, v, official, topics in choices:
                common = {
                    w for w in topics if w in present or (d, w) in terms.get(i, set())
                }
                for term in common:
                    links[key].add(
                        (
                            d,
                            x,
                            v,
                            k,
                            i,
                            x == term,
                            term,
                        )
                    )
    return aliases, dict(links)


def course_events(index, qindex, seq, answers):
    ids, courses, _, _, _, _, _ = index
    aliases, links = qindex
    by_day = defaultdict(lambda: [set(), [], []])
    for item, segments in seq:
        if item not in ids:
            continue
        v = ids[item]
        for seg in segments:
            a, b = seg["start_point"], seg["end_point"]
            if b <= a:
                continue
            day = (
                datetime.fromtimestamp(seg["local_start_time"], LOCAL)
                .date()
                .toordinal()
            )
            by_day[day][0].update(courses[v])
            by_day[day][1].append((v, a, b))
    for stamp, q, y in answers:
        i = int(q[3:])
        if aliases.get(i) not in links:
            continue
        by_day[date.fromisoformat(stamp[:10]).toordinal()][2].append((stamp, i, y))
    return by_day


def build(index, qindex, tasks, records, *, extended):
    _, _, info, routes, _, _, _ = index
    aliases, links = qindex
    resources = defaultdict(list)
    anchors = defaultdict(list)
    for (d, x), videos in routes.items():
        for v, official, spans in videos:
            if official or extended:
                resources[d, x].append(v)
                anchors[v].append((d, x, spans))
    media = {v: {**meta, "cues": {}} for v, meta in info.items()}
    for (d, x), videos in routes.items():
        for v, official, spans in videos:
            if official or extended:
                media[v]["cues"][d + "/" + x] = {"tagged": official, "spans": spans}
    target_index = defaultdict(list)
    catalogs = {}
    for tid, t in tasks.items():
        d = SUBJECTS[t["public"]["subject"]]
        catalogs[tid] = {
            x: sorted(set(resources[d, x])) for x in t["private"]["required"]
        }
        for x in catalogs[tid]:
            target_index[d, x].append(tid)
    episodes = []
    stats = defaultdict(int)
    for seq, answers in records:
        stats["source_users"] += 1
        stats["with_grades"] += int(bool(answers))
        stats["submissions"] += len(answers)
        days = course_events(index, qindex, seq, answers)
        attended = set()
        timeline = defaultdict(list)
        for day, (visits, plays, attempts) in sorted(days.items()):
            delta = defaultdict(set)
            for v, a, b in plays:
                for d, x, spans in anchors[v]:
                    if any(a <= i and j <= b for i, j in spans):
                        delta[d, x].add(v)
            grades = defaultdict(lambda: defaultdict(list))
            for stamp, i, y in sorted(attempts):
                key = aliases[i]
                supported = defaultdict(set)
                for d, x, v, cid, original, direct, tag in links[key]:
                    # Across editions, require evidence of course contact strictly BEFORE today.
                    if i != original and cid not in attended:
                        continue
                    if v not in resources[d, x]:
                        continue
                    supported[d, x].add((v, i == original, direct, tag))
                if supported:
                    stats["linked_attempts"] += 1
                    stats["direct_id"] += any(
                        o for s in supported.values() for v, o, _, tag in s
                    )
                    stats["wrong"] += int(not y)
                for node, options in supported.items():
                    grades[node][key].append((stamp, y, sorted(options)))
            attended.update(visits)
            for d, x in sorted(set(delta) | set(grades)):
                evidence = []
                for key, events in sorted(grades[d, x].items()):
                    last = events[-1][0]
                    group = [e for e in events if e[0] == last]
                    labels = {e[1] for e in group}
                    if len(labels) != 1:
                        stats["ambiguous"] += 1
                        continue
                    evidence.append(
                        [key, group[0][1], sorted({r for e in group for r in e[2]})]
                    )
                if evidence or delta[d, x]:
                    timeline[d, x].append([day, sorted(delta[d, x]), evidence])
        grouped = defaultdict(lambda: defaultdict(dict))
        for node, series in timeline.items():
            for tid in target_index[node]:
                for day, cues, grades in series:
                    grouped[tid][day][node[1]] = [cues, grades]
        start = min((d for events in grouped.values() for d in events), default=0)
        for tid, events in sorted(grouped.items()):
            episodes.append(
                {
                    "row": stats["source_users"],
                    "tid": tid,
                    "series": [[day - start, e] for day, e in sorted(events.items())],
                }
            )
    return {
        "resources": {v: m for v, m in media.items() if m["cues"]},
        "paths": catalogs,
        "episodes": episodes,
        "stats": dict(stats),
    }


def generate(root, out):
    tasks = bank()
    index = catalog(root, tasks)
    check(root / "entities/problem.json", PROBLEMS)
    manifest = json.loads(Path(__file__).with_name("ranges.json").read_text())
    cohorts = {k: sample(root, spec, index[0]) for k, spec in manifest.items()}
    wanted = {
        int(q[3:])
        for n, records in cohorts.values()
        for seq, answers in records
        for stamp, q, y in answers
    }
    qs = questions(index, problem_rows(root / "entities/problem.json"), wanted)
    for split, (n, records) in cohorts.items():
        for mode in ["official", "extended"]:
            data = build(index, qs, tasks, records, extended=mode == "extended")
            data["stats"]["video_rows"] = n
            save(out, split + "_" + mode, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.root, args.output)
