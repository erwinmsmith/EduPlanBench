"""Material-only graph construction followed by a separate private log join."""

import argparse
import json
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from ..bridge.source import LOCAL, SUBJECTS, bank, check, save
from ..pathway.source import (
    PROBLEMS,
    catalog,
    digest,
    fingerprint,
    matches,
    normalized,
    sample,
)
from ..portfolio.source import ranges, relation, tokenizer


def descriptors():
    here = Path(__file__).parent
    old = json.loads((here.parent / "pathway/ranges.json").read_text())
    fresh = json.loads((here / "fresh.json").read_text())
    earlier = [*ranges().values(), old["validation"]["video"]]
    if any(
        a <= r and b >= l
        for a, b, h in fresh["video"]
        for part in earlier
        for l, r, _ in part
    ):
        raise ValueError("Overlapping video ranges")
    return {**old, "fresh": fresh}


def headings(label):
    """Use whole heading fields/components, never arbitrary substrings of titles."""
    label = normalized(label)
    label = re.sub(
        r"^(?:第[一二三四五六七八九十百零\d]+[讲章节课周]|\([a-zA-Z0-9]+\)|\d+(?:\.\d+)*[.、]?)\s*",
        "",
        label,
    )
    label = re.sub(r"\([上下中]\)$", "", label).strip()
    return {label, *re.split(r"[、:，,／/与和\s]+", label)} - {""}


def subtitle_index(root, ids):
    domain_tags = defaultdict(lambda: defaultdict(set))
    vids = set(ids.values())
    for (d, x), v in relation(root, "concept-video"):
        if d in SUBJECTS.values() and v in vids and x:
            domain_tags[v][d].add(x)
    cut = tokenizer()
    out = {}
    with (root / "entities/video.json").open("rb") as f:
        for rec in map(json.loads, f):
            v = rec["ccid"]
            if v not in domain_tags:
                continue
            words = set().union(*domain_tags[v].values())
            cues = defaultdict(list)
            for a, b, line in zip(rec["start"], rec["end"], rec["text"], strict=True):
                if a < b:
                    for x in matches(line, words, cut):
                        cues[x].append([a, b])
            for d, terms in domain_tags[v].items():
                out[d, v] = {x: spans for x, spans in cues.items() if x in terms}
    return out


def lectures(courses, ids, timed, tasks):
    targets = {
        (SUBJECTS[t["public"]["subject"]], t["goal"]): tid for tid, t in tasks.items()
    }
    media = defaultdict(lambda: defaultdict(list))
    exercises = defaultdict(set)
    names = {}
    for course in courses:
        k = course["id"]
        chapters = {}
        entries = []
        subjects = defaultdict(set)
        for r in course["resource"]:
            titles = r["titles"]
            if not titles or not titles[0]:
                continue
            ch = titles[0]
            rank = chapters.setdefault(ch, len(chapters))
            u = k, rank
            names[u] = (course["name"], ch)
            key = r["resource_id"]
            if key.startswith("Ex_"):
                exercises[key].add(u)
            if key not in ids:
                continue
            v = ids[key]
            parts = set().union(*(headings(s) for s in titles if s))
            for d in SUBJECTS.values():
                tags = timed.get((d, v), {})
                subjects[d].update(parts & tags.keys())
                entries.append((u, v, d, tags, titles))
        for u, v, d, tags, titles in entries:
            for x, spans in tags.items():
                if x in subjects[d] or (d, x) in targets:
                    media[u, d][x].append([v, spans, titles])
    return targets, media, exercises, names


def raw_items(path):
    with path.open("rb") as f:
        for r in map(json.loads, f):
            yield (
                int(str(r["problem_id"]).removeprefix("Pm_")),
                r["exercise_id"],
                r.get("title"),
                r.get("content"),
                r.get("option"),
                r.get("answer"),
            )


def item_index(lect, terms, rows, wanted, *, stem_only=False):
    """wanted only bounds storage of alias IDs. It cannot select a canonical item."""
    _, media, exercises, _ = lect
    units = {u for u, d in media}
    ex = {e: sorted(s & units) for e, s in exercises.items() if not s.isdisjoint(units)}
    cut = tokenizer()
    observed = {}
    questions = defaultdict(dict)
    for i, e, title, body, options, key in rows:
        if i not in wanted and e not in ex:
            continue
        h = fingerprint(body, options, key)
        if not h:
            continue
        title = normalized(title or "")
        if i in wanted:
            observed[i] = h, title
        if e not in ex:
            continue
        stem = re.sub("<[^>]*>", " ", normalized(body))
        for u in ex[e]:
            for d in SUBJECTS.values():
                topics = media.get((u, d), {})
                if not topics:
                    continue
                found = matches(stem, topics, cut)
                tagged = {x for dom, x in terms.get(i, ()) if dom == d and x in topics}
                if stem_only:
                    tagged = set()
                if not found and not tagged:
                    continue
                item = questions[u, d].setdefault(
                    h, {"ids": [], "topics": set(), "stem": stem}
                )
                item["ids"].append((i, title))
                item["topics"].update(found | tagged)
    return questions, observed


def closure(units, end, focus):
    """Backward reachability through earlier and same-chapter shared assessed topics."""
    reached = set(focus)
    pool = {h: u for u, block in units.items() if u <= end for h in block}
    # One exercise cannot become its own prerequisite by being copied to another unit.
    if len(pool) != sum(len(b) for u, b in units.items() if u <= end):
        raise ValueError("ambiguous item placement")
    for rank in sorted((u for u in units if u <= end), reverse=True):
        block = units[rank]
        while True:
            terms = set().union(
                *(units[pool[h]][h] for h in reached if pool[h] >= rank)
            )
            add = {h for h, xs in block.items() if terms.intersection(xs)} - reached
            if not add:
                break
            reached.update(add)
    return {h: [pool[h], sorted(units[pool[h]][h])] for h in sorted(reached)}


def assemble(lect, questions):
    targets, media, _, names = lect
    goals = {tid: x for (d, x), tid in targets.items()}
    by_course = defaultdict(lambda: defaultdict(dict))
    aliases = defaultdict(list)
    materials, stems = {}, {}
    for ((c, u), d), block in questions.items():
        for h, item in block.items():
            by_course[c, d][u][h] = item["topics"]
            stems[h] = item["stem"]
            for i, title in item["ids"]:
                aliases[h].append((c, d, u, i, title))
    graphs = {}
    ambiguous = 0
    for (c, d), units in sorted(by_course.items()):
        seen = defaultdict(set)
        for u, b in units.items():
            for h in b:
                seen[h].add(u)
        # A content-identical test placed in multiple chapters cannot identify a stage.
        ambiguous += sum(len(us) > 1 for us in seen.values())
        kept = {
            u: {h: xs for h, xs in block.items() if len(seen[h]) == 1}
            for u, block in units.items()
        }
        for u, block in sorted(kept.items()):
            if not block:
                continue
            k = digest([c, d, u])
            local = {x for xs in block.values() for x in xs}
            materials[k] = {
                "course": names[c, u][0],
                "chapter": names[c, u][1],
                "cues": {x: media[(c, u), d][x] for x in sorted(local)},
            }
            panels = {"course": set(block)}
            for x in sorted(local):
                if (d, x) in targets:
                    panels[targets[d, x]] = {h for h, xs in block.items() if x in xs}
            for panel, focus in panels.items():
                nodes = closure(kept, u, focus)
                # Include all upstream members, but require the actual destination at replay.
                ident = digest([c, d, u, panel])
                graphs[ident] = {
                    "course": c,
                    "subject": d,
                    "end": u,
                    "panel": panel,
                    "goal": goals.get(panel),
                    "materials": {
                        str(i): digest([c, d, i])
                        for i in sorted({i for i, xs in nodes.values()})
                    },
                    "nodes": nodes,
                    "focus": sorted(focus),
                    "order": sorted(
                        nodes,
                        key=lambda h: (
                            nodes[h][0],
                            min(
                                i
                                for i, title in questions[(c, nodes[h][0]), d][h]["ids"]
                            ),
                            h,
                        ),
                    ),
                }
    return {
        "graphs": graphs,
        "materials": materials,
        "stems": stems,
        "ambiguous": ambiguous,
    }, aliases


def join(records, index, aliases, observed, graphs, *, submission=False):
    ids, courses = index[:2]
    relevant = defaultdict(list)
    for k, g in graphs.items():
        for h, (u, xs) in g["nodes"].items():
            relevant[g["course"], g["subject"], u, h].append(k)
    episodes = []
    stats = defaultdict(int)
    for row, (seq, answers) in enumerate(records):
        stats["users"] += 1
        stats["with_answers"] += bool(answers)
        stats["submissions"] += len(answers)
        first = {}
        for i, segs in seq:
            for s in segs:
                if s["end_point"] <= s["start_point"]:
                    continue
                day = (
                    datetime.fromtimestamp(s["local_start_time"], LOCAL)
                    .date()
                    .toordinal()
                )
                for c in courses[ids[i]]:
                    first[c] = min(day, first.get(c, day))
        work = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for stamp, problem, y in answers:
            i = int(problem[3:])
            if i not in observed:
                continue
            h, title = observed[i]
            day = date.fromisoformat(stamp[:10]).toordinal()
            links = {}
            for c, d, u, orig, t in aliases.get(h, ()):
                if i != orig and (
                    not title or title != t or c not in first or first[c] >= day
                ):
                    continue
                for k in relevant[c, d, u, h]:
                    links[k] = links.get(k, False) or i == orig
            tick = day
            if submission:
                dt = datetime.fromisoformat(stamp)
                tick = (
                    ((day * 24 + dt.hour) * 60 + dt.minute) * 60 + dt.second
                ) * 1000000 + dt.microsecond
            for k, direct in links.items():
                work[k][tick][h].append((stamp, y, direct))
        base = min((a for days in work.values() for a in days), default=0)
        unique = set()
        for k, days in sorted(work.items()):
            g = graphs[k]
            series = []
            for day, items in sorted(days.items()):
                delta = {}
                for h, events in sorted(items.items()):
                    last = max(t for t, y, o in events)
                    final = [(y, o) for t, y, o in events if t == last]
                    if len({y for y, o in final}) == 1:
                        delta[h] = [final[0][0], any(o for y, o in final)]
                    else:
                        stats["conflicts_by_graph"] += 1
                if delta:
                    series.append([day - base, delta])
            if not any(set(g["focus"]) & delta.keys() for a, delta in series):
                continue
            # Collapse aliases of the same course task with identical visible case graphs.
            active = sorted({h for a, delta in series for h in delta})
            ranks = sorted({g["nodes"][h][0] for h in active})
            sig = digest(
                [
                    g["panel"],
                    g["subject"],
                    sorted(set(g["focus"]) & set(active)),
                    [
                        [h, ranks.index(g["nodes"][h][0]), g["nodes"][h][1]]
                        for h in active
                    ],
                    [[a, {h: v[0] for h, v in delta.items()}] for a, delta in series],
                ]
            )
            if sig in unique:
                stats["edition_duplicates"] += 1
                continue
            unique.add(sig)
            episodes.append({"row": row, "graph": k, "series": series})
    return {"episodes": episodes, "stats": dict(stats)}


def generate(root, out, *, stem_only=False):
    tasks = bank()
    index = catalog(root, tasks)
    check(root / "entities/problem.json", PROBLEMS)
    samples = {k: sample(root, spec, index[0]) for k, spec in descriptors().items()}
    wanted = {
        int(q[3:])
        for n, records in samples.values()
        for seq, gs in records
        for t, q, y in gs
    }
    with (root / "entities/course.json").open() as f:
        lect = lectures(
            map(json.loads, f), index[0], subtitle_index(root, index[0]), tasks
        )
    items, refs = item_index(
        lect,
        index[-1],
        raw_items(root / "entities/problem.json"),
        wanted,
        stem_only=stem_only,
    )
    catalog_data, aliases = assemble(lect, items)
    save(out, "catalog", catalog_data)
    for split, (n, records) in samples.items():
        data = join(records, index, aliases, refs, catalog_data["graphs"])
        data["stats"]["video_rows"] = n
        save(out, split, data)
        save(
            out,
            split + "_stream",
            join(
                records, index, aliases, refs, catalog_data["graphs"], submission=True
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--stem-only", action="store_true")
    args = p.parse_args()
    generate(args.root, args.output, stem_only=args.stem_only)
