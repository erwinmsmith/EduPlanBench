"""Observed playback and subsequent performance. No causal imputation."""

from collections import defaultdict
from datetime import datetime, time

from ..bridge.source import LOCAL, save
from ..longitudinal.core import timeline
from ..offering.source import registrations, waves
from ..pathway.source import digest
from ..portfolio.source import load
from ..transfer.integrated import integrate
from ..transfer.source import observed_cues


def lookup(catalog):
    result = {}
    for g in catalog["graphs"].values():
        if g["panel"] == "course":
            k = digest((g["course"], g["subject"]))
            key = g["materials"][str(g["end"])]
            result[k, g["end"]] = g["course"], catalog["materials"][key]["cues"]
    return result


def align(folder, catalog, ids, samples, profiles):
    materials = lookup(catalog)
    for k, seqs in samples.items():
        part = load(folder, k)
        # Stored keys are local stream positions. No absolute times or learner IDs.
        records = {}
        for arm in ("streams", "direct_streams"):
            records[arm] = []
            for track in part[arm]:
                g = track["graph"]
                row = track["row"]
                ranks = {r for course, r in materials if course == g}
                marks = []
                if ranks:
                    registered = registrations(profiles[k].get(row))
                    visits = defaultdict(list)
                    for vid, segments in seqs[row]:
                        for s in segments:
                            a, b = s["start_point"], s["end_point"]
                            if a < b and s["speed"] > 0:
                                visits[ids[vid]].append(
                                    (s["local_start_time"], a, b, s["speed"])
                                )
                    for r in sorted(ranks):
                        c, cues = materials[g, r]
                        base = datetime.combine(
                            registered[c].date(), time.min, tzinfo=LOCAL
                        ).timestamp()
                        marks.extend([r, *v] for v in observed_cues(visits, cues, base))
                records[arm].append(marks)
        save(folder, k + "_playback", records)


def between(events, book, i, topics, start, end):
    return any(
        start < a < b < end
        and r == book.rank[i]
        and x in topics
        and v in book.media[i][x]
        for r, x, v, a, b in events
    )


def transitions(course, book, work, stream, events):
    """First later linked assignment per earlier error. Ties form one outcome."""
    batches = waves(work)
    for n, b in enumerate(stream):
        for i, h in b.marks:
            if h:
                continue
            for mode in ("topic", "operation"):
                for m in range(n + 1, len(stream)):
                    current = []
                    topics = set()
                    for j, y in stream[m].marks:
                        if (
                            book.family[i] == book.family[j]
                            or book.rank[i] > book.rank[j]
                        ):
                            continue
                        if mode == "operation":
                            xs = {r.topic for r, js in book.tests[i].items() if j in js}
                        else:
                            xs = book.media[i].keys() & book.media[j].keys()
                        if xs:
                            topics.update(xs)
                            current.append((j, y))
                    if current:
                        key = (course, i, tuple(j for j, _ in current))
                        outcome = sum(y for j, y in current) / len(current)
                        seen = between(
                            events,
                            book,
                            i,
                            topics,
                            batches[n]["end"],
                            batches[m]["start"],
                        )
                        yield mode, key, seen, outcome
                        yield mode + "_past", (key, stream[: n + 1]), seen, outcome
                        break


def estimate(rows):
    """Descriptive standardized difference and sharp no-assumption exposure bounds."""
    matched = defaultdict(lambda: [[], []])
    for key, seen, y in rows:
        matched[key][int(seen)].append(y)
    usable = [(a, b) for a, b in matched.values() if a and b]
    n = sum(len(a) + len(b) for a, b in usable)
    out = {
        "errors_with_followup": len(rows),
        "played": sum(int(t) for k, t, y in rows),
        "strata": len(matched),
        "overlap_strata": len(usable),
        "overlap": n,
        "overlap_played": sum(len(b) for a, b in usable),
    }
    if n:
        # Same target distribution for the two observed rates.
        means = [
            sum((len(g[0]) + len(g[1])) * sum(g[j]) / len(g[j]) for g in usable) / n
            for j in (0, 1)
        ]
        lower = sum(sum(b) - len(b) - sum(a) for a, b in usable) / n
        out.update(
            no_logged_cue=means[0],
            logged_cue=means[1],
            difference=means[1] - means[0],
            exposure_lower=lower,
            exposure_upper=lower + 1,
        )
    return out


def summarize(folder, catalog, parts, arm):
    library, _ = integrate(catalog)
    slots = {g: dict(v) for g, v in load(folder, "slots").items()}
    groups = defaultdict(list)
    for k in parts:
        data = load(folder, k)[arm]
        plays = load(folder, k + "_playback")[arm]
        for t, events in zip(data, plays, strict=True):
            g = t["graph"]
            if g not in slots:
                continue
            b = library[g]
            stream = timeline(b, slots[g], t["work"])
            for mode, key, seen, y in transitions(g, b, t["work"], stream, events):
                groups[mode].append((key, seen, y))
    return {
        x: estimate(groups[x])
        for x in ("topic", "operation", "topic_past", "operation_past")
    }
