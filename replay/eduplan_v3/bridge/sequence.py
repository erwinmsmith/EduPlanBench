"""Online follow-up assignment. Future learner events are only for retrospective checks."""

from collections import Counter, defaultdict


def events(data):
    series = defaultdict(lambda: defaultdict(lambda: [set(), set()]))
    links = defaultdict(lambda: defaultdict(set))
    for goal, resources in data["library"]:
        for x in resources:
            links[goal][x].update(set(resources) - {x})
    for unit in data["workshops"]:
        t = unit["tid"]
        order = unit["order"]
        for d, entries in unit["series"]:
            for learner, seen, anchor in entries:
                row = series[t, learner][d]
                for k, bits in enumerate((seen, anchor)):
                    row[k].update(v for i, v in enumerate(order) if (1 << i) & bits)
    for (tid, _), days in series.items():
        yield tid, links[tid], sorted(days.items())


def options(links, touched, anchors, issued):
    return {
        (a, b)
        for a in anchors
        for b in links[a]
        if b not in touched and b not in issued
    }


def matching(days):
    """Maximum-cardinality matching. Day-specific edges use only the respective prefix."""
    used = {}

    def augment(day, seen):
        for v in sorted(days[day]):
            if v in seen:
                continue
            seen.add(v)
            if v not in used or augment(used[v], seen):
                used[v] = day
                return True
        return False

    return sum(augment(i, set()) for i in range(len(days)))


def individual(links, days):
    touched = set()
    anchors = set()
    cases = []
    for date, (today, cues) in days:
        touched.update(today)
        anchors.update(cues)
        cases.append(
            (
                date,
                options(links, touched, anchors, set()),
                options(links, today, cues, set()),
            )
        )
    available = [{b for a, b in full} for date, full, local in cases]
    optimum = matching(available)
    result = Counter(
        person_goal=1,
        updates=len(cases),
        opportunities=sum(bool(x) for x in available),
        multiple=int(sum(bool(x) for x in available) > 1),
        ceiling=optimum,
        only_earlier_anchor=sum(
            bool(full) and not {a for a, b in full}.intersection({a for a, b in now})
            for _, full, now in cases
        ),
    )
    result["choice_sensitive"] = 0
    for i, candidates in enumerate(available):
        if len(candidates) > 1 and i + 1 < len(cases):
            totals = {
                matching([x - {v} for x in available[i + 1 :]]) for v in candidates
            }
            if len(totals) > 1:
                result["choice_sensitive"] += 1
    first = None
    result["on_path_sensitive"] = 0
    for method in ("frozen", "latest", "priority", "flexibility"):
        issued = set()
        result[method] = 0
        for index, (_, full, local) in enumerate(cases):
            viable = {(a, b) for a, b in full if b not in issued}
            if method == "priority" and len(viable) > 1:
                possible = {
                    matching([x - issued - {b} for x in available[index + 1 :]])
                    for _, b in viable
                }
                result["on_path_sensitive"] += int(len(possible) > 1)
            view = local if method == "latest" else full
            choices = sorted((a, b) for a, b in view if b not in issued)
            if method == "frozen":
                if first is None and choices:
                    first = choices
                choices = [p for p in first or [] if p in viable]
            elif method == "flexibility":
                # Save material which can be paired with more source videos.
                choices.sort(key=lambda p: len(links[p[1]]))
            if not choices:
                continue
            pair = choices[0]
            if pair not in viable:
                result[method + "_invalid"] += 1
                continue
            issued.add(pair[1])
            result[method] += 1
        if result[method] > optimum:
            raise ValueError("Matching bound violated")
    return result


def run(data):
    counts = Counter()
    for tid, links, days in events(data):
        counts.update(individual(links, days))
    return dict(counts)
