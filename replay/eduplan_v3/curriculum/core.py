"""Plan from visible assignments only. No student response model."""

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import chain


class Graph:
    def __init__(self, spec, materials):
        self.spec = spec
        self.nodes = spec["nodes"]
        self.focus = set(spec["focus"])
        self.cues = {}
        if not self.focus or not self.focus <= self.nodes.keys():
            raise ValueError("Invalid destination")
        self.application = {
            h: ({spec["goal"]} if spec.get("goal") else set(self.nodes[h][1]))
            for h in self.focus
        }
        if any(
            not terms <= set(self.nodes[h][1]) for h, terms in self.application.items()
        ):
            raise ValueError("Missing goal concept")
        by_topic = defaultdict(set)
        self.links = {}
        self.skills = spec.get("skills")
        self.operations = {}
        for h, (u, xs) in self.nodes.items():
            media = materials[spec["materials"][str(u)]]["cues"]
            self.cues[h] = {
                x: {v for v, spans, _ in media[x] if any(a < b for a, b in spans)}
                for x in xs
            }
            if not xs or not all(self.cues[h].values()):
                raise ValueError("Missing teaching material")
            for x in xs:
                by_topic[x].add(h)
        for h, (u, xs) in self.nodes.items():
            self.links[h] = {
                p: sorted(set(xs) & set(self.nodes[p][1]))
                for x in xs
                for p in by_topic[x]
                if p != h and self.nodes[p][0] <= u
            }
            if self.skills is not None:
                self.operations[h] = {
                    p: sorted(set(self.skills.get(h, ())) & set(self.skills.get(p, ())))
                    for p in self.links[h]
                }
                self.links[h] = {
                    p: xs for p, xs in self.links[h].items() if self.operations[h][p]
                }
        self.order = tuple(
            spec.get("order", sorted(self.nodes, key=lambda h: (self.nodes[h][0], h)))
        )
        if sorted(self.order) != sorted(self.nodes):
            raise ValueError("Invalid course order")

    def active(self, grades):
        """Remove branches whose only connection uses an unobserved exercise."""
        live = set(grades) & self.focus
        stack = list(live)
        while stack:
            p = stack.pop()
            new = (self.links[p].keys() & grades.keys()) - live
            stack.extend(new)
            live.update(new)
        return {h: grades[h] for h in sorted(live)}


@dataclass(frozen=True)
class Step:
    case: str
    mode: str
    topic: str
    video: str
    parent: str | None = None
    application: tuple[tuple[str, str], ...] = ()
    operation: str | None = None


def components(nodes, links):
    """Connected components among peers. Input is restricted to one chapter."""
    remain = set(nodes)
    while remain:
        first = min(remain)
        todo = [first]
        group = {first}
        remain.remove(first)
        while todo:
            h = todo.pop()
            new = links[h].keys() & remain
            remain -= new
            group.update(new)
            todo.extend(new)
        yield group


class Review:
    """One cumulative draft. Ties are for reproducibility only."""

    def __init__(self, graph, grades):
        self.graph = graph
        self.grades = dict(grades)
        if not self.grades.keys() <= graph.nodes.keys() or any(
            y not in (0, 1) for y in grades.values()
        ):
            raise ValueError("Invalid observation")
        self.correct = {h for h, y in grades.items() if y}
        self.errors = grades.keys() - self.correct
        self.parents = {h: graph.links[h].keys() & grades.keys() for h in self.errors}
        children = defaultdict(set)
        for h, ps in self.parents.items():
            for p in ps:
                children[p].add(h)
        self.dist = {p: 0 for p in self.correct}
        queue = deque(sorted(self.correct))
        while queue:
            p = queue.popleft()
            for h in sorted(children[p]):
                if h not in self.dist:
                    self.dist[h] = self.dist[p] + 1
                    queue.append(h)
        self.warm = self.errors & self.dist.keys()
        self.cold = self.errors - self.warm
        self.sources = []
        for u in sorted({graph.nodes[h][0] for h in self.cold}):
            peers = {h for h in self.cold if graph.nodes[h][0] == u}
            for group in components(peers, graph.links):
                if not any(self.parents[h] - group for h in group):
                    self.sources.append(group)

    def constraints(self, *, shortest=False, recall_first=False):
        """Each warm error needs ANY earlier worked neighbour with a successful root."""
        result = {}
        for h in self.warm:
            choices = self.parents[h] & self.dist.keys()
            if shortest:
                choices = {p for p in choices if self.dist[p] + 1 == self.dist[h]}
            if recall_first and choices & self.correct:
                continue
            result[h] = frozenset(choices)
        return result

    def action(self, h, parent=None):
        links = self.graph.links[h]
        xs = links[parent] if parent is not None else sorted(self.graph.cues[h])
        x = xs[0]
        mode = (
            "recall"
            if h in self.correct
            else ("transfer" if parent is not None else "introduce")
        )
        application = tuple(
            (t, min(self.graph.cues[h][t]))
            for t in sorted(self.graph.application.get(h, ()))
        )
        op = (
            self.graph.operations[h][parent][0]
            if self.graph.skills is not None and parent is not None
            else None
        )
        return Step(h, mode, x, min(self.graph.cues[h][x]), parent, application, op)

    def plan(self):
        """Shortest positive-rooted chains and one introduction per source cold component."""
        done = set()
        steps = []

        def give(h, p=None):
            steps.append(self.action(h, p))
            done.add(h)

        for h in sorted(self.warm, key=lambda h: (self.dist[h], h)):
            p = min(p for p in self.parents[h] if self.dist.get(p) == self.dist[h] - 1)
            if p not in done:
                give(p)
            give(h, p)
        for group in self.sources:
            give(min(group))
        while missing := self.errors - done:
            choices = {h for h in missing if self.parents[h] & done}
            if not choices:
                raise RuntimeError("Unreachable cold component")
            for h in sorted(choices):
                give(h, min(self.parents[h] & done))
        for h in sorted((self.correct & self.graph.focus) - done):
            give(h)
        return steps

    def verify(self, steps):
        """Accept any evidence-supported route. A fallback lecture is always legal."""
        depth = {}
        starts = 0
        for s in steps:
            h = s.case
            if (
                h in depth
                or h not in self.grades
                or s.video not in self.graph.cues[h].get(s.topic, set())
            ):
                raise ValueError("Off-graph, repeated, unobserved or unsupported case")
            targets = self.graph.application.get(h, set())
            if (
                {t for t, v in s.application} != targets
                or len(s.application) != len(targets)
                or any(
                    v not in self.graph.cues[h].get(t, set()) for t, v in s.application
                )
            ):
                raise ValueError("Missing or unsupported destination material")
            if self.graph.skills is not None and s.parent is not None:
                if s.operation not in self.graph.operations[h].get(s.parent, ()):
                    raise ValueError("Unsupported operation transfer")
            elif s.operation is not None:
                raise ValueError("Unexpected operation")
            if s.mode == "recall" and h in self.correct and s.parent is None:
                depth[h] = 0
            elif s.mode == "introduce" and h in self.errors and s.parent is None:
                depth[h] = None
                starts += 1
            elif (
                s.mode == "transfer"
                and h in self.errors
                and s.parent in depth
                and s.topic in self.graph.links[h].get(s.parent, ())
            ):
                d = depth[s.parent]
                depth[h] = None if d is None else d + 1
            else:
                raise ValueError("Unwitnessed teaching step")
        if not (self.correct & self.graph.focus) <= depth.keys():
            raise ValueError("Missing destination retrieval")
        if not self.errors <= depth.keys():
            raise ValueError("Missing correction")
        return {
            "starts": starts,
            "grounded": sum(depth[h] is not None for h in self.errors),
            "shortest": sum(depth[h] == self.dist[h] for h in self.warm),
            "recalls": len(depth) - len(self.errors),
        }

    def fixed(self, order):
        """First opportunity per case. May use any available parent, regardless of order."""
        seen = {}
        steps = []
        for h in order:
            if h not in self.grades or h in seen:
                continue
            if h in self.correct:
                seen[h] = 0
                steps.append(self.action(h))
                continue
            available = self.parents[h] & seen.keys()
            good = {p for p in available if seen[p] is not None}
            if good:
                p = min(good, key=lambda p: (seen[p], p))
                seen[h] = seen[p] + 1
            else:
                p = min(available, default=None)
                seen[h] = None
            steps.append(self.action(h, p))
        return self.verify(steps)

    def sweeps(self, order):
        """Earliest possible positive-rooted coverage under arbitrary deletion and repeats."""
        reached = set()
        counts = []
        while True:
            before = len(reached)
            for h in order:
                if h in self.correct or (h in self.warm and reached & self.parents[h]):
                    reached.add(h)
            counts.append(len(reached & self.warm))
            if self.warm <= reached:
                return counts
            if len(reached) == before:
                raise ValueError("Incomplete inventory")


class Classroom:
    """The caller gives an agent only the public Graph and a copy of each new delta."""

    def __init__(self, graph):
        self.graph = graph
        self._day = None
        self._record = {}
        self.draft = None

    def reveal(self, day, delta):
        if (self._day is not None and day <= self._day) or not delta:
            raise ValueError("Expected a new dated batch")
        if not delta.keys() <= self.graph.nodes.keys() or any(
            y not in (0, 1) for y in delta.values()
        ):
            raise ValueError("Invalid feedback")
        self._day = day
        self._record.update(delta)
        self.draft = None
        return dict(delta)

    def submit(self, steps):
        review = Review(self.graph, self.graph.active(self._record))
        if not review.grades:
            raise ValueError("No observed destination yet")
        proposed = tuple(steps)
        result = review.verify(proposed)
        self.draft = proposed
        return result


def common_order(rules):
    """Exact feasibility of one fixed list for all positive-rooted explanations.
    Every clause (case, options) requires some option earlier than case.
    Earlier placements can only satisfy more clauses. A blocked remainder proves
    impossibility, even with free choice among all parents and hindsight.
    """
    needs = defaultdict(set)
    nodes = set()
    for h, ps in chain.from_iterable(r.items() for r in rules):
        needs[h].add(ps)
        nodes.update(ps)
        nodes.add(h)
    order = []
    done = set()
    while nodes:
        ready = {h for h in nodes if all(done & ps for ps in needs[h])}
        if not ready:
            return order, {
                h: sorted(
                    min(
                        (ps for ps in needs[h] if ps <= nodes),
                        key=lambda p: (len(p), sorted(p)),
                    )
                )
                for h in sorted(nodes)
            }
        done.update(ready)
        nodes -= ready
        order.extend(sorted(ready))
    return order, {}
