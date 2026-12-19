"""One online portfolio per learner and original T1 goal. No future-aware policy."""

from collections import Counter, defaultdict

from .. import engine
from ..bridge.core import scaffold


class Materials:
    """Static links are independent of a learner's eventual viewing history."""

    def __init__(self, catalog, variant):
        if variant not in ("assessed", "tagged"):
            raise ValueError(variant)
        self.items = catalog["items"]
        self.sources = defaultdict(dict)
        self.cases = set()
        destinations = defaultdict(set)
        for x, a, b, course, verified in catalog["links"]:
            if variant == "assessed" and not verified:
                continue
            if a == b or self.items[a]["ccid"] == self.items[b]["ccid"]:
                raise ValueError("Repeated content")
            self.sources[x, a][b] = course
            self.cases.add(b)
            destinations[x].add(b)
        self.active = self.cases | {a for x, a in self.sources}
        self.topic_degree = {x: len(v) for x, v in destinations.items()}
        self.case_degree = Counter(b for v in destinations.values() for b in v)

    def observe(self, rows):
        # Preserve the actual span index for the teacher's reference.
        return {
            a: {x: j for x, j in hits if (x, a) in self.sources}
            for a, hits in rows
            if a in self.active
        }

    def choices(self, memo, issued=frozenset()):
        # A topic/case can have several valid recall witnesses.
        return {
            (x, a, b)
            for a, topics in memo.items()
            for x in topics
            for b in self.sources[x, a]
            if b not in memo and b not in issued
        }

    def describe(self, proposal, memo, goal):
        x, a, b = proposal
        first, second = self.items[a], self.items[b]
        return {
            "topic": x,
            "course": self.sources[x, a][b],
            "recall": first["name"],
            "played_cue": first["spans"][x][memo[a][x]],
            "case": second["name"],
            "case_topic": second["spans"][x][0],
            "case_goal": second["spans"][goal][0],
        }


def remember(past, delta):
    result = dict(past)
    for a, cues in delta.items():
        result[a] = {**past.get(a, {}), **cues}
    return result


def edges(choices):
    return {(x, b) for x, a, b in choices}


def maximum(pairs):
    """Deterministic augmenting paths. Also works for (date,topic) left vertices."""
    graph = defaultdict(list)
    for x, b in sorted(pairs):
        graph[x].append(b)
    owner = {}

    def augment(x, seen):
        for b in graph[x]:
            if b in seen:
                continue
            seen.add(b)
            if b not in owner or augment(owner[b], seen):
                owner[b] = x
                return True
        return False

    for x in sorted(graph, key=lambda z: (len(graph[z]), z)):
        augment(x, set())
    return {(x, b) for b, x in owner.items()}


def complete(choices, previous=()):
    """Keep every surviving previous assignment, then optimize the remainder."""
    kept = set(previous) & choices
    locked_x = {x for x, a, b in kept}
    locked_b = {b for x, a, b in kept}
    witness = {}
    for x, a, b in choices:
        if x not in locked_x and b not in locked_b:
            witness[x, b] = min(a, witness.get((x, b), a))
    return kept | {(x, witness[x, b], b) for x, b in maximum(witness)}


def greedy(choices, library, method):
    if method == "syllabus":

        def key(t):
            x, a, b = t
            return b, a, x
    elif method == "scarcity":

        def key(t):
            x, a, b = t
            return library.topic_degree[x], library.case_degree[b], x, b, a
    elif method == "current_degree":
        available = edges(choices)
        dx = Counter(x for x, b in available)
        db = Counter(b for x, b in available)

        def key(t):
            x, a, b = t
            return dx[x], db[b], x, b, a
    else:
        raise ValueError(method)
    plan = set()
    seen = set()
    used = set()
    for x, a, b in sorted(choices, key=key):
        if x not in seen and b not in used:
            plan.add((x, a, b))
            seen.add(x)
            used.add(b)
    return plan


def check_plan(proposals, valid):
    """Reject duplicate topics, duplicate cases, and unverifiable recall claims."""
    claimed = set()
    used = set()
    hits = set()
    errors = 0
    for item in proposals:
        if (
            not isinstance(item, (list, tuple))
            or len(item) != 3
            or type(item[0]) is not str
            or any(type(i) is not int for i in item[1:])
        ):
            errors += 1
            continue
        x, a, b = item
        if x in claimed or b in used or (x, a, b) not in valid:
            errors += 1
            continue
        hits.add((x, a, b))
        claimed.add(x)
        used.add(b)
    return hits, errors


class Portfolio:
    """Evaluator-side ledger. A draft can be edited. Delivery consumes novelty only."""

    def __init__(self, task, library):
        self.graph = scaffold(task)
        self.state = engine.launch(self.graph, len(self.graph["catalog"]))
        self.library = library
        self.memo = {}
        self.date = None
        self.draft = set()
        self.issued = set()
        self.closed = False

    def prepare(self, i):
        if self.is_goal(i):
            return "requires_portfolio"
        return engine.apply(self.graph, self.state, i)

    def is_goal(self, i):
        return (
            type(i) is int
            and 0 <= i < len(self.graph["catalog"])
            and self.graph["catalog"][i]["lesson"] == self.graph["goal"]
        )

    def reveal(self, date, delta):
        if not delta or self.date is not None and date <= self.date:
            raise ValueError("Expected a new observation date")
        for a, hits in delta.items():
            if type(a) is not int or a not in self.library.active:
                raise ValueError("Unknown lecture")
            for x, j in hits.items():
                if (
                    (x, a) not in self.library.sources
                    or type(j) is not int
                    or not 0 <= j < len(self.library.items[a]["spans"][x])
                ):
                    raise ValueError("Unknown cue")
        self.memo = remember(self.memo, delta)
        self.date = date
        self.closed = False
        self.draft &= self.options()
        # Preserve all prerequisites. Each day's portfolio needs its own submission.
        goal = self.graph["goal"]
        if goal in self.state["evidence"]:
            del self.state["evidence"][goal]
            self.state["accepted"] = [
                i for i in self.state["accepted"] if not self.is_goal(i)
            ]
            self.state["progress"] = len(self.state["evidence"]) / len(
                self.graph["private"]["required"]
            )
            self.state["latest_success"] = False
            self.state["feedback"] = "New portfolio review"
        return remember({}, delta)

    def options(self):
        return self.library.choices(self.memo, self.issued)

    def submit(self, i, proposals, *, deliver=False):
        if not self.is_goal(i) or self.date is None or self.closed:
            return "invalid"
        legal = self.options()
        if not legal:
            return "unsupported"
        if not isinstance(proposals, (list, tuple, set, frozenset)):
            return "invalid"
        plan, errors = check_plan(proposals, legal)
        if errors or not plan:
            return "invalid"
        return self._accept(i, plan, deliver)

    def submit_lesson(self, i, clips, claims, *, deliver=False, whole=False):
        from .edit import verify

        if not self.is_goal(i) or self.date is None or self.closed:
            return "invalid"
        legal = self.options()
        if not legal:
            return "unsupported"
        if not verify(
            self.library, self.graph["goal"], legal, clips, claims, whole=whole
        ):
            return "invalid"
        plan = {tuple(c) for c in claims}
        status = self._accept(i, plan, deliver)
        if deliver and status in ("progress", "retained"):
            self.issued.update(b for b, lo, hi in clips)
        return status

    def _accept(self, i, plan, deliver):
        status = "retained"
        if self.graph["goal"] not in self.state["evidence"]:
            status = engine.apply(self.graph, self.state, i)
            if status != "progress":
                return status
        self.draft = plan
        if deliver:
            self.issued.update(b for x, a, b in plan)
            self.closed = True
            self.draft = set()
        return status
