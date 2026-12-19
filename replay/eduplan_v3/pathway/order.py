"""Ordering independent prerequisite branches for earlier corrective feedback."""

from collections import Counter, defaultdict

from ..bridge.core import graph_prefix, scaffold


def extensions(graph):
    # Course entries can repeat the same lesson ID. Order concepts exactly once.
    original = tuple(graph["catalog"][i]["lesson"] for i in graph_prefix(graph))
    parents = {row["lesson"]: set(row["requires"]) for row in graph["catalog"]}

    def extend(prefix, done):
        if len(prefix) == len(original):
            yield prefix
            return
        for x in original:
            if x not in done and parents[x] <= done:
                yield from extend(prefix + (x,), done | {x})

    return tuple(extend((), set()))


def outstanding(reqs):
    questions = defaultdict(set)
    for r in reqs:
        if r.mode == "correct":
            questions[r.key].add(r.node)
    # Compress identical node sets, retaining multiplicity of distinct items.
    return Counter(tuple(sorted(nodes)) for nodes in questions.values())


class Branches:
    def __init__(self, task):
        self.orders = extensions(scaffold(task))
        self.positions = [
            {x: i for i, x in enumerate(order, 1)} for order in self.orders
        ]
        self.loss = [0] * len(self.orders)
        self.misses = [0] * len(self.orders)
        self.previous = None
        self.acceptable = set(range(len(self.orders)))
        self.examples = []

    def scores(self, needs):
        return tuple(
            sum(n * min(pos[x] for x in nodes) for nodes, n in needs.items())
            for pos in self.positions
        )

    def start(self):
        self.previous = None

    def choose(self, reqs, today, day):
        issues = outstanding(reqs)
        if not issues:
            self.previous = None
            return self.orders[0], Counter()
        scores = self.scores(issues)
        optimum = min(scores)
        best = {i for i, v in enumerate(scores) if v == optimum}
        self.acceptable.intersection_update(best)
        for i, value in enumerate(scores):
            self.loss[i] += value - optimum
            self.misses[i] += int(value != optimum)
        recent = self.scores(outstanding(today))
        recent_index = recent.index(min(recent))
        selected = min(best)
        forced = False
        if self.previous is not None:
            prior_day, prior_needs, prior_best = self.previous
            forced = best.isdisjoint(prior_best)
            if forced:
                self.examples.append(
                    {
                        "gap": day - prior_day,
                        "before": [[k, n] for k, n in sorted(prior_needs.items())],
                        "after": [[k, n] for k, n in sorted(issues.items())],
                        "previous_order": self.orders[min(prior_best)],
                        "new_order": self.orders[selected],
                        "avoidable_positions": min(scores[i] for i in prior_best)
                        - optimum,
                    }
                )
        result = Counter(
            error_dates=1,
            issues=sum(issues.values()),
            best_pos=optimum,
            base_pos=scores[0],
            recent_pos=scores[recent_index],
            movable=int(max(scores) > optimum),
            base_slow=int(scores[0] > optimum),
            recent_slow=int(scores[recent_index] > optimum),
            successive_errors=int(self.previous is not None),
            must_reorder=int(forced),
        )
        self.previous = day, issues, best
        return self.orders[selected], result

    def hindsight(self):
        return Counter(
            fixed_excess=min(self.loss),
            fixed_miss=min(self.misses),
            conflicting_goal=int(not self.acceptable),
            branching_goal=int(len(self.orders) > 1),
        )
