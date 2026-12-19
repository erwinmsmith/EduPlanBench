"""Agent-facing evidence for one shared-input lesson. No hidden answer in observe()."""

from functools import cache
from itertools import product

from core import save
from evidence import lessons
from paired_lab import combined, pair, source
from study import ORDER, SUBSETS, hint, indices, load, read_json, write
from workshop import need


def feedback_card(a, checks, examples):
    verdict = hint(a, checks)
    row = dict(status=verdict)
    if verdict in ("same", "mismatch", "rounded"):
        row["test"] = examples[a["feedback"]]
    return row


class Review:
    """The harness owns the selected pair. Give a policy only the returned observations."""

    def __init__(self, planner, selected, tests):
        if selected not in planner.counts:
            raise ValueError("Outside the retrospective collection")
        self._selected = selected
        self._planner = planner
        self._tests = tests
        self._state = planner.root
        self._marks = []

    def observe(self):
        state = self._state
        return dict(
            remaining=state[0].bit_count(),
            complete=not self._planner.transitions(state),
            tests=self._tests,
            history=list(self._marks),
        )

    def suggest(self):
        choices = self._planner.best.get(self._state)
        return choices[0] if choices else None

    def step(self, j):
        if j not in ORDER or any(x[0] == j for x in self._marks):
            raise ValueError("Choose an unused instructor test")
        if not self._planner.transitions(self._state):
            raise ValueError("Review complete")
        observed = self._selected[j]
        next_states = self._planner.transitions(self._state).get(j)
        # A redundant check is legal and costs a step even if it changes nothing.
        if next_states:
            self._state = next_states[observed]
        self._marks.append((j, observed))
        return self.observe()


@cache
def open_sheet(p):
    for m in SUBSETS:
        if need([p[j] for j in indices(m)]) == need(p):
            return m
    raise AssertionError


def exercise():
    tests = read_json("class_tests")
    examples = read_json("example_values")
    events, _, _, checks = load()
    cards = []
    for r in events:
        if r["feedback"]:
            cards.append(
                dict(
                    id=r["id"],
                    fn=r["fn"],
                    i=r["i"],
                    focus=lessons[r["fn"]],
                    advice=feedback_card(r, checks, examples),
                )
            )
    write("advice", cards)
    totals = []
    for k, fold, users, peers, _, _ in source():
        for u, seq in users.items():
            p = combined([z[2] for z in seq], [z[2] for z in peers])
            score = p.solve(p.root)
            opened = 0
            walked = 0
            for (a, b, x), (c, d, y) in product(seq, peers):
                case = pair(x, y)
                lab = Review(p, case, tests[k])
                while not lab.observe()["complete"]:
                    lab.step(lab.suggest())
                trace = lab.observe()["history"]
                assert [j for j, _ in trace] == p.trace(case)
                assert all(case[j] == mark for j, mark in trace)
                walked += len(trace)
                opened += open_sheet(case).bit_count()
            assert walked == score
            totals.append(dict(fn=k, id=u, blind=score, visible=opened))
    save("open_reports", totals)


if __name__ == "__main__":
    exercise()
