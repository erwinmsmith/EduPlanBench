"""Prepare a two-part response to the learner's current mathematical argument."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

from .claim_lesson import PROMPTS, Notebook, sentences


@dataclass(frozen=True, order=True)
class Card:
    skill: int
    action: str
    after: tuple
    line: tuple
    compare: tuple | None = None


def tasks(cards):
    return tuple((v.skill, v.action, v.after) for v in cards)


def dependencies(case, states):
    """The first unresolved steps on every path into each quantity."""
    stop = {}
    for k, (name, _, *args) in enumerate(case["steps"]):
        blocked = set().union(*(stop[x] for x in args if isinstance(x, str)))
        yield tuple(sorted(blocked))
        stop[name] = blocked or ({k} if states[k][0] != "reuse" else set())


class Conference:
    """Keep old unresolved work, respond to a new explanation and stage
    downstream comments until their prerequisites can be discussed."""

    def __init__(self, case):
        self.case = case
        self.book = Notebook(case)
        self.sources = {k: {ref} for k, (_, ref) in enumerate(self.book.state)}
        self.errors = defaultdict(set)
        self.proofs = defaultdict(set)
        self.present = set()

    def observe(self, t, line, shown=()):
        self.present = set()
        self.book.shown.update(shown)
        for n, code in enumerate(line):
            if code == "-":
                continue
            k = int(code[0])
            self.present.add(k)
            old, ref = self.book.state[k]
            self.book.apply(t, n, code)
            act, pos = self.book.state[k]
            if pos != ref:
                if old != act or ref[0] == -1:
                    self.sources[k].clear()
                self.sources[k].add(pos)
            if code[1] in "mwa":
                self.errors[k].add((t, n))
            if self.book.demo.get(k) == (t, n):
                self.proofs[k].add((t, n))

    def options(self):
        state = self.book.state
        menu = []
        for k, blocked in enumerate(dependencies(self.case, state)):
            act, _ = state[k]
            if k not in self.present and (blocked or act == "reuse"):
                continue
            examples = {None}
            if act == "reuse":
                if self.errors[k]:
                    act = "contrast"
                    examples = self.errors[k]
                else:
                    act = "extend"
            elif act in ("model", "recompute", "elicit") and self.proofs[k]:
                examples = self.proofs[k]
            menu.append(
                tuple(
                    Card(k, act, blocked, q, r)
                    for q in sorted(self.sources[k])
                    for r in sorted(examples)
                )
            )
        return menu

    def propose(self):
        return tuple(row[-1] for row in self.options())

    def allowed(self):
        return frozenset(product(*self.options()))


def sequence(
    case,
    history,
    *,
    past=None,
    window=None,
    refresh=None,
    help_log=None,
    reference=False,
):
    """An ordinary policy updates every turn. An archive held after turn 0
    can be replaced by the full prefix through refresh exactly once. Every
    version may always respond to the current exchange."""
    if sum([past is not None, window is not None, refresh is not None]) > 1:
        raise ValueError("Incompatible memory controls")
    if window is not None and window < 1:
        raise ValueError("A window includes the current turn")
    if refresh is not None and not 0 <= refresh < len(history):
        raise ValueError("Refresh outside the dialogue")
    memory = history if past is None else past
    for t, now in enumerate(history):
        start = 0 if window is None else max(0, t + 1 - window)
        end = t
        if refresh is not None and refresh != t:
            end = min(t, 1 + (refresh if t > refresh else 0))
        state = Conference(case)
        for s in range(start, end):
            state.observe(s, memory[s], () if help_log is None else help_log[s])
        state.observe(t, now, () if help_log is None else help_log[t])
        yield state.allowed() if reference else state.propose()


def handout(case, probes, turns, cards):
    """Compile feedback and the actual follow-up prompt from a visible prefix."""

    def quote(ref):
        if ref is None:
            return None
        t, n = ref
        if t == -1 and 0 <= n < len(case["draft"]):
            x = case["draft"][n]
            return None if x is None else str(x).lstrip("!?")
        if not 0 <= t < len(turns) or n < 0:
            raise ValueError("Inaccessible quotation")
        return sentences(turns[t][1])[n]

    result = []
    for card in cards:
        k = card.skill
        if not 0 <= k < len(probes):
            raise ValueError("Unknown quantity")
        title = case["steps"][k][0]
        if card.action == "contrast":
            question = f"Compare your two attempts at finding {title}. Which step changed, and why?"
        elif card.action in ("extend", "transfer"):
            question = probes[k]
        else:
            question = PROMPTS[card.action]
        result.append(
            {
                "quantity": title,
                "activity": card.action,
                "question": question,
                "revisit": quote(card.line),
                "compare": quote(card.compare),
                "after": [case["steps"][a][0] for a in card.after],
            }
        )
    return result
