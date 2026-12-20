"""Issue and withdraw concrete remedial work over a stream of tutoring exchanges."""

from collections import Counter, defaultdict
from itertools import product

from .case_file import Work
from .dispatch_worker import ACTIONS
from .fading import materials, opening


def initial(case):
    return tuple(
        ({"clear": "reuse", "explain": "justify"}.get(v, v), -1) for v in opening(case)
    )


def inspect_steps(case, notes):
    """Return the actionable repairs and all evidence used to reach that frontier."""
    ready = set()
    tasks = []
    reviewed = []
    for k, ((title, _, *args), (activity, _)) in enumerate(
        zip(case["steps"], notes, strict=True)
    ):
        if any(isinstance(x, str) and x not in ready for x in args):
            continue
        reviewed.append(k)
        if activity == "reuse":
            ready.add(title)
        else:
            tasks.append((k, activity))
    return tuple(tasks), tuple(reviewed)


def reference(case, events, examples):
    """All quantities can be contradicted, including valid initial work."""
    notes = [Work(v, current={-1} if v == "clear" else set()) for v in opening(case)]
    help_dates = defaultdict(set)
    for t, ((shown, edits), authored) in enumerate(zip(events, examples, strict=True)):
        changes = dict(edits)
        state = []
        for k, w in enumerate(notes):
            if k in shown:
                help_dates[k].add(t)
            w.observe(t, k in shown, changes.get(k, "keep"), k in authored)
            if k in authored and w.status != "clear":
                raise ValueError("Contradicted source")
            task, sources = w.target()
            if task == "transfer":
                sources = frozenset(help_dates[k])
            state.append((task, sources))
        yield tuple(state)


class Dispatch:
    """Public teaching interface. Only an immutable prefix is used to render each issue."""

    def __init__(self, s, case, row):
        self.session = s
        self.case = case
        self.guide = materials(case, row)
        self.notes = initial(case)
        self.issued = inspect_steps(case, self.notes)[0]
        self.log = []

    def observe(self):
        t = len(self.log)
        if t == len(self.session.turns):
            return None
        return self.session.turns[t], self.notes, self.issued

    def submit(self, notes):
        if self.observe() is None:
            raise RuntimeError("Closed")
        invalid = notes is None
        if invalid:
            notes = self.notes
        if len(notes) != len(self.notes) or any(
            a not in ACTIONS or type(date) is not int for a, date in notes
        ):
            raise ValueError("Invalid decision")
        notes = tuple((a, date) for a, date in notes)
        sheet, checked = inspect_steps(self.case, notes)
        old = set(self.issued)
        tasks = []
        for k, kind in sheet:
            title = self.case["steps"][k][0]
            if kind == "contrast":
                prompt = f"Compare your earlier explanation for {title} to this revision. Where did your reasoning change?"
            else:
                key = "explain" if kind == "justify" else kind
                prompt = self.guide[key, title]
            tasks.append((k, prompt))
        # Sources belong to the teacher's handoff, never the student-facing
        # transfer problem. Resolve citations after closure, not during play.
        entry = (notes, sheet, checked, invalid)
        self.log.append(entry)
        self.issued, self.notes = sheet, notes
        return {
            "withdraw": tuple(sorted(old - set(sheet))),
            "issue": tuple(x for x in sheet if x not in old),
            "active": tuple(tasks),
        }

    def handoff(self, t):
        if self.observe() is not None:
            raise RuntimeError("Unfinished lesson")
        notes, _, checked, _ = self.log[t]
        details = []
        for k in checked:
            kind, date = notes[k]
            if kind in ("reuse", "contrast", "transfer"):
                source = None
                if 0 <= date <= t:
                    source = self.session.turns[date][int(kind != "transfer")]
                elif date == -1 and kind == "reuse":
                    source = self.session.draft
                details.append((k, kind, source))
        return tuple(details)


def ceilings(path):
    """Hindsight controls on exact sheets. No information cost or source requirement."""
    seq = path[1:]

    def best(xs):
        return max(Counter(xs).values(), default=0)

    once = max(best(seq[:k]) + best(seq[k:]) for k in range(len(seq) + 1))
    acts = defaultdict(set)
    for sheet in seq:
        for k, a in sheet:
            acts[k].add(a)

    # Even the locations and timing of ALL changes are given. Only the
    # teaching method assigned to each quantity has to stay constant.
    def accepts(pairing):
        return sum(all(pairing[k] == a for k, a in sheet) for sheet in seq)

    fixed = max(
        accepts(dict(zip(acts, x, strict=True))) for x in product(*acts.values())
    )
    single = max(accepts(dict.fromkeys(acts, a)) for a in ACTIONS if a != "reuse")
    before, after = path[:-1], path[1:]
    return {
        "turns": len(seq),
        "changes": sum(x != y for x, y in zip(before, after, strict=True)),
        "distinct": len(set(path)),
        "returns": sum(y != path[t] and y in path[:t] for t, y in enumerate(seq)),
        "static": best(seq),
        "once": once,
        "fixed_by_step": fixed,
        "fixed_kind": single,
        "transfer_at_target": accepts(dict.fromkeys(acts, "transfer")),
        "empty": seq.count(()),
    }


def grade(env, targets):
    """No reward can repair an incorrectly issued earlier worksheet."""
    if env.observe() is not None:
        raise RuntimeError("Unfinished lesson")
    prev = expected = inspect_steps(env.case, initial(env.case))[0]
    prior_ok = True
    total = Counter(
        turns=0,
        correct=0,
        grounded=0,
        changes=0,
        detected=0,
        edits=0,
        transition=0,
        stay=0,
        spurious=0,
        missing=0,
        invalid=0,
        issued_transfer=0,
        issued=0,
        final=0,
    )
    for t, ((notes, sheet, checked, invalid), truth) in enumerate(
        zip(env.log, targets, strict=True)
    ):
        new = inspect_steps(env.case, truth)[0]
        need = new != expected
        changed = sheet != prev
        ok = sheet == new and not invalid
        paths = ok and all(notes[k][1] in (truth[k][1] or {-1}) for k in checked)
        total.update(
            turns=1,
            correct=int(ok),
            grounded=int(paths),
            changes=int(need),
            detected=int(need and changed),
            edits=int(changed),
            transition=int(need and prior_ok and ok),
            stay=int(not need and prior_ok and ok),
            spurious=int(not need and changed),
            missing=int(need and not changed),
            invalid=int(invalid),
            issued_transfer=sum(x == "transfer" for _, x in sheet),
            issued=len(sheet),
        )
        total["final"] = int(ok)
        prev, expected, prior_ok = sheet, new, ok
    total["complete"] = int(total["turns"] == total["correct"])
    total["complete_grounded"] = int(total["turns"] == total["grounded"])
    return dict(total)
