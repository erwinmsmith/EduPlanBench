"""Compose a learner's worked solution and a linked independent exercise in real time."""

from dataclasses import dataclass
from fractions import Fraction
from functools import reduce

from .claim_lesson import sentences
from .fading import opening
from .worksheet import OPS, derive


@dataclass(frozen=True)
class Action:
    verb: str
    step: int
    line: tuple | None = None


@dataclass(frozen=True)
class Page:
    kind: str
    source: tuple | None
    text: str


def inputs(case):
    names = {step[0]: i for i, step in enumerate(case["steps"])}
    return tuple(
        tuple(names[a] for a in args if isinstance(a, str))
        for _, _, *args in case["steps"]
    )


class Workshop:
    """One teacher reply per submitted revision. The transcript is an immutable
    portfolio of work. A requested derivation may be filled from later work.
    Revealing a worked answer precludes credit for subsequent independent use."""

    def __init__(self, case, turns, labels, help_log, probes):
        if not len(turns) == len(labels) == len(help_log):
            raise ValueError("Timeline mismatch")
        self.case = case
        self._turns = turns
        self._labels = labels
        self._help = help_log
        self.probes = probes
        self.values = derive(case["steps"])
        self.parents = inputs(case)
        self.targets = {k for k, v in enumerate(opening(case)) if v != "clear"}
        self.pages = {
            k: Page("draft", None, str(case["draft"][k]))
            for k in range(len(self.parents))
            if k not in self.targets
        }
        self.waiting = set()
        self.exposed = set()
        self._errors = [{} for _ in self.parents]
        self._valid = [set() for _ in self.parents]
        self._setup = [set() for _ in self.parents]
        self._value = [set() for _ in self.parents]
        self.t = -1
        self.wait_for_action = False
        self.events = []

    def _store(self, k, line, kind):
        t, n = line
        text = sentences(self._turns[t][1])[n]
        self.pages[k] = Page(kind, line, text)
        self.waiting.discard(k)

    def ready(self):
        available = set()
        frontier = []
        for k, deps in enumerate(self.parents):
            if available.issuperset(deps):
                if k in self.pages:
                    available.add(k)
                else:
                    frontier.append(k)
        return tuple(frontier), available

    def receive(self):
        if self.wait_for_action:
            raise RuntimeError("Respond before advancing")
        if self.t + 1 >= len(self._turns):
            return None
        self.t += 1
        t = self.t
        self.wait_for_action = True
        self.attached = False
        self.exposed.update(self._help[t])
        responses = []
        for n, code in enumerate(self._labels[t]):
            if code == "-":
                continue
            k = int(code[0])
            if code[1] in "mwa":
                self._valid[k].clear()
                self._setup[k].clear()
                self._value[k].clear()
                if code[1] in "mw":
                    self._errors[k][t, n] = code[1]
                if code[1] == "a" and k not in self.exposed:
                    self._setup[k].add((t, n))
                if k in self.pages and self.pages[k].kind not in (
                    "worked",
                    "rebuild",
                    "elicit",
                ):
                    del self.pages[k]
                    if k in self.exposed:
                        self._setup[k].clear()
                        self._value[k].clear()
                        self._valid[k].clear()
                    self.targets.add(k)
                    responses.append(("reopened", k))
            elif code[1] == "v" and k not in self.exposed:
                self._value[k].add((t, n))
            elif code[1] == "c" and k not in self.exposed:
                self._valid[k].add((t, n))
        return {
            "demonstrations": tuple(
                k
                for k, page in self.pages.items()
                if page.kind == "worked" and k in self.ready()[1]
            ),
            "missing": len(self.parents) - len(self.pages),
            "reply": self._turns[t][1],
            "ready": self.ready()[0],
            "requests": tuple(sorted(self.waiting)),
            "supplied": tuple(sorted(self.exposed)),
            "updates": tuple(responses),
            "remaining": len(self._turns) - t - 1,
        }

    def attach(self, proposals):
        """The teacher identifies the answer to a pending question. Never search
        the hidden transcript for a successful response on behalf of a policy."""
        if not self.wait_for_action:
            raise RuntimeError("No visible submission")
        if self.attached:
            raise RuntimeError("Submission already filed")
        self.attached = True
        for k, n in proposals.items():
            if k not in self.waiting:
                raise ValueError("No earlier question")
            if (self.t, n) in self._valid[k]:
                self._store(k, (self.t, n), "elicited")
                self.events.append(("filled", k))
            else:
                self.events.append(("unmatched", k))
        return self.ready()[0], len(self.parents) - len(self.pages)

    def submit(self, move, *, otherwise=None):
        """Commit a backup in advance. Only one message reaches the learner.
        A failure can prompt an open question or consume a worked example,
        but never a succession of private checks on candidate quotations."""
        if otherwise is not None and (
            move is None
            or otherwise.verb not in ("work", "ask")
            or otherwise.step != move.step
        ):
            raise ValueError(
                "The backup must address the same quantity without an evidence query"
            )
        text = self._deliver(move)
        if self.events[-1][0] == "unsupported" and otherwise is not None:
            self.wait_for_action = True
            return self._deliver(otherwise)
        return text

    def _deliver(self, move):
        if not self.wait_for_action:
            raise RuntimeError("No current submission")
        self.wait_for_action = False
        if move is None:
            self.events.append(("wait", None))
            return None
        k = move.step
        fading = (
            k in self.ready()[1]
            and self.pages[k].kind == "worked"
            and move.verb in ("rebuild", "elicit")
        )
        if not fading and k not in self.ready()[0]:
            raise ValueError("Unfinished prerequisite or duplicate page")
        name, op, *args = self.case["steps"][k]
        if move.verb in ("rebuild", "elicit"):
            # Keep the submitted misconception as the object of the exercise,
            # not as the answer. Never print a false diagnosis about a quotation.
            kind = self._errors[k].get(move.line)
            if kind != ("m" if move.verb == "rebuild" else "w"):
                self.events.append(("unsupported", k))
                return "The quotation does not support this type of correction."
            self._store(k, move.line, move.verb)
            terms = [
                a
                if isinstance(a, str)
                else str(Fraction(*a) if isinstance(a, list) else a)
                for a in args
            ]
            if move.verb == "rebuild":
                text = (
                    f"Rebuild the relationship for {name}. Use "
                    + ", ".join(terms)
                    + ". Which operation connects these quantities?"
                )
            else:
                text = f"Show how you obtained {name}. Check whether your expression reproduces your answer."
            if fading:
                text += " Apply the method to this new case. " + self.probes[k]
                self.events.append(("fade", k))
            self.pages[k] = Page(move.verb, move.line, self.pages[k].text + " " + text)
        elif move.verb in ("calculate", "relate"):
            candidates = self._setup if move.verb == "calculate" else self._value
            if move.line not in candidates[k]:
                self.events.append(("unsupported", k))
                return "The cited work does not support this correction."
            self._store(k, move.line, move.verb)
            old = self.pages[k].text
            if move.verb == "calculate":
                text = f"Keep your setup. The corrected result for {name} is {self.values[name]}."
            else:
                terms = [
                    a
                    if isinstance(a, str)
                    else str(Fraction(*a) if isinstance(a, list) else a)
                    for a in args
                ]
                text = (
                    "Use "
                    + f" {op} ".join(terms)
                    + f" to justify your result for {name}."
                )
            self.pages[k] = Page(move.verb, move.line, old + " " + text)
            self.exposed.add(k)
        elif move.verb == "cite":
            if move.line not in self._valid[k]:
                self.events.append(("unsupported", k))
                return "The cited line does not establish this step."
            self._store(k, move.line, "retrieved")
            text = self.pages[k].text
        elif move.verb == "ask":
            if k in self.waiting or k in self.exposed:
                raise ValueError("No fresh independent attempt available")
            self.waiting.add(k)
            text = (
                f"Show how to obtain {name}. Explain the quantities before calculating."
            )
        elif move.verb == "work":
            operands = [
                str(self.values[a])
                if isinstance(a, str)
                else str(Fraction(*a) if isinstance(a, list) else a)
                for a in args
            ]
            text = f"{name} = " + f" {op} ".join(operands) + f" = {self.values[name]}"
            self.pages[k] = Page("worked", None, text)
            self.exposed.add(k)
            self._valid[k].clear()
            self.waiting.discard(k)
        else:
            raise ValueError("Unknown teaching action")
        self.events.append((move.verb, k))
        return text

    def handout(self):
        """A worked step supplies a constant. Learner derivations remain editable.
        Return a concrete dependency graph, omitting unreleased answers."""
        _, available = self.ready()
        sheets = []
        for k, (title, op, *args) in enumerate(self.case["steps"]):
            if k not in available:
                continue
            page = self.pages[k]
            fixed = page.kind == "worked"
            operands = (str(self.values[title]),) if fixed else tuple(args)
            blanks = {
                "worked": (),
                "rebuild": ("operation", "result"),
                "elicit": ("inputs", "operation", "result"),
                "calculate": ("result",),
                "relate": ("derivation",),
            }.get(page.kind, ("apply",))
            sheets.append(
                {
                    "title": title,
                    "source": page.text,
                    "kind": page.kind,
                    "blanks": blanks,
                    "show_rule": page.kind in ("relate", "calculate"),
                    "expression": ("given" if fixed else op, *operands),
                    "follow_up": None if fixed else self.probes[k],
                }
            )
        return sheets


def solve(sheets, changes=None):
    """Execute the released exercise. Replacing an input propagates through
    student methods, while an answer printed by the teacher stays supplied."""
    result = {}
    for page in sheets:
        name = page["title"]
        op, *args = page["expression"]
        if changes and name in changes:
            if page["kind"] == "worked":
                raise ValueError("Already supplied")
            result[name] = Fraction(changes[name])
            continue
        vals = [
            result[x]
            if isinstance(x, str) and x in result
            else Fraction(*x)
            if isinstance(x, list)
            else Fraction(x)
            for x in args
        ]
        result[name] = vals[0] if op == "given" else reduce(OPS[op], vals)
    return result


def transfer_tasks(sheets):
    """Return learner-facing follow-ups. Each starts from a released
    subproblem, carrying its output into all downstream practice steps.
    Supplied answers cut dependency paths, supplied operations stay visible.
    """
    tasks = []
    for i, page in enumerate(sheets):
        if page["kind"] == "worked":
            continue
        connected = {page["title"]}
        steps = []
        for nxt in sheets[i:]:
            op, *args = nxt["expression"]
            parents = [x for x in args if isinstance(x, str) and x in connected]
            if nxt is not page and (nxt["kind"] == "worked" or not parents):
                continue
            connected.add(nxt["title"])
            steps.append(
                {
                    "name": nxt["title"],
                    "question": nxt["follow_up"],
                    "reuse": parents,
                    "blanks": nxt["blanks"],
                    "provided_operation": op if nxt["show_rule"] else None,
                }
            )
        tasks.append(steps)
    return tasks


class ExerciseBook:
    """Run the follow-up. New values must come from the learner or the
    instructor. A worked step is printed, not answered on the learner's behalf."""

    def __init__(self, sheets, *, literals=None):
        self._rows = {r["title"]: r for r in sheets}
        # A new numerical instance can vary original givens, never a dependency
        # or an already printed result. The default is the original calculation.
        for (name, position), value in (literals or {}).items():
            page = self._rows[name]
            op, *args = page["expression"]
            if (
                page["kind"] == "worked"
                or position < 0
                or position >= len(args)
                or isinstance(args[position], str)
            ):
                raise ValueError("Not a free input")
            args[position] = Fraction(value)
            self._rows[name] = {**page, "expression": (op, *args)}
        self.answers = {
            k: Fraction(r["expression"][1])
            for k, r in self._rows.items()
            if r["kind"] == "worked"
        }

    def _inputs(self, name):
        _, *args = self._rows[name]["expression"]
        return tuple(
            self.answers[a]
            if isinstance(a, str)
            else Fraction(*a)
            if isinstance(a, list)
            else Fraction(a)
            for a in args
        )

    def questions(self):
        result = {}
        for name, row in self._rows.items():
            if name in self.answers:
                continue
            op, *args = row["expression"]
            if any(isinstance(a, str) and a not in self.answers for a in args):
                continue
            result[name] = {
                "prompt": row["follow_up"],
                "blanks": row["blanks"],
                "operands": None if "inputs" in row["blanks"] else self._inputs(name),
                "operation": op if row["show_rule"] else None,
            }
        return result

    def answer(self, name, number, *, operation=None, operands=None):
        if name not in self.questions():
            raise ValueError("This step is not open")
        row = self._rows[name]
        op = row["expression"][0]
        values = self._inputs(name)
        if "operation" in row["blanks"] and operation != op:
            return False
        if "derivation" in row["blanks"] and operation != op:
            return False
        if "inputs" in row["blanks"] or "derivation" in row["blanks"]:
            if operands is None:
                return False
            xs = tuple(map(Fraction, operands))
            if op in ("+", "*"):
                xs = tuple(sorted(xs))
                values = tuple(sorted(values))
            if xs != values:
                return False
        target = values[0] if op == "given" else reduce(OPS[op], values)
        if Fraction(number) != target:
            return False
        self.answers[name] = target
        return True
