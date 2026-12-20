"""Connect a learner's interpretation of a quantity to its use in another step."""

import re
from collections import Counter
from dataclasses import dataclass
from functools import cache, lru_cache

from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .active_questions import Worksheet, worked_line
from .linked_practice import Assignment, Card, ancestors
from .quantity_return import SPLIT, exchanges, words

stem = lru_cache(maxsize=None)(SnowballStemmer("english").stem)
# Keep the relation in a phrase. "Before tax" and "after tax" have the same noun.
PHRASE = re.compile(
    r"\b(per|each|every|before|after|during|from|to|for|of|on|in|at|than|by|with|without)"
    r"\s+(?:(?:each|every|a|an|the|one|his|her|its|their)\s+)*([a-z]+)\b",
    re.IGNORECASE,
)


def phrases(text):
    for m in PHRASE.finditer(text):
        prep, obj = m.group(1).lower(), m.group(2).lower()
        if obj not in ENGLISH_STOP_WORDS:
            yield (("per" if prep in ("each", "every") else prep), stem(obj)), m.group()


def contrasts(reference, student):
    """Prompts for comparison only. Distinct phrases can both be appropriate."""
    left = dict(phrases(reference))
    right = dict(phrases(student))
    return tuple(
        (right[b], left[a])
        for a in sorted(left.keys() - right.keys())
        for b in sorted(right.keys() - left.keys())
        if a[0] == b[0] or a[1] == b[1]
    )


@cache
def markers(text):
    names = {stem(w) for w in words(text) - ENGLISH_STOP_WORDS}
    names.update(key for key, _ in phrases(text))
    return frozenset(names)


@lru_cache
def vocabulary(lesson):
    rows = [markers(n.line) for n in lesson.nodes]
    counts = Counter(w for row in rows for w in row)
    return tuple(frozenset(w for w in row if counts[w] == 1) for row in rows)


MOVES = ("interpret", "reconstruct", "audit")


def support(lesson, entries, prompt, reply, problem):
    """Evidence of discussion, not correctness or a diagnosis of a misconception."""
    teacher, student = markers(prompt), markers(reply)
    found = {}
    for k in ancestors(lesson):
        claims = [e for e in entries if e.step == k]
        scope = vocabulary(lesson)[k]
        shared = scope & teacher & student & markers(problem)
        named = scope & (teacher | student)
        moves = set()
        if shared:
            moves.add("interpret")
        if named and any(e.calc.tree is None for e in claims):
            moves.add("reconstruct")
        if any(
            e.basis == "math" or (named and e.calc.tree is not None) for e in claims
        ):
            moves.add("audit")
        if moves:
            found[k] = frozenset(moves)
    return found


def sentences(reply):
    return {
        j: line.strip() for j, line in enumerate(SPLIT.split(reply)) if line.strip()
    }


def exchange(case, t):
    return case.record.turns[t - 1] if t else (case.record.problem, case.record.draft)


def rounds(case, draft):
    return range(0 if draft else 1, len(case.steps) + 1)


def evidence_rows(case, lesson, draft=False):
    stream = exchanges(case.record, lesson)
    if not draft:
        next(stream)
    for t, row in zip(rounds(case, draft), stream, strict=True):
        q, r = exchange(case, t)
        batch = {}
        for j, line in sentences(r).items():
            entries = tuple(e for e in row if e.at[1] == j)
            batch[j] = (support(lesson, entries, q, line, case.record.problem), entries)
        yield batch


def dependencies(lesson):
    return tuple((p, k) for k in ancestors(lesson) for p in lesson.parents[k])


def neighbors(lesson):
    result = {j: [] for j in ancestors(lesson)}
    for p, k in dependencies(lesson):
        result[p].append(k)
        result[k].append(p)
    return result


@dataclass(frozen=True)
class Workshop:
    step: int
    citations: tuple[
        tuple[int, tuple[int, int, str]], ...
    ]  # (case, (turn, sentence, move))


@dataclass(frozen=True)
class Page:
    turn: int
    sentence: int
    issued: int
    move: str


class Clinic:
    """One workshop per batch. Students can model a goal before working out its inputs."""

    def __init__(self, topic, *, draft=False):
        if not topic.cases or not topic.lesson.linked:
            raise ValueError("A linked solution and a readable case are required")
        self._topic = topic
        self.lesson = topic.lesson
        self.steps = ancestors(self.lesson)
        self.edges = dependencies(self.lesson)
        self.adjacent = neighbors(self.lesson)
        self.ends = tuple(len(c.steps) for c in topic.cases)
        self.time = -1 if draft else 0
        self.pages = {}
        self.connected = {}
        self.history = []
        self.replies = {}
        self._evidence = {}
        self._claims = {}
        self._streams = [evidence_rows(c, self.lesson, draft) for c in topic.cases]
        self._due = False

    def receive(self):
        if self._due:
            raise RuntimeError("Choose a workshop or wait")
        if self.time == max(self.ends):
            return None
        self.time += 1
        self._due = True
        t = self.time
        batch = {}
        for i, case in enumerate(self._topic.cases):
            if t <= self.ends[i]:
                batch[i] = exchange(case, t)
                for j, (supporting, claims) in next(self._streams[i]).items():
                    self._evidence[i, (t, j)] = supporting
                    self._claims[i, t, j] = claims
        return {
            "problem": self._topic.question,
            "draft": self._topic.draft,
            "time": t,
            "ends": self.ends,
            "batch": batch,
            "pages": {key: page.issued for key, page in self.pages.items()},
            "connected": tuple(self.connected),
        }

    def teach(self, action):
        if not self._due:
            raise RuntimeError("No decision due")
        t = self.time
        admitted = []
        if isinstance(action, Workshop):
            k = action.step
            if k not in self.steps or len(dict(action.citations)) != len(
                action.citations
            ):
                raise ValueError("Choose a valid quantity and one quotation per case")
            if any(
                (i, s[:2]) not in self._evidence
                or self.ends[i] < t
                or s[2] not in MOVES
                for i, s in action.citations
            ):
                raise ValueError("An absent case or an unseen turn")
            for i, s in action.citations:
                if s[2] not in self._evidence[i, s[:2]].get(k, ()):
                    continue
                page = Page(*s[:2], t, s[2])
                admitted.append(i)
                for h in self.adjacent[k]:
                    key = i, min(k, h), max(k, h)
                    start = self.pages.get((i, h))
                    if start and start.issued < s[0] and key not in self.connected:
                        self.connected[key] = t
                        self.replies[key] = (h, page)
                self.pages.setdefault((i, k), page)
        elif action is not None:
            raise TypeError("Unknown workshop")
        self.history.append((action, tuple(admitted)))
        self._due = False
        return tuple(admitted)

    def workbook(self, i):
        steps = {j for c, p, k in self.connected if c == i for j in (p, k)}
        return Assignment(self.lesson, {k: Card(k, "formulate") for k in steps}, {})

    def comparison(self, i, k, page):
        reply = sentences(exchange(self._topic.cases[i], page.turn)[1])[page.sentence]
        reference = self.lesson.nodes[k].line
        pairs = contrasts(reference, reply)
        items = [e for e in self._claims[i, page.turn, page.sentence] if e.step == k]
        resource = {}
        if page.move == "interpret":
            task = "What quantity is being discussed? Find its defining conditions in the problem. Explain whether the two descriptions refer to the same thing."
            resource["conditions"] = pairs
            resource["problem"] = self._topic.question
        elif page.move == "audit":
            task = "Trace the inputs in the submitted calculation back to the problem. Which quantity does it measure? Check both the operation and the result."
            resource["methods"] = [
                e.calc.line for e in items if e.calc.tree is not None
            ]
        else:
            task = "The amount is stated in words. Reconstruct the missing calculation. Check whether it justifies the amount."
            resource["amounts"] = [
                str(e.calc.stated) for e in items if e.calc.tree is None
            ]
        return {
            "move": page.move,
            "task": task,
            "resource": resource,
            "reference": reference,
        }

    def material(self, i, start, other):
        page = self.pages[i, start]
        q, r = exchange(self._topic.cases[i], page.turn)
        task = (
            "Which later quantity uses this result? Explain how the result enters its calculation."
            if start < other
            else "Which intermediate quantity is needed here? Explain how to derive that input."
        )
        return {
            "problem": self._topic.question,
            "prompt": q,
            "response": sentences(r)[page.sentence],
            "turn": page.turn,
            "sentence": page.sentence,
            "issued": page.issued,
            "focus": self.comparison(i, start, page),
            "destination": other,
            "task": task,
        }

    def review(self, i, p, k):
        start, reply = self.replies[i, p, k]
        other = p if start == k else k
        q, r = exchange(self._topic.cases[i], reply.turn)
        return {
            "opening": self.material(i, start, other),
            "prompt": q,
            "response": sentences(r)[reply.sentence],
            "turn": reply.turn,
            "sentence": reply.sentence,
            "reviewed": reply.issued,
            "focus": self.comparison(i, other, reply),
            "task": "Compare your later explanation with your earlier reasoning. Derive the input and use it to reconstruct the dependent calculation.",
        }

    def role_question(self, i, p, k):
        """Use the two original learner statements when their roles are unambiguous."""
        start, later = self.replies[i, p, k]
        earlier = self.pages[i, start]
        other = k if start == p else p
        if (
            other in self._evidence[i, (earlier.turn, earlier.sentence)]
            or start in self._evidence[i, (later.turn, later.sentence)]
        ):
            return None
        quotes = tuple(
            sentences(exchange(self._topic.cases[i], page.turn)[1])[page.sentence]
            for page in (earlier, later)
        )
        if quotes[0] == quotes[1]:
            return None
        return {
            "problem": self._topic.question,
            "statements": quotes,
            "task": "Which statement discusses the input to the other calculation? Identify its position, then explain how you would use the corrected input.",
        }

    def check_role(self, i, p, k, position):
        if self.role_question(i, p, k) is None:
            raise ValueError("The two source roles are not distinguishable")
        return position == (1 if self.replies[i, p, k][0] == p else 2)

    def alternate(self, i, p, k):
        start, reply = self.replies[i, p, k]
        source = self.pages[i, p] if start == p else reply
        entries = self._claims[i, source.turn, source.sentence]
        # A comparison must use a value actually stated in the selected sentence.
        for e in entries:
            if (
                e.step == p
                and source.move != "interpret"
                and (source.move == "audit") == (e.calc.tree is not None)
            ):
                branch = Worksheet(
                    self._topic.question, (), "", k, self.lesson, e, e
                ).alternate()
                if branch:
                    return branch
        return None

    def verify(self, i):
        """Execute a closed workbook, including the actual producer-consumer bindings."""
        book = self.workbook(i)
        keys = []
        for k in self.steps:
            if k not in book.questions():
                continue
            q = book.questions()[k]
            for j, p, child in self.connected:
                if j == i and child == k and p not in q["from_steps"]:
                    raise AssertionError("Missing live input")
            setup, value = worked_line(self.lesson, k)
            if book.answer(k, value, setup="") or not book.answer(
                k, value, setup=setup
            ):
                raise AssertionError("Invalid worksheet key")
            keys.append({"step": k, "question": q, "setup": setup, "value": value})
        if book.questions() or len(keys) != len(
            {x for c, p, k in self.connected if c == i for x in (p, k)}
        ):
            raise AssertionError("Missing worksheet step")
        return keys

    def score(self):
        if self._due or self.time != max(self.ends):
            raise RuntimeError("Unfinished clinic")
        used = []
        continued = specific = recorded = 0
        for (i, p, k), (start, reply) in self.replies.items():
            other = p if start == k else k
            first = self.pages[i, start]
            used.extend((first, reply))
            specific += self.role_question(i, p, k) is not None
            recorded += other in self._topic.cases[i].steps[
                reply.turn - 1
            ].derived and any(
                e.step == other and e.kind == "reuse"
                for e in self._claims[i, reply.turn, reply.sentence]
            )
            continued += any(
                j == i
                and start in (x, y)
                and self.connected[j, x, y] <= self.pages[i, start].issued
                for j, x, y in self.connected
            )
        return dict(
            links=len(self.connected),
            alternate=sum(self.alternate(*key) is not None for key in self.connected),
            continued=continued,
            specific=specific,
            recorded=recorded,
            from_draft=sum(a.turn == 0 for a in used),
            early_plan=sum(a.issued == 0 for a in used),
            within_dialogue=sum(
                self.pages[i, start].turn > 0
                for (i, p, k), (start, _) in self.replies.items()
            ),
            served=len({i for i, p, k in self.connected}),
            final=len({i for i, p, k in self.connected if k == self.lesson.final}),
            complete=sum(
                all((i, p, k) in self.connected for p, k in self.edges)
                for i in range(len(self.ends))
            ),
            pages=len(self.pages),
            used=len(used),
            earlier=sum(a.turn < a.issued for a in used),
            intervening=sum(a.turn + 1 < a.issued for a in used),
            backward=sum(start == k for (i, p, k), (start, r) in self.replies.items()),
            **{move: sum(a.move == move for a in used) for move in MOVES},
            attempts=sum(len(a.citations) for a, _ in self.history if a is not None),
        )
