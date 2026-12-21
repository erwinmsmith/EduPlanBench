"""Ground a returned correction in two submissions by the same learner."""

from dataclasses import replace
from fractions import Fraction

from .calculations import Slot, evaluate, leaves, render
from .calculations import replace as substitute
from .casebook_text import changed_quote, claims, last_amount, rate_conflict, spoken
from .clinic_evidence import roles
from .clinic_room import INSTRUCTION as BASIC
from .clinic_room import Clinic, Review
from .quantity_return import amounts, denied
from .response_sheet import unfold
from .solution_board import Line, closure

INSTRUCTION = BASIC.split("Return only JSON")[0] + (
    "\nAn initial proposal is the learner's own explicit assertion of the draft's "
    "conclusion. It is disputed and supplies no proof. Choose a diagnostic "
    "question about a specific input or ask for a fresh solution. A proposal on "
    "its own does not establish which calculation the learner misunderstood. "
    "Asking an exercise marked check_proposal keeps that proposal with the "
    "specific assignment for later correction. Reconcile returns to the "
    "learner's earlier proposal using a follow-up calculation made after "
    "proposing the answer. The teacher demonstrates the corrected method. "
    "Connect justifies their stated result from a checked input. The first two "
    "citations identify the proposal and the new evidence. Your handout shows "
    "how this changes the conclusion. The tool substitutes this checked "
    "quantity in the expanded solution. The quantity itself must have a "
    "justified derivation. Look for different students who can work at the same "
    'time. Return only JSON {"pick":integer}.'
)


class Casebook(Clinic):
    """Keep the original delivery rule and make a disputed conclusion actionable."""

    def __init__(self, reference, problem, records, draft):
        self.draft = draft
        self.bookmarks = {}
        self.sources = {}
        super().__init__(reference, problem, records)

    def reader(self, plan, problem, turns):
        for removed, changes in super().reader(plan, problem, turns):
            yield (
                removed,
                {
                    k: s
                    for k, s in changes.items()
                    if not rate_conflict(self.reference.nodes[k].line, s.line)
                },
            )

    def read(self, j):
        n = self.visits[j] + 1
        goal = self.plan.final
        questions = {k for person, k in self.pending if person == j}
        was_open = goal in questions
        super().read(j)
        prompt, answer = self.history[j][-1]
        for i, text, expr, value in spoken(answer):
            match = roles(self.plan, expr)
            if not match and expr[0] == "/":
                # Dividing an amount by n is taking 1/n of that exact amount.
                _, amount, divisor = expr
                match = roles(self.plan, ("*", ("/", Fraction(1), divisor), amount))
            if not match or value in amounts(prompt):
                continue
            k, needs = match
            if rate_conflict(self.reference.nodes[k].line, text):
                continue
            if k not in self.goals or any(
                x.step == k and x.visit == n and x.pupil == j
                for x in (*self.notes.values(), *self.prompts.values())
            ):
                continue
            line = Line(j, n, (n, i, "spoken"), k, needs, "math", text, self.period)
            self.notes[line.address] = line
            if k in questions:
                self.post(line, "answer")
                self.pending.pop((j, k), None)
                if not any(person == j for person, k in self.pending):
                    self.working.discard(j)
        # The learner's current position supersedes an unresolved proposal.
        # Its earlier quote remains in delivered feedback only.
        if any(
            x.pupil == j and x.step == goal and x.visit == n
            for x in (*self.notes.values(), *self.prompts.values())
        ):
            self.retire(j)
        if any(
            x.pupil == j and x.basis == "proposal" and changed_quote(x.line, answer)
            for x in self.prompts.values()
        ):
            self.retire(j)
        if last_amount(self.draft) in denied(answer):
            for a, x in list(self.prompts.items()):
                if x.pupil == j and x.basis == "proposal":
                    self.prompts.pop(a)
                    self.posted.pop(a, None)
        statements = list(
            claims(self.problem, self.reference, self.draft, prompt, answer)
        )
        # Do not decide which of several incompatible positions is endorsed.
        if (
            any(s.reason == "conflict" for s in statements)
            or len({s.value for s in statements}) > 1
        ):
            self.retire(j)
            return
        if not statements:
            return
        statement = statements[-1]
        if rate_conflict(self.reference.nodes[goal].line, statement.quote):
            return
        if any(
            x.pupil == j and x.visit == n and x.step == goal
            for x in (*self.notes.values(), *self.prompts.values())
        ):
            return
        basis = (
            "proposal"
            if statement.reason == "draft"
            else "guided"
            if statement.disclosed
            else "claim"
        )
        self.retire(j)
        item = Line(
            j,
            n,
            (n, statement.sentence, "assertion"),
            goal,
            self.plan.parents[goal],
            basis,
            statement.quote,
            self.period,
        )
        if basis == "claim" and was_open:
            item = replace(item, basis="answer")
            self.notes[item.address] = item
            self.post(item, "answer")
            self.pending.pop((j, goal), None)
            if not any(p == j for p, k in self.pending):
                self.working.discard(j)
        else:
            self.prompts[item.address] = item

    def retire(self, j):
        for address, item in list(self.prompts.items()):
            if item.pupil == j and item.basis == "proposal" and j not in self.delivered:
                self.prompts.pop(address)
        for key in list(self.bookmarks):
            if key[0] == j:
                self.bookmarks.pop(key)

    def retained(self, x, recent):
        return super().retained(x, recent) or (
            x.basis == "proposal" and x.address in self.bookmarks.values()
        )

    def menu(self, *, recent=False):
        goal = self.plan.final

        def available(x):
            return super(Casebook, self).retained(x, recent)

        proposals = {}
        for x in self.prompts.values():
            if x.basis == "proposal" and x.address not in self.posted and available(x):
                proposals[x.pupil] = x

        result = []
        for m in super().menu(recent=recent):
            if (
                m.method == "ask"
                and m.pupil in proposals
                and m.target != goal
                and not m.repair
            ):
                m = replace(m, repair=proposals[m.pupil].position)
            result.append(m)
        # Collect only the work that this teacher can actually cite.
        live = tuple(x for x in self.notes.values() if self.retained(x, recent))
        proof = closure(self.public + live)
        ends = {}
        for record in (*self.prompts.values(), *live):
            if record.step == goal and available(record):
                prev = ends.get(record.pupil)
                if prev is None or record.visit >= prev.visit:
                    ends[record.pupil] = record
        for work in live:
            j, k = work.pupil, work.step
            if j in self.delivered or k == goal or work.basis != "math":
                continue
            if not set(work.needs) <= proof.keys():
                continue
            if any(x.pupil == j and x.step == goal for x in self.public):
                continue
            statement = ends.get(j)
            pinned = self.prompts.get(self.bookmarks.get((j, k)))
            if statement is None and pinned is not None:
                statement = pinned
            if not statement or statement.basis not in ("proposal", "claim", "guided"):
                continue
            if statement.basis == "proposal" and work.visit <= statement.visit:
                continue
            # Only import the necessary derivation of this exact input.
            check = Review("present", j, k, (work,))
            supporting = self.references(check, proof)
            method = "reconcile" if statement.basis == "proposal" else "connect"
            result.append(Review(method, j, goal, (statement, work, *supporting)))
        return result

    def formula(self, work):
        tree = unfold(self.plan, self.plan.final, (work.step,))
        if Slot(work.step) not in leaves(tree):
            raise ValueError("Disconnected input")
        filled = substitute(tree, {Slot(work.step): self.plan.nodes[work.step].stated})
        if evaluate(filled) != self.plan.nodes[self.plan.final].stated:
            raise ValueError("Invalid recomputation")
        return f"{render(tree)} = {render(filled)} = {render(self.plan.nodes[self.plan.final].stated)}"

    def contributions(self, move):
        if move.method not in ("reconcile", "connect"):
            if any(x.basis == "proposal" for x in move.examples):
                raise ValueError("A proposal is not a worked step")
            return super().contributions(move)
        statement, work, *support = move.examples
        if (
            statement.step != self.plan.final
            or move.target != statement.step
            or self.prompts.get(statement.address) != statement
            or statement.pupil != work.pupil
            or statement.pupil != move.pupil
            or work.basis != "math"
            or self.notes.get(work.address) != work
            or work.step == self.plan.final
            or (
                move.method == "reconcile"
                and (statement.basis != "proposal" or work.visit <= statement.visit)
            )
            or (move.method == "connect" and statement.basis not in ("claim", "guided"))
            or any(
                r.step == statement.step or self.notes.get(r.address) != r
                for r in support
            )
            or not set(work.needs) <= closure(self.public + tuple(support)).keys()
        ):
            raise ValueError("Require one learner's live conclusion and checked input")
        basis = {
            "proposal": "reconstruction",
            "claim": "connected",
            "guided": "guided",
        }[statement.basis]
        application = replace(
            statement,
            position=(*statement.position, "via", *work.position, work.step),
            needs=(work.step,),
            basis=basis,
            line=self.formula(work),
        )
        return tuple((x, "example") for x in (*support, work)) + (
            (application, "explain"),
        )

    def packet(self, j, added=(), anchor=None):
        packet = super().packet(j, added, anchor)
        if not packet or "via" not in packet[-1].position:
            return packet
        # A peer may have supplied the same amount. Keep the actual cited
        # calculation in the personal handout, including its own prerequisites.
        end = packet[-1]
        pos = end.position
        source = j, pos[pos.index("via") + 1 : -1], pos[-1]
        work = self.notes.get(source)
        available = self.public + tuple(added)
        known = closure(available)
        if work not in available or not set(work.needs) <= known.keys():
            return ()
        known[work.step] = work
        known[end.step] = end
        selected = {}

        def walk(k):
            for p in known[k].needs:
                if p not in selected:
                    walk(p)
            selected[k] = known[k]

        walk(end.step)
        return tuple(selected.values())

    def post(self, line, how):
        if (
            how == "explain"
            and "via" in line.position
            and line.address not in self.posted
        ):
            self.prompts[line.address] = line
        super().post(line, how)

    def advance(self, move, called=None):
        if move and move.method == "ask" and move.repair:
            addr = (move.pupil, move.repair, self.plan.final)
            entry = self.prompts.get(addr)
            if entry and entry.basis == "proposal":
                self.bookmarks[move.pupil, move.target] = addr
        if move and move.method in ("reconcile", "connect"):
            link = self.contributions(move)[-1][0]
            self.sources[link.address] = tuple(x.address for x in move.examples[:2])
        active = super().advance(move, called)
        for address, (statement, work) in list(self.sources.items()):
            if statement not in self.prompts or work not in self.notes:
                self.sources.pop(address)
                self.prompts.pop(address, None)
                self.posted.pop(address, None)
                person = address[0]
                if person in self.delivered and any(
                    x.address == address for x in self.delivered[person][1]
                ):
                    self.delivered.pop(person)
        return active

    def teach(self, move):
        if move.method in ("reconcile", "connect"):
            end, work, *other = move.examples
            return (
                f"You reported “{end.line}” on visit {end.visit}. "
                f"On visit {work.visit}, you worked out “{work.line}”. "
                f"Use this for [{work.step + 1}] in {self.plan.nodes[work.step].line}. "
                f"Recompute {self.plan.nodes[end.step].line} from the givens and your input. "
                f"{self.formula(work)}. "
                + " ".join(
                    f"Check learner {x.pupil + 1}, visit {x.visit}, “{x.line}”."
                    for x in other
                )
            )
        text = super().teach(move)
        if move.method == "ask" and move.repair:
            saved = self.prompts.get((move.pupil, move.repair, self.plan.final))
            if saved and saved.basis == "proposal":
                text = (
                    f"You suggested “{saved.line}”. Check the input to that conclusion. "
                    + text
                )
        return text

    def view(self, draft, menu, remaining, recent=False):
        data = super().view(draft, menu, remaining, recent)
        for row, m in zip(data["choices"], menu, strict=True):
            if m.method == "ask" and m.repair and m.repair[-1] == "assertion":
                row["check_proposal"] = m.repair[0]
        return data
