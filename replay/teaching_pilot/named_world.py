"""Immutable public decision inputs for the nine attributed baselines.
The live evaluator stays outside the agent. A search branch cannot advance it.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass

from . import transfer_cycle as tc
from .paper_bank import public_head


@dataclass
class State:
    track: int
    info: dict
    transition: object

    @property
    def choices(self):
        return self.info["choices"]

    def bind(self, arr):
        """Execute the model's ranked, possibly overlapping, requests in order.
        No new action is introduced. A single slot stops after the first id.
        """
        if type(arr) == int:
            arr = [arr]
        if not isinstance(arr, list):
            return None
        chosen = []
        for i in arr:
            if self.legal(chosen + [i]):
                chosen.append(i)
        return tuple(sorted(chosen)) or None

    def legal(self, arr):
        if type(arr) is int:
            arr = [arr]
        if (
            not isinstance(arr, list)
            or not arr
            or any(type(i) != int or not 0 <= i < len(self.choices) for i in arr)
        ):
            return None
        if self.track != 1:
            return tuple(arr) if len(arr) == 1 else None
        if any(
            len({self.choices[i][k] for i in arr}) != len(arr)
            for k in ("probe", "error")
        ):
            return None
        return tuple(sorted(arr))

    def run_forecast(self, ids, rng):
        return self.transition(ids, rng)


def course(c, w, seen, passed, closed):
    def actions(day, past, credit, done):
        raw = tc.candidates(c, day, past, credit, done)
        return sorted(
            set(
                x
                for j in c.calendar[day]
                for opts in raw.values()
                for x in opts.get(j, ())
            )
        )

    moves = actions(w, seen, passed, closed)
    items = sorted({k for a in moves for k in (a.error, a.example, a.probe)})
    data = dict(
        batch=w,
        remaining=sum(bool(b) for b in c.calendar[w:]),
        objectives={a.goal: c.lessons[a.goal] for a in moves},
        items={
            str(k): [c.days[k], seen.get(k), round(float(c.rate[k]), 5), c.items[k]]
            for k in items
        },
        choices=[
            dict(
                id=i,
                **asdict(a),
                later=list(tc.extensions(c, a)) if a.stage == "check" else [],
            )
            for i, a in enumerate(moves)
        ],
    )

    def project(ids, rng):
        # Independent predictive draws from public reference rates. No hidden marks.
        old = dict(seen)
        cert = dict(passed)
        done = set(closed)
        effects = []
        for day in range(w, len(c.calendar)):
            if day > w and c.calendar[day] and actions(day, old, cert, done):
                nxt, _ = course(c, day, old, cert, done)
                return nxt, dict(simulated=effects, transfers=len(done) - len(closed))
            for k in c.calendar[day]:
                old[k] = int(rng.random() < c.rate[k])
            if day == w:
                for i in ids:
                    x = moves[i]
                    effects.append([x.stage, x.error, old[x.probe]])
                    if old[x.probe]:
                        if x.stage == "transfer":
                            done.add(x.error)
                        else:
                            cert[x.error] = x
        return None, dict(simulated=effects, transfers=len(done) - len(closed))

    return State(1, data, project), moves


def tutorial(b, draft, menu, remaining):
    view = b.view(draft, menu, remaining)
    # Lossless substitution of repeated quantity strings.
    keys = {o["quantity"]: "q" + str(i) for i, o in enumerate(view["outline"])}

    def replace(o):
        if isinstance(o, dict):
            return {k: replace(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [replace(v) for v in o]
        return keys.get(o, o) if isinstance(o, str) else o

    info = replace(view)
    info["labels"] = {v: k for k, v in keys.items()}

    def project(ids, rng):
        # Only preview already available work. A real student reply is an
        # observation boundary. Never call read() from a hypothetical branch.
        m = menu[ids[0]]
        preview = b.preview(m)
        nxt = None
        public = dict(preview)
        if remaining > 1 and m.method not in ("wait", "ask", "listen"):
            from copy import copy

            # Copy the mutable board, excluding the private transcript iterators.
            board = copy(b)
            for attr, val in vars(b).items():
                if isinstance(val, (dict, list, set)) and attr not in (
                    "records",
                    "readers",
                    "history",
                ):
                    setattr(board, attr, deepcopy(val))
            board.advance(m, called=())
            public["new_deliveries"] = sorted(set(board.delivered) - set(b.delivered))
            public["withdrawals"] = sorted(set(b.delivered) - set(board.delivered))
            if len(board.delivered) < len(board.records):
                options = board.menu()
                if options:
                    nxt = tutorial(board, draft, options, remaining - 1)
        else:
            public["await_response"] = True
        return nxt, public

    return State(2, info, project)


def practice(t, belief, used, left):
    queues = [j for j in range(len(used)) if used[j] < t.sizes[j]]
    info = dict(
        remaining=left,
        targets=[g for z in t.parts for g in z.goals],
        choices=[
            dict(id=i, queue=j, **public_head(t, j, int(used[j]), belief))
            for i, j in enumerate(queues)
        ],
    )

    def project(ids, rng):
        j = queues[ids[0]]
        owner = t.owners[j]
        op = t.option(j, int(used[j]))
        p = belief[owner]
        y = int(rng.random() < float(p @ op.update.prob))
        after = list(belief)
        after[owner] = op.update.advance(p[None, :], [y])[0]
        stock = used.copy()
        stock[j] += 1
        nxt = practice(t, after, stock, left - 1)[0] if left > 1 else None
        return nxt, dict(queue=j, forecast=float(p @ op.value), simulated_mark=y)

    return State(3, info, project), queues
