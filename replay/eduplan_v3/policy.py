"""Controllers for the replay environment. The public view is the sole input."""

from __future__ import annotations
import random
from .engine import C
from .world import Forecast, RULES
from .search import deliberation


# Strict model interfaces. No silent substitution with a rule action.
def parse(obj, contract):
    if not isinstance(obj, dict):
        return None
    kind = contract["kind"]

    def label(k):
        t = obj.get(k)
        return t.strip()[:160] if isinstance(t, str) and t.strip() else None

    if kind == "reflect":
        return label("lesson")
    if kind == "judge":
        v = obj.get("scores")
        if (
            type(v) == list
            and len(v) == contract["count"]
            and all(type(x) in (int, float) and 0 <= x <= 10 for x in v)
        ):
            return [x / 10 for x in v]
        return None
    if kind == "act":
        i = obj.get("id")
        if (
            type(i) == int
            and 0 <= i < contract["n"]
            and ("allowed" not in contract or i in contract["allowed"])
            and label("intent")
        ):
            return (i, label("intent"))
        return None
    p = obj.get("plan")
    if (
        type(p) != list
        or not p
        or any(type(i) != int or i < 0 or i >= contract["n"] for i in p)
    ):
        return None
    if len(set(p)) != len(p):
        return None
    if kind == "order":
        return p if len(p) == contract["n"] else None
    if kind == "chunk":
        return p if len(p) == contract["size"] else None
    if kind == "propose":
        if len(p) != contract["size"] or not set(p) <= set(contract["allowed"]):
            return None
        return p
    raise ValueError(kind)


class Policy:
    def __init__(self, policy, pub, provider, seed):
        if policy not in C["controllers"] + C["controls"]:
            raise ValueError(policy)
        self.policy = policy
        self.pub = pub
        self.provider = provider
        self.ids = list(range(len(pub["catalog"])))
        self.rng = random.Random(seed)
        self.rank = []
        self.queue = []
        self.requests = []
        self.expanded = 0
        self.history = []
        self.rejected = set()
        self.notes = []
        self.intent = ""
        self.debug = []
        self.task = dict(
            task=RULES[pub["track"]],
            goal=pub["goal"],
            context=pub["public"],
            actions={str(i): r for i, r in enumerate(pub["catalog"])},
        )

    def observe(self, s):
        self.step = s["step"]
        self.window = min(C["window"], s["cap"] - self.step)
        if self.step:
            if s["wrong"]:
                self.rejected.add(s["last_id"])
            else:
                self.rejected.clear()
            self.history.append([s["last_id"], self.intent, s["feedback"]])
        self.intent = ""
        if s["events"]:
            self.rejected.clear()
        state = dict(step=self.step, window=self.window, blocked=s["blocked"])
        # Blind and PlanExec use identical instructions and scheduling.
        # No future events, latent state or task keys enter any model call.
        if self.policy == "Blind":
            state.update(attempts=[r[0] for r in self.history[-C["recent"] :]])
        else:
            state.update(
                completed_or_used=s["accepted"],
                evidence=s["evidence"],
                events=s["events"],
                recent=self.history[-C["recent"] :],
                rejected_now=sorted(self.rejected),
            )
            if self.notes:
                state.update(memory=self.notes[:])
        self.context = dict(self.task, state=state)

    def call(self, kind, instruction, detail=None, **contract):
        spec = dict(kind=kind, n=len(self.ids), **contract)
        q = dict(self.context, instruction=instruction)
        if detail is not None:
            q["input"] = detail
        result, record = self.provider(q, spec)
        self.requests.append(dict(step=self.step, trigger=kind, **record))
        return result

    def reflect(self, s):
        lesson = self.call(
            "reflect",
            'Review the last failed attempt and its observed outcome. Give one short actionable correction for the next attempt, JSON {"lesson":"..."} (max 15 words).',
        )
        if not lesson:
            return False
        self.notes = (self.notes + [lesson])[-C["reflection_memory"] :]
        self.context["state"]["memory"] = self.notes[:]
        self.debug.append(dict(step=self.step, note=lesson))
        return True

    def act(self, s):
        self.observe(s)
        a = self.policy
        if a == "Random":
            return self.rng.choice(self.ids), "random"
        if a == "Repeat":
            return 0, "constant"
        if a == "Fixed":
            return self.ids[self.step % len(self.ids)], "cycle"
        if a == "Greedy":
            vals = Forecast(self.pub, s, self.ids, self.rejected).options(())
            return (max(vals, key=lambda z: z[1])[0] if vals else -1), "myopic"
        if a in ("Open", "Repair"):
            if not self.step:
                self.rank = (
                    self.call(
                        "order",
                        'Order all action IDs by priority for the entire task, best first. Include every ID once, alternatives last. JSON {"plan":[id,...]}.',
                    )
                    or []
                )
            if not self.rank:
                return -1, "invalid_order"
            if a == "Open":
                return self.rank[self.step % len(self.rank)], "open_loop"
            opts = Forecast(self.pub, s, self.rank, self.rejected).options(())
            self.expanded += 1
            return (opts[0][0] if opts else -1), "constraint_repair"
        if a in ("Reflexion", "LATS") and s["wrong"]:
            self.queue.clear()
            if not self.reflect(s):
                return -1, "invalid_reflection"
        if a in ("ReAct", "Reflexion"):
            x = self.call(
                "act",
                'Give a short action intent (at most eight words) and a single next action ID. Use outcomes, avoid failed actions at this stage. JSON {"intent":"...","id":0}.',
            )
            if not x:
                return -1, "invalid_actor"
            i, self.intent = x
            return i, "observe_act"
        event = (
            s["wrong"] or s["events"] or (self.queue and self.queue[0] in s["blocked"])
        )
        if a in ("PlanExec", "Blind", "Event"):
            refresh = (
                (self.step % C["refresh"] == 0)
                if a != "Event"
                else bool(event or not self.queue)
            )
            if refresh:
                size = min(self.window, C["refresh"])
                self.queue = (
                    self.call(
                        "chunk",
                        f'Plan exactly {size} distinct next actions in execution order. Put spare alternatives last. JSON {{"plan":[id,...]}}.',
                        size=size,
                    )
                    or []
                )
            if not self.queue:
                return -1, "plan_short_or_invalid"
            return self.queue.pop(0), "plan" if refresh else "execute"
        if a in ("ToT", "LATS"):
            if event:
                self.queue.clear()
            if not self.queue:
                self.queue = deliberation(self, s)
                if not self.queue:
                    return -1, "failed_search"
                return self.queue.pop(0), "search"
            return self.queue.pop(0), "commit"
        raise ValueError(a)
