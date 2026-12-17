"""Public feasibility and rollout model. No calls into the evaluator."""

RULES = {
    1: "Plan lessons to cover the target and every transitive prerequisite. A lesson needs all its prerequisites already covered. Avoid redundant lessons. Alternatives may disappear. Recall may be requested.",
    2: "Choose one diagnosis matching the student work, then reconstruct the recorded order of tutor turns. Each tutor move is a possible next step. Use the sequence of student feedback when available. Do not select extra diagnoses.",
    3: "Collect the requested quota of distinct correct responses in each target KC. Each item can be attempted once for evidence. The difficulty is an estimate of the error rate from other learners. Choose informative untried items.",
}


def requirements(pub):
    if pub["track"] != 1:
        return set()
    needed = {pub["goal"]}
    for _ in pub["catalog"]:
        for r in pub["catalog"]:
            if r["lesson"] in needed:
                needed.update(r["requires"])
    return needed


class Forecast:
    """Public-information planning model. No environment execution during search."""

    def __init__(self, pub, s, rank, banned):
        self.k = pub["track"]
        self.pub = pub
        self.actions = pub["catalog"]
        self.rank = rank
        self.needs = requirements(pub)
        self.s = s
        self.ban = set(s["blocked"]) | set(s["accepted"])
        self.rejected = set(banned)
        self.pref = {i: 1 / (j + 1) for j, i in enumerate(rank)}

    def options(self, path):
        candidates = []
        for i in self.rank:
            if i in self.ban or i in path or (not path and i in self.rejected):
                continue
            a = self.actions[i]
            prior = self.pref[i]
            if self.k == 1:
                known = set(self.s["evidence"]) | {
                    self.actions[z]["lesson"] for z in path
                }
                if (
                    a["lesson"] in known
                    or a["lesson"] not in self.needs
                    or set(a["requires"]) - known
                ):
                    continue
                gain = 1 + int(a["lesson"] == self.pub["goal"])
            elif self.k == 2:
                if ("diagnosis" in a) != (not self.s["accepted"] and not path):
                    continue
                # Reciprocal rank acts as a prior. No access to true tutor order.
                gain = prior
            else:
                kc = a["kc"]
                deficit = self.pub["public"]["quota"] - self.s["evidence"].get(kc, 0)
                if deficit <= 0 and any(
                    self.s["evidence"].get(b["kc"], 0) < self.pub["public"]["quota"]
                    for j, b in enumerate(self.actions)
                    if j not in self.ban and j not in path
                ):
                    continue
                ps = [
                    1 - self.actions[z]["difficulty"]
                    for z in path
                    if self.actions[z]["kc"] == kc
                ]
                # Marginal chance a success on this item can still satisfy the quota.
                mass = [1.0]
                for p in ps:
                    mass = [
                        (mass[j] if j < len(mass) else 0) * (1 - p)
                        + (mass[j - 1] if j else 0) * p
                        for j in range(len(mass) + 1)
                    ]
                gain = (1 - a["difficulty"]) * sum(mass[:deficit])
            candidates.append((i, gain, prior))
        return candidates
