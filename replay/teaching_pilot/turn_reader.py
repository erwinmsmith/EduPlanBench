"""One focal conclusion or abstention per quantitative student sentence."""

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_extraction import DictVectorizer

from .claim_reader import attributes, terms
from .evidence_filter import signals
from .followup_text import digits

LABELS = "cvwam"


def probabilities(score, group):
    # The abstention alternative has logit zero. Skills compete for a
    # sentence, so adding candidate skills does not duplicate the target.
    peak = np.zeros(group[-1] + 1)
    np.maximum.at(peak, group, np.max(score, axis=1))
    v = np.exp(score - peak[group, None])
    z = np.exp(-peak) + np.bincount(group, v.sum(axis=1))
    return v / z[group, None], peak + np.log(z)


def train(rows):
    vector = DictVectorizer()
    mat = vector.fit_transform(x for xs, _ in rows for x in xs)
    groups = np.repeat(np.arange(len(rows)), [len(xs) for xs, _ in rows])
    gold = np.zeros((len(groups), len(LABELS)))
    start = 0
    for xs, code in rows:
        if code != "-":
            gold[start + int(code[0]), LABELS.index(code[1])] = 1
        start += len(xs)

    def loss(w):
        score = mat @ w.reshape(-1, len(LABELS))
        probs, norm = probabilities(score, groups)
        cost = norm.sum() - (score * gold).sum() + (w * w).sum() / 2
        return cost, (mat.T @ (probs - gold)).ravel() + w

    fit = minimize(
        loss, np.zeros(mat.shape[1] * len(LABELS)), jac=True, method="L-BFGS-B"
    )
    if not fit.success:
        raise ArithmeticError(fit.message)
    weights = fit.x.reshape(-1, len(LABELS))

    def choose(xs):
        score = vector.transform(xs) @ weights
        i, j = np.unravel_index(score.argmax(), score.shape)
        return str(i) + LABELS[j] if score[i, j] > 0 else "-"

    return choose


def context(case, exchange, k, mode):
    prompt, reply = exchange
    x = attributes(case, reply, k, mode)
    view = signals(case, exchange, k, mode == "words")
    x.update({n: v for n, v in view.items() if n.startswith("ask_")})
    x["echoed"] = digits(reply)[-1] in digits(prompt)
    if mode == "words":
        common = terms(reply) & terms(prompt)
        x["shared_topic"] = bool(common & terms(case["steps"][k][0]))
    return x


def infer(data, claims, mode):
    result = {}
    rows = []
    for j, i, s, c, *_ in data:
        path = []
        for t, turn in enumerate(claims[j, i]):
            path.append([])
            for z, label in turn:
                xs = [
                    context(c, (s.turns[t][0], z), k, mode)
                    for k in range(len(c["steps"]))
                ]
                rows.append((j, path[t], xs, label))
        result[j, i] = path
    for held in sorted({key[0] for key in rows}):
        choose = train([(xs, y) for j, _, xs, y in rows if j != held])
        for j, path, xs, _ in rows:
            if j == held:
                path.append(choose(xs))
    return result
