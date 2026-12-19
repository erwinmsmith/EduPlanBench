import ast
import math
import operator
import warnings

from core import dump
from extract import source
from feedback import answer


def literal(x):
    if isinstance(x, ast.Constant):
        return x.value
    if isinstance(x, ast.Tuple):
        return tuple(literal(i) for i in x.elts)
    if isinstance(x, ast.List):
        return [literal(i) for i in x.elts]
    if isinstance(x, ast.Dict):
        return {literal(a): literal(b) for a, b in zip(x.keys, x.values)}
    if isinstance(x, ast.BinOp):
        return {
            ast.Add: operator.add,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Sub: operator.sub,
        }[type(x.op)](literal(x.left), literal(x.right))
    if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
        return -literal(x.operand)
    if ast.unparse(x) == "['a' * i for i in range(10)]":
        return ["a" * i for i in range(10)]
    raise ValueError(ast.unparse(x))


def equal(x, y):
    if isinstance(x, list):
        return len(x) == len(y) and all(equal(a, b) for a, b in zip(x, y))
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    if isinstance(x, float) or isinstance(y, float):
        return math.isclose(x, y)
    return x == y


def ref(fn, args):
    if fn not in ("is_edge_sorted", "classify_by_edges", "classify_by_angles"):
        return answer(fn, args)
    a, b, c = args
    if fn == "is_edge_sorted":
        return a <= b <= c
    if a + b <= c:
        return "invalid"
    if fn == "classify_by_angles":
        s = a * a + b * b - c * c
        return "right" if s == 0 else "acute" if s > 0 else "obtuse"
    return {1: "equilateral", 2: "isosceles", 3: "scalene"}[len({a, b, c})]


def teach():
    raw = {}
    for l in ["lab03", "lab05", "lab06", "lab07"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = ast.parse(source(l))
        for n in ast.walk(t):
            if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"):
                for st in ast.walk(n):
                    if (
                        type(st) == ast.Assign
                        and ast.unparse(st.targets[0]) == "test_cases"
                    ):
                        k = n.name[5:]
                        raw[k] = []
                        for case in literal(st.value):
                            x = case[:-1] if l != "lab03" else case[0]
                            y = ref(k, x)
                            if not equal(y, case[-1]):
                                print("mismatch", k, x, case[-1], y)
                            raw[k].append(
                                dict(
                                    inputs=repr(x),
                                    result=repr(case[-1]),
                                    verified=equal(y, case[-1]),
                                )
                            )
    print("verified", sum(d["verified"] for v in raw.values() for d in v))
    dump("class_tests", raw)


if __name__ == "__main__":
    teach()
