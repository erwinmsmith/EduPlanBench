import collections
import hashlib
import json
import operator
import re
import zipfile
from collections import Counter
from pathlib import Path

import sqlglot as sg
from sqlglot import exp as E

z = zipfile.ZipFile("sql.zip")
assert z.comment.decode() == "1566aea64f695213538f210405effbf198a1b10e"


def read(path):
    return z.read(z.namelist()[0] + path).decode().replace("\r", "")


tables = ["", "alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]


def attempts(course):
    data = read(f"data/{course}_f20_queries.csv")
    blocks = re.split("(?m)^(?=\\d+,NULL,)", data)[1:]
    assert len(blocks) == {216: 1660, 326: 760}[course]
    for row in blocks:
        oid, pid, st, t, disp, ok, ct, pr = re.fullmatch(
            r'(\d+),NULL,(\d+),NULL,(.*?),"([\d: .-]+)",(\d+),(\d+),(\d+),"Problem (\d+)"',
            row.strip(),
            re.S,
        ).groups()
        if st.startswith('"') and st.endswith('"'):
            st = st[1:-1]
        yield t, int(oid), pid, int(pr), st, int(ok)


def load(k):
    s = read(f"sqlsearcher/sql/Problem{k}.sql")
    target = re.search(r"SOLUTION:?\s+(SELECT .+)", s, re.I)[1].strip()
    db = collections.defaultdict(list)
    fields = {}
    for p in re.findall("INSERT INTO .*?;", s, re.S | re.I):
        sql = sg.parse_one(p, read="mysql")
        name = sql.this.this.name.lower()
        cols = tuple(x.name.lower() for x in sql.this.expressions)
        if name in fields:
            assert set(fields[name]) == set(cols)
        else:
            fields[name] = cols
        for d in sql.expression.expressions:
            assert all(isinstance(x, (E.Literal, E.Null)) for x in d.expressions)
            r = dict(zip(cols, [x.this for x in d.expressions]))
            for c, x in r.items():
                if (
                    c in ("min", "max", "av", "tfr", "cfr", "mrrank_rank")
                    and x is not None
                ):
                    r[c] = float(x)
            db[name].append(r)
    return target, dict(db), fields


def norm(v):
    if type(v) == str:
        return v.lower().rstrip()
    return v


def compare(a, b, op):
    if type(a) != type(b) and (isinstance(a, str) or isinstance(b, str)):
        try:
            a = float(a)
            b = float(b)
        except (TypeError, ValueError):
            raise ValueError("comparison")
    return op(norm(a), norm(b))


ops = {
    E.EQ: operator.eq,
    E.NEQ: operator.ne,
    E.GT: operator.gt,
    E.GTE: operator.ge,
    E.LT: operator.lt,
    E.LTE: operator.le,
}


def val(e, row, src):
    t = type(e)
    if t == E.Column:
        if e.table and e.table.lower() != src:
            raise ValueError("qualifier")
        return row[e.name.lower()]
    if t == E.Literal:
        return e.this if e.is_string else float(e.this)
    if t == E.Paren:
        return val(e.this, row, src)
    if t == E.Not:
        return not val(e.this, row, src)
    if t == E.Neg:
        return -val(e.this, row, src)
    if t == E.Between:
        x = val(e.this, row, src)
        return compare(x, val(e.args["low"], row, src), operator.ge) and compare(
            x, val(e.args["high"], row, src), operator.le
        )
    if t == E.In:
        if e.args.get("query"):
            raise ValueError("subquery")
        x = val(e.this, row, src)
        return any(compare(x, val(q, row, src), operator.eq) for q in e.expressions)
    if t in (E.Or, E.And, E.Like, *ops):
        a, b = val(e.this, row, src), val(e.expression, row, src)
        if t == E.Or:
            return bool(a or b)
        if t == E.And:
            return bool(a and b)
        if t == E.Like:
            return bool(
                re.fullmatch(
                    re.escape(str(b)).replace("%", ".*").replace("_", "."), str(a), re.I
                )
            )
        return compare(a, b, ops[t])
    raise ValueError(t.__name__)


def query(sql, k, rows, schema):
    src = tables[k]
    statements = [s for s in sg.parse(sql, read="mysql") if s]
    if len(statements) != 1 or type(statements[0]) != E.Select:
        raise ValueError("only SELECT")
    q = statements[0]
    if any(v and f not in ["expressions", "where", "from_"] for f, v in q.args.items()):
        raise ValueError("aggregation/order")
    table = q.args["from_"].this
    if type(table) != E.Table or table.name.lower() != src or table.alias:
        raise ValueError("table")
    cols = []
    for e in q.expressions:
        if isinstance(e, E.Star):
            cols.extend(schema)
        elif (
            isinstance(e, E.Column)
            and e.name.lower() in schema
            and (not e.table or e.table.lower() == src)
        ):
            cols.append(e.name.lower())
        else:
            raise ValueError("projection")
    if not cols:
        raise ValueError("empty")
    test = q.args.get("where")
    return [
        tuple(r[c] for c in cols) if test is None or val(test.this, r, src) else None
        for r in rows
    ]


def sha(x):
    return hashlib.sha256(str(x).encode()).hexdigest()[:18]


def process():
    info = {}
    observations = []
    lookup = {}
    check = []
    for k in range(1, 7):
        sql, tabs, fields = load(k)
        src = tables[k]
        names = [n for n in tabs if not n.endswith("d")]
        rows = []
        provenance = []
        for n in names:
            a = tabs[n]
            refs = query(sql, k, a, fields[src])
            dest = n + "d"
            expected = [tuple(r[c] for c in fields[dest]) for r in tabs[dest]]
            correct = Counter(r for r in refs if r is not None) == Counter(expected)
            check.append(
                dict(
                    task=k,
                    name=n,
                    n=len(a),
                    matches=correct,
                    ref=sum(x is not None for x in refs),
                    target=len(expected),
                )
            )
            rows.extend(a)
            provenance.extend([n] * len(a))
        target = query(sql, k, rows, fields[src])
        info[k] = dict(
            sql=sql, rows=rows, schema=fields[src], ref=target, source=provenance
        )
    for cohort in [216, 326]:
        index = Counter()
        for date, order, participant, k, sql, y in sorted(attempts(cohort)):
            if k > 6:
                continue
            pid = sha(("epb8", cohort, participant))
            md = info[k]
            row = dict(
                id=pid,
                cohort=cohort,
                task=k,
                i=index[pid, k],
                seq=index[pid],
                raw=sha(sql),
                correct=y,
            )
            index[pid] += 1
            index[pid, k] += 1
            try:
                result = query(sql, k, md["rows"], md["schema"])
            except (
                sg.errors.SqlglotError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
            ) as e:
                row["invalid"] = type(e).__name__
            else:
                row["behavior"] = "".join(
                    str(int(x == b)) for x, b in zip(result, md["ref"])
                )
                row["shown_ok"] = all(
                    x == b
                    for x, b, n in zip(result, md["ref"], md["source"])
                    if n == tables[k]
                )
                row["alt_ok"] = all(
                    x == b
                    for x, b, n in zip(result, md["ref"], md["source"])
                    if n != tables[k]
                )
            observations.append(row)
            lookup[pid, k, row["i"]] = sql
    for d in check:
        print(d)
    for c in [216, 326]:
        for k in range(1, 7):
            r = [x for x in observations if x["cohort"] == c and x["task"] == k]
            s = [x for x in r if "behavior" in x]
            print(
                c,
                k,
                len(r),
                len(s),
                len({x["behavior"] for x in s}),
                Counter((x["correct"], x["shown_ok"], x["alt_ok"]) for x in s),
            )
    for p, v in [
        ("sql_items", info),
        ("sql_records", observations),
        ("sql_check", check),
    ]:
        Path(p + ".json").write_text(
            json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
    return info, observations, lookup


if __name__ == "__main__":
    process()
