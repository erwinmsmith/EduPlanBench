"""Write a compact offline ledger without credentials. Recreate every request from state."""

from __future__ import annotations
import argparse, collections, hashlib, json, gzip, sqlite3
from pathlib import Path
from .jobs import C, request_body, jobs, path, lockid, dumps, digest, run, parse


def archive(out, tracks):
    if (out / "version").read_text() != lockid():
        raise ValueError("wrong experiment")
    db = sqlite3.connect("file:" + str(out / "calls.sqlite") + "?mode=ro", uri=True)
    ids = set()
    with gzip.open(
        out / "episodes.jsonl.gz", "wt", encoding="utf8", compresslevel=5
    ) as stream:
        for mode in ("rules", "live"):
            for t, h, a, seed in jobs(tracks, mode):
                with gzip.open(path(out, t, h, a), "rt", encoding="utf8") as f:
                    z = json.load(f)
                ids.update(y for x in z["requests"] for y in x["hashes"])
                stream.write(dumps(z) + "\n")
    with gzip.open(
        out / "receipts.jsonl.gz", "wt", encoding="utf8", compresslevel=5
    ) as stream:
        for key, content, upper, actual in db.execute(
            "SELECT id,content,peak,estimate FROM calls ORDER BY id"
        ):
            rec = json.loads(content)
            body = rec.pop("body")
            assert digest(dumps(body)) == key
            user = body["messages"][1]["content"]
            rec.update(
                id=key,
                query_hash=digest(user),
                system=body["messages"][0]["content"],
                upper=upper,
                estimate=actual,
                in_tables=key in ids,
            )
            ids.discard(key)
            stream.write(dumps(rec) + "\n")
    assert not ids
    db.close()
    for name in ("episodes", "receipts"):
        fp = out / (name + ".jsonl.gz")
        print(fp, fp.stat().st_size, hashlib.sha256(fp.read_bytes()).hexdigest())


def load(file):
    with gzip.open(file, "rt", encoding="utf8") as stream:
        for row in stream:
            yield json.loads(row)


def check(out, tracks):
    if not __debug__:
        raise RuntimeError("Replay verification requires assertions enabled")
    receipts = {x["id"]: x for x in load(out / "receipts.jsonl.gz")}
    if (out / "version").read_text() != lockid():
        raise ValueError("run version mismatch")
    events = iter(load(out / "episodes.jsonl.gz"))
    totals = collections.Counter()
    retry_count = 0
    hashes = set()

    def playback(q, spec):
        r = {k: v for k, v in next(ledger).items() if k not in ("step", "trigger")}
        assert 1 <= len(r["hashes"]) <= 2
        assert r["tokens"] == sum(
            receipts[h]["usage"]["total_tokens"] for h in r["hashes"]
        )
        for attempt, h in enumerate(r["hashes"]):
            rec = receipts[h]
            hashes.add(h)
            user = dumps(q)
            assert digest(user) == rec["query_hash"]
            body = request_body(user, spec, attempt)
            assert body["messages"][0]["content"] == rec["system"]
            assert digest(dumps(body)) == h and rec["model"] == C["model"]
            try:
                answer = json.loads(rec["answer"])
            except ValueError:
                answer = {}
            p = parse(answer, spec)
            if p is not None:
                assert h == r["hashes"][-1] and not r["malformed"]
                return p, r
        assert r["malformed"]
        return None, r

    for mode in ("rules", "live"):
        for t, h, a, seed in jobs(tracks, mode):
            old = next(events)
            ledger = iter(old["requests"])
            retry_count += sum(len(z["hashes"]) - 1 for z in old["requests"])
            new = run(t, h, a, playback, seed)
            # CPython 3.12+ changed float summation. On other interpreters allow
            # only roundoff in the time-averaged score. All other fields stay exact.
            if new["summary"]["Overall"] != old["summary"]["Overall"]:
                assert (
                    abs(new["summary"]["Overall"] - old["summary"]["Overall"]) < 1e-12
                )
                new["summary"]["Overall"] = old["summary"]["Overall"]
            assert dumps(new) == dumps(old), (a, t["id"], h)
            totals[mode] += 1
            totals["steps"] += len(old["trace"])
            totals["model_decisions"] += len(old["requests"])
            totals["malformed"] += sum(x["malformed"] for x in old["requests"])
    assert next(events, None) is None
    assert hashes == {r["id"] for r in receipts.values() if r["in_tables"]}
    finishes = dict(collections.Counter(str(r["finish"]) for r in receipts.values()))
    assert not (
        set(finishes)
        - {"stop", "length", "content_filter", "insufficient_system_resource"}
    ), finishes
    assert all(
        r["usage"]["total_tokens"]
        == r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"]
        for r in receipts.values()
    )
    bill = dict(
        **totals,
        run_version=lockid(),
        episode_sha256=hashlib.sha256(
            (out / "episodes.jsonl.gz").read_bytes()
        ).hexdigest(),
        receipt_sha256=hashlib.sha256(
            (out / "receipts.jsonl.gz").read_bytes()
        ).hexdigest(),
        format_retries=retry_count,
        finish_reasons=finishes,
        transport_retries=sum(r["attempt"] - 1 for r in receipts.values()),
        requests=len(receipts),
        unique_in_tables=len(hashes),
        experiment_estimate=sum(
            x["estimate"] for x in receipts.values() if x["in_tables"]
        ),
        excluded_requests=sum(1 for x in receipts.values() if not x["in_tables"]),
        experiment_tokens=sum(
            x["usage"]["total_tokens"] for x in receipts.values() if x["in_tables"]
        ),
        actual_estimate=sum(r["estimate"] for r in receipts.values()),
        peak_bound=sum(r["upper"] for r in receipts.values()),
        first_utc_epoch=min(r["start"] for r in receipts.values()),
        last_utc_epoch=max(r["start"] for r in receipts.values()),
        token_usage={
            k: sum(r["usage"].get(k, 0) for r in receipts.values())
            for k in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "prompt_cache_hit_tokens",
                "prompt_cache_miss_tokens",
            )
        },
    )
    print(bill, flush=True)
    (out / "verified.json").write_text(json.dumps(bill, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("run"))
    p.add_argument("--tracks", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--pack", action="store_true")
    o = p.parse_args()
    if o.pack:
        archive(o.out, o.tracks)
    else:
        check(o.out, o.tracks)
