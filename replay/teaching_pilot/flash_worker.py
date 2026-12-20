"""Standalone stdin-authenticated Flash pilot. Use a private working directory."""

import hashlib
import http.client
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run(path, limit):
    os.umask(0o077)
    target = path / "answers.jsonl"
    seen = set()
    if target.exists():
        seen = {json.loads(s)["key"] for s in target.read_text().splitlines()}
    todo = []
    for line in (path / "requests.jsonl").read_text().splitlines():
        h, data = json.loads(line)
        if (
            h != hashlib.sha256(data.encode()).hexdigest()
            or json.loads(data)["model"] != "deepseek-flash"
        ):
            raise ValueError("Input mismatch")
        if h not in seen:
            todo.append((h, data))
    secret = sys.stdin.readline().strip()
    if not secret:
        raise RuntimeError("Missing credential")

    def call(job):
        h, payload = job
        conn = http.client.HTTPSConnection("api.deepseek.com", timeout=90)
        try:
            conn.request(
                "POST",
                "/chat/completions",
                payload.encode(),
                {
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + secret,
                },
            )
            response = conn.getresponse()
            raw = response.read()
            if response.status != 200:
                raise RuntimeError("HTTP " + str(response.status))
            obj = json.loads(raw)
            if obj["model"] != "deepseek-flash":
                raise RuntimeError("Model mismatch")
            return {
                "key": h,
                "answer": obj["choices"][0]["message"]["content"],
                "usage": obj["usage"],
                "model": obj["model"],
            }
        finally:
            conn.close()

    with target.open("a") as out, ThreadPoolExecutor(max_workers=4) as workers:
        jobs = todo[:limit]
        for offset in range(0, len(jobs), 4):
            for record in workers.map(call, jobs[offset : offset + 4]):
                print(json.dumps(record), file=out, flush=True)
            print("Saved", min(offset + 4, len(jobs)), "of", len(jobs), flush=True)


if __name__ == "__main__":
    run(Path.cwd(), int(sys.argv[1]))
