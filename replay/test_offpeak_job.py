"""No network. Exercise the deployed Store, including its real retry loop."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, mock

import offpeak_job as job


def bj(day, h, m=0, s=0):
    return datetime(2026, 12, day, h, m, s, tzinfo=job.BEIJING)


class Clock:
    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value

    def wait(self, seconds):
        self.value += timedelta(seconds=seconds)


class Protocol(TestCase):
    def test_evening(self):
        self.assertEqual(job.resume_at(bj(22, 15, 15)), bj(22, 18))
        self.assertEqual(job.resume_at(bj(22, 17, 59, 59)), bj(22, 18))
        self.assertIsNone(job.resume_at(bj(22, 18)))
        self.assertIsNone(job.resume_at(bj(23, 8, 57, 59)))

    def test_day(self):
        self.assertEqual(job.resume_at(bj(23, 8, 58)), bj(23, 12))
        self.assertEqual(job.resume_at(bj(23, 9)), bj(23, 12))
        self.assertIsNone(job.resume_at(bj(23, 12)))
        self.assertIsNone(job.resume_at(bj(23, 13, 57, 59)))
        self.assertEqual(job.resume_at(bj(23, 13, 58)), bj(23, 18))
        self.assertEqual(job.resume_at(bj(23, 14).astimezone(timezone.utc)), bj(23, 18))

    def test_weekend(self):
        self.assertIsNone(job.resume_at(bj(26, 9)))
        self.assertIsNone(job.resume_at(bj(27, 15)))

    def test_interrupt(self):
        with TemporaryDirectory() as td:
            clock = Clock(bj(22, 15, 15))
            p = Path(td)
            (p / "status.json").write_text('{"budget":100}')
            gate = job.Window(p, clock, lambda n: (p / "STOP").touch())
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                gate.check()
            self.assertEqual(
                json.loads((p / "status.json").read_text())["resume_at"],
                "2026-12-22T18:00:00+08:00",
            )

    def test_store_resume_and_retry(self):
        with TemporaryDirectory() as td:
            clock = Clock(bj(22, 15, 15))
            p = Path(td)
            (p / "status.json").write_text('{"budget":100}')
            gate = job.Window(p, clock, clock.wait)
            calls = []

            def fake(secret, job_data):
                calls.append(clock())
                if len(calls) == 1:
                    clock.value = bj(23, 9, 15)
                    raise RuntimeError("HTTP 503")
                return {
                    "answer": '{"ok":true}',
                    "usage": {"total_tokens": 1},
                    "model": "deepseek-flash",
                }

            with (
                mock.patch.object(job.named_run, "complete", fake),
                mock.patch.object(job.named_job, "Store", job.named_run.Store),
                mock.patch.object(job.named_run.time, "sleep", clock.wait),
            ):
                job.configure(gate)
                db = job.named_job.Store(p, "test-only", 10)
                self.assertEqual(clock(), bj(22, 18))
                self.assertTrue(db.ask("task", "req", {})[1]["ok"])
                self.assertEqual(calls, [bj(22, 18), bj(23, 12)])
                clock.value = bj(23, 16)
                self.assertTrue(db.ask("task", "req", {})[1]["ok"])
                self.assertEqual(len(calls), 2)
                self.assertEqual(clock(), bj(23, 16))
                self.assertTrue(db.ask("task", "another", {})[1]["ok"])
                self.assertEqual(calls[-1], bj(23, 18))
                self.assertEqual(db.limit, 7)
                self.assertEqual(db.done, 2)
                db.db.close()


if __name__ == "__main__":
    main()
