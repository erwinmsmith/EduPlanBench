"""Resume an existing named-agent experiment on the original Beijing schedule.

Run from replay/ with the same arguments as teaching_pilot.named_job and a
verified main/ checkpoint. Only the transport for new calls and retries waits.
The fixed window reproduces the experiment schedule, independent of billing.
"""

import fcntl
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

from teaching_pilot import named_job, named_run

BEIJING = ZoneInfo("Asia/Shanghai")
GUARD = timedelta(minutes=2)
ROOT = Path("main")


def now():
    return datetime.now(BEIJING)


def resume_at(moment):
    """Block new requests two minutes before peak prices start."""
    local = moment.astimezone(BEIJING)
    if local.weekday() >= 5:
        return None
    for a, b in ((9, 12), (14, 18)):
        begin = local.replace(hour=a, minute=0, second=0, microsecond=0) - GUARD
        end = local.replace(hour=b, minute=0, second=0, microsecond=0)
        if begin <= local < end:
            return end
    return None


class Window:
    def __init__(self, root, clock=now, wait=time.sleep):
        self.root = root
        self.clock = clock
        self.wait = wait
        self.lock = Lock()
        self.sleeping = None
        self.store = None

    def check(self):
        # Never hold the receipt DB's lock during a tariff wait.
        while True:
            if (self.root / "STOP").exists() or (self.store and self.store.aborted):
                raise RuntimeError("Off-peak job stopped")
            current = self.clock()
            until = resume_at(current)
            if until or self.sleeping:
                with self.lock:
                    current = self.clock()
                    until = resume_at(current)
                    if until != self.sleeping:
                        state = json.loads((self.root / "status.json").read_text())
                        budget = state.get("budget")
                        if until:
                            named_job.mark(
                                self.root,
                                "waiting_offpeak",
                                budget=budget,
                                resume_at=until.isoformat(),
                                timezone="Asia/Shanghai",
                                pid=os.getpid(),
                            )
                        else:
                            named_job.mark(
                                self.root, "executing", budget=budget, tariff="offpeak"
                            )
                        self.sleeping = until
            if not until:
                return
            self.wait(min(30.0, max(0.01, (until - current).total_seconds())))

    def guard(self, transport):
        def guarded(secret, job):
            self.check()
            return transport(secret, job)

        return guarded


def configure(window):
    # All new requests and retries go through this one transport.
    named_run.complete = window.guard(named_run.complete)

    class OffPeakStore(named_run.Store):
        def __init__(self, root, key="", allowance=0):
            if allowance:
                if not key:
                    raise RuntimeError("Credential required")
                if Path(root).resolve() != window.root.resolve():
                    raise ValueError("Unexpected resume directory")
                window.store = self
                self.aborted = False
                window.check()
            super().__init__(root, key, allowance)

    named_job.Store = OffPeakStore


def main():
    os.umask(0o077)
    if not (ROOT / "first_verified").is_file() or not (ROOT / "receipts.db").is_file():
        raise RuntimeError("Resume checkpoint missing")
    with (ROOT / "offpeak.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        window = Window(ROOT)
        configure(window)
        print(
            "Off-peak schedule active",
            now().isoformat(timespec="seconds"),
            "pid",
            os.getpid(),
            flush=True,
        )
        try:
            named_job.main()
        except BaseException as exc:
            named_job.mark(
                ROOT,
                "stopped" if (ROOT / "STOP").is_file() else "failed",
                kind=type(exc).__name__,
            )
            raise


if __name__ == "__main__":
    main()
