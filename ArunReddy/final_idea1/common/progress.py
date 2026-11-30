"""Progress for long stages: a tqdm bar in the Modal logs, plus /vol/progress/<exp>.json, which
`modal run modal_app.py::status` reads (stage, done/total, rate, ETA). Also commits the Volume
every few minutes, so finished rows survive a crash or preemption."""
import json
import os
import sys
import time

from tqdm import tqdm

from .paths import PROGRESS


class Progress:
    def __init__(self, exp, stage, total, commit=None, every=120, initial=0):
        self.exp, self.stage, self.total, self.commit, self.every = exp, stage, total, commit, every
        self.done = initial
        self.t0 = time.time()
        self.start_done = initial
        self.last = 0.0
        self.bar = tqdm(total=total, initial=initial, desc=f"{exp}:{stage}", mininterval=60, file=sys.stdout,
                        dynamic_ncols=False, ncols=100)
        self._write()

    def _write(self, final=False):
        os.makedirs(PROGRESS, exist_ok=True)
        el = time.time() - self.t0
        rate = (self.done - self.start_done) / el if el > 0 else 0.0
        eta = (self.total - self.done) / rate if rate > 0 else None
        path = os.path.join(PROGRESS, f"{self.exp}.json")
        try:
            state = json.load(open(path))
        except Exception:
            state = {}
        state.setdefault("stages", {})[self.stage] = {
            "done": self.done, "total": self.total, "elapsed_min": round(el / 60, 1),
            "rate_per_min": round(rate * 60, 2), "eta_min": None if eta is None else round(eta / 60, 1),
            "finished": final, "updated": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
        state["current"] = self.stage
        json.dump(state, open(path + ".part", "w"), indent=1)
        os.replace(path + ".part", path)

    def update(self, n=1):
        self.done += n
        self.bar.update(n)
        if time.time() - self.last > self.every:
            self._write()
            if self.commit:
                self.commit()
            self.last = time.time()

    def close(self):
        self.bar.close()
        self._write(final=True)
        if self.commit:
            self.commit()


def note(exp, **kw):
    """Free-form status fields (e.g. 'finished': true, 'error': '...') in the experiment's progress file."""
    os.makedirs(PROGRESS, exist_ok=True)
    path = os.path.join(PROGRESS, f"{exp}.json")
    try:
        state = json.load(open(path))
    except Exception:
        state = {}
    state.update(kw)
    json.dump(state, open(path + ".part", "w"), indent=1)
    os.replace(path + ".part", path)
