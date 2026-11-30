"""Append-only JSONL result files that a restarted run resumes from (rows already written are skipped)."""
import json
import os

import numpy as np

from .team_protocol import read_resumable


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


class Results:
    def __init__(self, path, key=("qid", "condition")):
        self.path, self.key = path, key
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.rows = read_resumable(path)
        self.done = {tuple(r[k] for k in key) for r in self.rows}
        self.f = open(path, "a")

    def has(self, *vals):
        return tuple(vals) in self.done

    def write(self, row):
        row = _clean(row)
        self.f.write(json.dumps(row) + "\n")
        self.f.flush()
        self.rows.append(row)
        self.done.add(tuple(row[k] for k in self.key))

    def close(self):
        self.f.close()
