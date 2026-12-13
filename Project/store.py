"""Save every answer as one JSON line, so a disconnect only costs a restart."""
import json
import os

KEY_FIELDS = ("model", "precision", "skill", "level", "problem_id", "sample")


def row_key(row):
    return tuple(row[k] for k in KEY_FIELDS)


def load_keys(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    done.add(row_key(json.loads(line)))
    return done


def read_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
