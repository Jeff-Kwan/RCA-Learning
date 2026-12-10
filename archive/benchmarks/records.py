"""JSON, checksums, and environment metadata for experiment records."""

from hashlib import file_digest
import gzip
import json
import os
import platform
from resource import RUSAGE_SELF, getrusage
import sys

import numpy as np


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _open_record(path):
    # Optional archive compression preserves the bytes hashed at freeze.
    if path.suffix == ".json" and not path.exists():
        archived = path.with_suffix(".json.gz")
        if archived.is_file():
            return gzip.open(archived, "rb")
    return path.open("rb")


def read_json(path):
    with _open_record(path) as handle:
        return json.load(handle)


def digest(path):
    with _open_record(path) as handle:
        return file_digest(handle, "sha256").hexdigest()


def peak_rss_mib():
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def environment():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "packages": {"numpy": np.__version__},
        "thread_env": {name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
    }
