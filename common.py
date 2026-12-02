"""Small utilities shared by the pipeline modules."""
from __future__ import annotations

import csv
import sys
import time

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
