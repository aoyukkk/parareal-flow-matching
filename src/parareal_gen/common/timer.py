from __future__ import annotations

import time
from contextlib import ContextDecorator


class Timer(ContextDecorator):
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.elapsed = time.perf_counter() - self.start
