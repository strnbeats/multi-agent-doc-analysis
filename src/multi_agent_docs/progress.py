"""Журнал одного запуска без текста документа и ответов модели."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from time import monotonic

_active = ContextVar("analysis_progress", default=None)
_inside = ContextVar("inside_agent", default=False)


class Progress:
    def __init__(self):
        self.lock = Lock()
        self.events = []
        self.chunk = self.total = 0

    @contextmanager
    def track(self):
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    def snapshot(self):
        with self.lock:
            now = monotonic()
            return [dict(stage=name, state=state, seconds=round((end or now) - start, 3),
                         chunk=chunk, total=total)
                    for name, state, start, end, chunk, total in self.events]


def fragment(index, total):
    progress = _active.get()
    if progress:
        progress.chunk, progress.total = index, total


@contextmanager
def stage(name):
    progress = _active.get()
    # verify_final вызывает общий валидатор Fact Checker внутри своего шага.
    if not progress or not name or _inside.get():
        yield
        return
    token = _inside.set(True)
    event = [name, "running", monotonic(), None, progress.chunk, progress.total]
    with progress.lock:
        progress.events.append(event)
    try:
        yield
    except BaseException:
        status = "failed"
        raise
    else:
        status = "done"
    finally:
        with progress.lock:
            event[1], event[3] = status, monotonic()
        _inside.reset(token)
