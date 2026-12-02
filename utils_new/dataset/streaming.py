"""Bounded incremental results for file-by-file background jobs. No UI imports."""
from time import monotonic


class ResultBatches:
    """Deliver the first item promptly, then bounded/time-limited deltas only."""
    def __init__(self, deliver, total, *, size=64, interval=.1):
        self.deliver, self.total = deliver, total
        self.size, self.interval = size, interval
        self.items, self.done, self.last = [], 0, None

    def add(self, value):
        self.items.append(value)
        self.done += 1
        now = monotonic()
        if self.last is None or len(self.items) >= self.size or now - self.last >= self.interval:
            self.flush()

    def flush(self):
        if self.items:
            items, self.items = self.items, []
            self.last = monotonic()
            self.deliver(dict(items=items, done=self.done, total=self.total))
