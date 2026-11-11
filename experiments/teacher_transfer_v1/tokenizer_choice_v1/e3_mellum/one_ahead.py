"""Bounded one-update CPU producer for optional future E3 v2 runs."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter


class OneAhead:
    """Preserve iterator order while building at most one future update.

    The producer owns the input iterator; callers consume results on their own
    thread. A finite limit prevents an unused extra update after the final step.
    """

    def __init__(self, source, limit):
        if limit < 1:
            raise ValueError("limit must be positive")
        self.source = iter(source)
        self.limit = limit
        self.count = 0
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="e3v2-prefetch")
        self.future = self.executor.submit(self._produce)
        self.closed = False
        self.last_build_s = 0.0
        self.last_wait_s = 0.0

    def _produce(self):
        start = perf_counter()
        item = next(self.source)
        return item, perf_counter() - start

    def __iter__(self):
        return self

    def __next__(self):
        if self.closed or self.future is None:
            raise StopIteration
        start = perf_counter()
        try:
            item, self.last_build_s = self.future.result()
            self.last_wait_s = perf_counter() - start
        except BaseException:
            self.close()
            raise
        self.count += 1
        if self.count < self.limit:
            self.future = self.executor.submit(self._produce)
        else:
            self.future = None
            self.close()
        return item

    def close(self):
        if not self.closed:
            self.closed = True
            self.executor.shutdown(wait=True, cancel_futures=True)
