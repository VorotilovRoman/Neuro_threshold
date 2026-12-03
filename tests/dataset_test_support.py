"""Wait for observable asynchronous dataset work while allowing Qt to dispatch events."""


def close_dataset(owner, timeout=5000):
    """Close stays nonblocking; tests then wait before deleting Windows fixtures."""
    from time import monotonic
    from PyQt5.QtTest import QTest
    workers = [value[0] for value in getattr(getattr(owner, '_dataset_tasks', None), 'jobs', {}).values()]
    for name in ('overlap_review', '_overlap_review_panel'):
        worker = getattr(getattr(owner, name, None), '_worker', None)
        if worker is not None:
            workers.append(worker)
    cache = getattr(owner, '_lazy_cache', None)
    owner.close()
    deadline = monotonic()+timeout/1000
    while any(worker.isRunning() for worker in workers) and monotonic()<deadline:
        QTest.qWait(5)
    if any(worker.isRunning() for worker in workers):
        raise AssertionError('Dataset workers still hold test files after close')
    if cache is not None:
        cache._pool.shutdown(wait=True)


def wait_dataset(owner, timeout=15000):
    from time import monotonic
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtTest import QTest

    def busy():
        tasks = getattr(owner, "_dataset_tasks", None)
        if tasks is not None and tasks.busy():
            return True
        for name in ("overlap_review", "_overlap_review_panel"):
            worker = getattr(getattr(owner, name, None), "_worker", None)
            if worker is not None and worker.isRunning():
                return True
        return False

    deadline = monotonic() + timeout / 1000
    while monotonic() < deadline:
        QApplication.processEvents()
        if not busy():
            QApplication.processEvents()
            if not busy():
                return
        QTest.qWait(5)
    raise AssertionError("Dataset background tasks did not settle")
