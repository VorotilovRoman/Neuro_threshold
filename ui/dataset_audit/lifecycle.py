"""Reject stale audit results and close their numerical workers."""

def stale(owner, result=None):
    if (
        result is not None
        and result.get("_dataset_revision", owner._dataset_revision)
        != owner._dataset_revision
    ):
        return True
    worker = owner.sender()
    return owner._closing or (
        worker is not None
        and getattr(worker, "revision", owner._dataset_revision)
        != owner._dataset_revision
    )


def close_workers(owner):
    owner._closing = True
    owner._stop_requested = True
    for name in ("_audit_thread", "_cluster_thread", "_report_thread", "_val_thread"):
        worker = getattr(owner, name, None)
        if worker is not None:
            worker.close()
