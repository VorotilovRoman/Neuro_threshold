"""Worker names, UTF-8 line framing and cooperative stop requests; no Qt/Torch."""

import codecs
from contextlib import contextmanager
from pathlib import Path
import signal
import sys
from threading import Event, Lock, Thread
from time import monotonic

WORKERS = {
    kind: f"utils_new.training.{kind}"
    for kind in ("yolo", "unet", "deeplab", "segformer", "sam", "autoencoder")
}
CANCELLED = 130


class TrainingStatus:
    """Flush stage/batch messages and report long native calls without Qt."""
    def __init__(self, log=print, *, stop=None, interval=10):
        self.log, self.stop, self.interval = log, stop, interval
        self._lock, self._closed = Lock(), Event()
        self._text, self._since = 'Запуск воркера', monotonic()

    def stage(self, text, *, announce=True):
        with self._lock:
            self._text, self._since = text, monotonic()
        if announce:
            self.log('STAGE:' + text)

    def batch(self, phase, epoch, epochs, done, total):
        fraction = done / max(1, total)
        epoch_fraction = .8*fraction if phase=='train' else .8+.2*fraction
        percentage = min(99, int(100*(epoch-1+epoch_fraction)/max(1,epochs)))
        self.log(f'BATCH:{percentage}:{phase}:{epoch}:{epochs}:{done}:{total}')

    def _heartbeat(self):
        while not self._closed.wait(self.interval):
            with self._lock:
                text, elapsed = self._text, monotonic()-self._since
            if elapsed >= self.interval:
                stopping = ' Запрошена остановка; ожидается безопасная граница.' if self.stop is not None and self.stop.is_set() else ''
                self.log(f'[WAIT] {text}: {elapsed:.0f} с.{stopping}')

    def __enter__(self):
        self._thread = Thread(target=self._heartbeat, name='training-status', daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._closed.set()
        self._thread.join(timeout=1)


def configure_worker_streams():
    """Use the GUI's wire encoding, even with redirected Windows console output."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def worker_arguments(kind, *, params_file=None, stop_file=None):
    if kind not in WORKERS:
        raise ValueError(f"Неизвестный воркер: {kind}")
    result = ["-u", "-m", WORKERS[kind]]
    if params_file:
        result += [
            "--params_file",
            str(params_file),
        ]
    if stop_file:
        result += ["--stop_file", str(stop_file)]
    return result


class LineDecoder:
    def __init__(self):
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.buffer = ""

    def feed(self, data=b"", *, final=False):
        self.buffer += self.decoder.decode(data, final=final).replace("\r", "\n")
        values = self.buffer.split("\n")
        self.buffer = values.pop()
        if final and self.buffer:
            values.append(self.buffer)
            self.buffer = ""
        return [line.strip() for line in values if line.strip()]


class StopRequest:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.event = Event()

    def is_set(self):
        return self.event.is_set() or (self.path is not None and self.path.exists())

    def set(self, *args):
        self.event.set()

    @contextmanager
    def signals(self):
        previous = {}
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, self.set)
            yield self
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
