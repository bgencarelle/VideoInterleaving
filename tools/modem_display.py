"""Display-neutral handoff for the live receiver.

The decoder publishes only the newest usable frame.  A future main-app sink
can consume this object from its UI/render thread and upload the pixels to the
existing ModernGL renderer without making the transport import display code.
"""
from collections import deque
from dataclasses import dataclass, replace
import threading
import time


@dataclass(frozen=True)
class DisplayFrame:
    values: object
    shapes: object
    aspect: int
    generation: int
    published_at: float
    # End of the packet in capture-sample coordinates, for A/V presentation.
    capture_end: object = None
    # Exact width over height when it is not one of the aspect codes'.
    ratio: object = None


class LatestFrame:
    """Thread-safe newest-frame mailbox. A frame published with ``due`` (on
    time.monotonic's clock) appears then, with its sound; any other at once."""

    def __init__(self):
        self._lock = threading.Condition(threading.Lock())
        self._frame = None
        self._waiting = deque()          # (due, frame), oldest first
        self._releaser = None            # thread, made when a frame first waits
        self._generation = 0
        self._notifier = None

    def set_notifier(self, notifier):
        """Set an optional thread-safe wake callback for a waiting viewer."""
        with self._lock:
            self._notifier = notifier

    def publish(self, values, shapes, aspect=0, capture_end=None, due=None,
                ratio=None):
        """Publish a frame reference and discard any older unpublished frame."""
        now = time.monotonic()
        with self._lock:
            self._generation += 1
            frame = DisplayFrame(values, shapes, int(aspect),
                                 self._generation, now,
                                 capture_end, ratio)
            if due is not None and due > now:
                self._waiting.append((due, frame))
                if self._releaser is None:
                    self._releaser = threading.Thread(
                        target=self._release, daemon=True, name='modem-picture-release')
                    self._releaser.start()
                self._lock.notify()
                return
            self._waiting.clear()
            self._frame = frame
        self._notify()

    def _release(self):
        """Show each waiting frame when its time comes."""
        while True:
            with self._lock:
                while not self._waiting:
                    self._lock.wait()
                now = time.monotonic()
                if self._waiting[0][0] > now:
                    self._lock.wait(self._waiting[0][0]-now)
                    continue
                while self._waiting and self._waiting[0][0] <= now:
                    frame = self._waiting.popleft()[1]
                self._frame = replace(frame, published_at=now)
            self._notify()

    def _notify(self):
        with self._lock:
            notifier = self._notifier
        if notifier is not None:
            try:
                notifier()
            except Exception:
                # A closing viewer must not break the decoder's publication path.
                pass

    def snapshot(self):
        """Return the newest frame, or ``None`` before the first decode."""
        with self._lock:
            return self._frame
