"""What the modem costs, a line every few seconds, made to be copied and pasted.

Each thread says who it is once per round (``LOAD.mark``); the log then knows how
much processor time every part took. All percentages are of one core."""
from collections import defaultdict, deque
import os
import platform
import threading
import time

SECONDS = 5.0


def _memory_mib():
    try:
        import psutil
        return psutil.Process().memory_info().rss/2**20
    except Exception:
        return None


class LoadLog:
    """One for the process. Marking and counting cost next to nothing, and do no
    harm when no log runs."""

    def __init__(self):
        self.lines = deque(maxlen=int(120/SECONDS)+1)    # the last two minutes
        self._lock = threading.Lock()
        self._threads = {}           # (part, thread): its processor time so far
        self._before = {}
        self._clear()

    def _clear(self):
        self._counts = defaultdict(int)
        self._times = defaultdict(list)

    def mark(self, part):
        """The calling thread is this part; all its time so far belongs to it."""
        self._threads[part, threading.get_ident()] = time.thread_time()

    def count(self, name, number=1):
        with self._lock:
            self._counts[name] += number

    def took(self, name, seconds):
        """A step inside a part took so long."""
        with self._lock:
            self._times[name].append(seconds)

    def _begin(self):
        with self._lock:
            self._clear()
            self._before = dict(self._threads)
        self._wall, self._process = time.monotonic(), time.process_time()

    def _line(self, parts, steps, describe):
        wall, process = time.monotonic(), time.process_time()
        with self._lock:
            now, before = dict(self._threads), self._before
            counts, times = self._counts, self._times
            self._clear()
            self._before = now
        elapsed = max(1e-3, wall-self._wall)
        total = 100*(process-self._process)/elapsed
        self._wall, self._process = wall, process
        used = defaultdict(float)
        for key, seconds in now.items():
            # (a new thread may get the number of one that ended)
            used[key[0]] += max(0.0, seconds-before.get(key, 0.0))*100/elapsed
        shares = [f'{part} {used[part]:.0f}' for part in parts if part in used]
        shares.append(f'other {max(0.0, total-sum(used.values())):.0f}')
        fields = [f'processor {total:.0f}% of a core: {", ".join(shares)}']
        inside = [f'{name} {1000*sum(times[name])/len(times[name]):.1f} '
                  f'(most {1000*max(times[name]):.1f})'
                  for name in steps if times.get(name)]
        if inside:
            fields.append('ms each: '+', '.join(inside))
        fields.extend(describe(counts, elapsed))
        memory = _memory_mib()
        if memory is not None:
            fields.append(f'memory {memory:.0f} MB')
        return ' | '.join(fields)

    def run(self, name, parts, steps, describe, stop, write):
        """Start the log. ``describe(counts, seconds)`` gives the fields only this
        program knows; ``write(line)`` sends a line on. Ends with ``stop``."""
        def add(text):
            line = f'{time.strftime("%H:%M:%S")} {name}: {text}'
            self.lines.append(line)
            try:
                write(line)
            except Exception:
                pass                        # a closed terminal ends no session

        def work():
            from animation_modem import v8
            add(f'V8 version {v8.VERSION}, {platform.system()} '
                f'{platform.machine()}, {os.cpu_count()} cores, '
                f'Python {platform.python_version()}')
            self._begin()
            while not stop.wait(SECONDS):
                try:
                    add(self._line(parts, steps, describe))
                except Exception as exc:
                    add(f'load log failed: {exc!r}')
                    return

        thread = threading.Thread(target=work, daemon=True, name='modem-load-log')
        thread.start()
        return thread

    def text(self):
        return '\n'.join(self.lines)


LOAD = LoadLog()
