"""--mode asciiconsole: the ASCII picture on this machine's own terminal.

For kiosks without a desktop: the Linux text console (or any terminal the
app is started in) shows the same pictures telnet viewers get. Nothing else
may write to that screen, so claim_terminal() moves the process's own output
(Python's and any C library's) to log files before anything else runs.

Pacing needs no protocol here: a terminal accepts more output only as fast as
it draws, so a slow machine simply gets fewer, current frames.

Keys: 1-4 pick a fixed size (as telnet's raw clients do), 0 fits the screen
again. Ctrl-C quits (a kiosk service restarts it).
"""
import os
import re
import select
import signal
import sys
import termios
import threading

from ascii_terminal import ENTER, LEAVE, MAX_COLS, MAX_ROWS, SCALES, pictures

# Linux console only: screen blanking and powerdown off (setterm -blank 0
# -powerdown 0). Other terminals do not know these and ignore them.
_LINUX_NO_BLANK = b'\x1b[9;0]\x1b[14;0]'
_ROW = re.compile(rb'\x1b\[(\d+);1H')


def claim_terminal(log_path):
    """Keep the terminal for pictures; send all other output to log files.

    Returns the terminal's file descriptor. Call before anything prints that
    should not land on the screen (main.py does this before its log Tee).
    """
    if os.isatty(1):
        fd = os.dup(1)
    else:
        try:
            fd = os.open('/dev/tty', os.O_RDWR | os.O_NOCTTY)
        except OSError as exc:
            raise SystemExit('--mode asciiconsole needs a terminal to draw on '
                             f'(no terminal on standard output or /dev/tty): {exc}')
    # Output written below Python (graphics drivers, native libraries) goes
    # to its own file; Python's own output still reaches the main log.
    base = log_path[:-4] if log_path.endswith('.log') else log_path
    native = os.open(base + '_native.log', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(native, 1)
    os.dup2(native, 2)
    os.close(native)
    # systemd stops services with SIGTERM: leave the console tidy then too.
    signal.signal(signal.SIGTERM, _interrupt)
    return fd


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def screen_size(fd):
    """The terminal's (cols, rows)."""
    try:
        cols, rows = os.get_terminal_size(fd)
    except OSError:
        cols, rows = 80, 24
    return max(1, cols), max(1, rows)


def placement(screen, fixed=None):
    """(size handed to pictures, left, top): a fixed key size, or the screen
    capped to what pictures serve; either way centred on the screen."""
    cols, rows = screen
    size = fixed or (min(cols, MAX_COLS), min(rows, MAX_ROWS))
    return size, max(0, (cols - size[0]) // 2), max(0, (rows - size[1]) // 2)


def shift(payload, left, top):
    """Move a picture's absolute row positions by (left, top)."""
    if not (left or top):
        return payload
    return _ROW.sub(lambda m: b'\x1b[%d;%dH' % (int(m.group(1)) + top, left + 1), payload)


def key_size(keys, fixed):
    """Apply typed keys: 1-4 fixed sizes, 0 back to fitting the screen."""
    for key in keys:
        if ord('1') <= key <= ord('4'):
            fixed = SCALES[key - ord('1')]
        elif key == ord('0'):
            fixed = None
    return fixed


def _write(fd, data):
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def run(fd, stop=None):
    """Draw pictures on the terminal until stopped (runs in its own thread)."""
    stop = stop or threading.Event()
    saved = None
    try:
        saved = termios.tcgetattr(fd)
        quiet = termios.tcgetattr(fd)
        quiet[3] &= ~(termios.ECHO | termios.ICANON)   # keys at once, unseen
        quiet[6][termios.VMIN], quiet[6][termios.VTIME] = 0, 0
        termios.tcsetattr(fd, termios.TCSANOW, quiet)
    except termios.error:
        saved = None
    is_linux_console = os.environ.get('TERM') == 'linux'
    try:
        _write(fd, ENTER + (_LINUX_NO_BLANK if is_linux_console else b''))
        fixed = None
        identity = None
        drawn_on = None
        while not stop.is_set():
            readable, _, _ = select.select([fd], [], [], 0.01)
            if readable:
                try:
                    keys = os.read(fd, 64)
                except OSError:
                    keys = b''
                fixed = key_size(keys, fixed)
            screen = screen_size(fd)
            size, left, top = placement(screen, fixed)
            layout = (size, left, top, screen)
            if layout != drawn_on:
                drawn_on = layout
                identity = None                 # redraw at once
                _write(fd, b'\x1b[0m\x1b[40m\x1b[2J')
            identity, payload = pictures.picture(size, identity)
            if payload is not None:
                _write(fd, shift(payload, left, top))
    except OSError as exc:
        # The terminal went away (console hung up): stop the app so a kiosk
        # service starts it again on a fresh one.
        print(f'[CONSOLE] Terminal lost: {exc}', file=sys.stderr)
        os.kill(os.getpid(), signal.SIGINT)
    finally:
        try:
            _write(fd, LEAVE)
        except OSError:
            pass
        if saved is not None:
            try:
                termios.tcsetattr(fd, termios.TCSANOW, saved)
            except termios.error:
                pass


def start(fd):
    """Start drawing in a daemon thread; returns a stop() that restores the terminal."""
    stop = threading.Event()
    thread = threading.Thread(target=run, args=(fd, stop), daemon=True, name='ASCII-Console')
    thread.start()

    def finish():
        stop.set()
        thread.join(timeout=2)
    return finish
