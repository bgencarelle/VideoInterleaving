"""--mode asciiconsole: fitting, centring, keys, and handing the terminal back."""
import fcntl
import os
import pty
import re
import select
import struct
import termios
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

import ascii_console
from ascii_terminal import LEAVE, MAX_COLS, MAX_ROWS, SCALES, TerminalPictures


def set_size(fd, cols, rows):
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack('HHHH', rows, cols, 0, 0))


def read_for(fd, seconds):
    data, end = b'', time.monotonic() + seconds
    while time.monotonic() < end:
        if select.select([fd], [], [], 0.05)[0]:
            try:
                data += os.read(fd, 1 << 16)
            except OSError:
                break
    return data


class Placement(unittest.TestCase):
    def test_small_screen_is_used_whole(self):
        self.assertEqual(ascii_console.placement((80, 24)), ((80, 24), 0, 0))

    def test_large_screen_is_capped_and_centred(self):
        size, left, top = ascii_console.placement((240, 67))
        self.assertEqual(size, (MAX_COLS, MAX_ROWS))
        self.assertEqual((left, top), ((240 - MAX_COLS) // 2, (67 - MAX_ROWS) // 2))

    def test_fixed_size_is_centred_and_never_negative(self):
        self.assertEqual(ascii_console.placement((100, 30), SCALES[0]), (SCALES[0], 35, 5))
        self.assertEqual(ascii_console.placement((20, 10), SCALES[3]), (SCALES[3], 0, 0))

    def test_shift_moves_every_row_and_nothing_else(self):
        payload = b'\x1b[?2026h\x1b[1;1H\x1b[37mab\x1b[2;1Hcd\x1b[38;5;235m\x1b[?2026l'
        moved = ascii_console.shift(payload, 10, 3)
        self.assertEqual(re.findall(rb'\x1b\[(\d+);(\d+)H', moved), [(b'4', b'11'), (b'5', b'11')])
        self.assertEqual(re.sub(rb'\x1b\[\d+;\d+H', b'', moved),
                         re.sub(rb'\x1b\[\d+;\d+H', b'', payload))
        self.assertIs(ascii_console.shift(payload, 0, 0), payload)

    def test_keys(self):
        self.assertEqual(ascii_console.key_size(b'2', None), SCALES[1])
        self.assertEqual(ascii_console.key_size(b'4', None), SCALES[3])
        self.assertIsNone(ascii_console.key_size(b'30', None))      # 0: fit again
        self.assertEqual(ascii_console.key_size(b'x\x1b[A', SCALES[0]), SCALES[0])


class DrawsOnATerminal(unittest.TestCase):
    def setUp(self):
        self.master, self.slave = pty.openpty()
        self.addCleanup(os.close, self.master)
        self.addCleanup(os.close, self.slave)
        self.pictures = TerminalPictures()
        patcher = patch.object(ascii_console, 'pictures', self.pictures)
        patcher.start()
        self.addCleanup(patcher.stop)
        convert = patch('ascii_terminal.ascii_converter.to_ascii',
                        side_effect=lambda rgb, width, height, **kw: '\r\n'.join(['X' * width] * height))
        convert.start()
        self.addCleanup(convert.stop)

    def start(self):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=ascii_console.run, args=(self.slave, self.stop), daemon=True)
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join(2)
        return read_for(self.master, 0.3)

    def test_fits_centres_and_restores_the_terminal(self):
        set_size(self.slave, 200, 66)
        before = termios.tcgetattr(self.slave)
        self.pictures.publish(np.zeros((60, 90, 3), np.uint8))
        self.start()
        out = read_for(self.master, 0.5)
        # Quiet while drawing: no echo, keys at once.
        during = termios.tcgetattr(self.slave)
        self.assertFalse(during[3] & (termios.ECHO | termios.ICANON))
        rows = [(int(r), int(c)) for r, c in re.findall(rb'\x1b\[(\d+);(\d+)H', out)]
        self.assertEqual(len(rows), MAX_ROWS)
        self.assertEqual({c for _, c in rows}, {(200 - MAX_COLS) // 2 + 1})
        self.assertEqual(rows[0][0], (66 - MAX_ROWS) // 2 + 1)
        self.assertTrue(self.finish().endswith(LEAVE))
        self.assertEqual(termios.tcgetattr(self.slave), before)

    def test_new_picture_and_key_size(self):
        set_size(self.slave, 80, 24)
        self.pictures.publish(np.zeros((60, 90, 3), np.uint8))
        self.start()
        first = read_for(self.master, 0.4)
        self.assertEqual(first.count(b'\x1b[?2026l'), 1)        # once per picture
        self.pictures.publish(np.zeros((60, 90, 3), np.uint8))
        self.assertEqual(read_for(self.master, 0.4).count(b'\x1b[?2026l'), 1)
        os.write(self.master, b'1')                              # fixed 30x20
        out = read_for(self.master, 0.4)
        rows = [(int(r), int(c)) for r, c in re.findall(rb'\x1b\[(\d+);(\d+)H', out)]
        self.assertEqual(len(rows), SCALES[0][1])
        self.assertEqual({c for _, c in rows}, {(80 - 30) // 2 + 1})
        self.finish()

    def test_resize_redraws_at_the_new_size(self):
        set_size(self.slave, 80, 24)
        self.pictures.publish(np.zeros((60, 90, 3), np.uint8))
        self.start()
        read_for(self.master, 0.4)
        set_size(self.slave, 120, 40)
        out = read_for(self.master, 0.4)
        self.assertIn(b'\x1b[2J', out)
        self.assertEqual(len(re.findall(rb'\x1b\[\d+;\d+H', out)), 40)
        self.finish()


if __name__ == '__main__':
    unittest.main()
