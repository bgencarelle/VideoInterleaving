"""Make src/tables.bin and tables30.bin, the numbers V8's sender and receiver share.

    .venv/bin/python native/v8/make_tables.py           write it (changes the wire)
    .venv/bin/python native/v8/make_tables.py --check   is it what this script makes?

Each table holds the turn of every tone cell and the filtered header word.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve, firwin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
HEADER = 288
# file: blocks, tones, ID of the header (animation_modem/transport3.py)
TABLES = {HERE/'src'/'tables.bin': (13, 95, 6),
          HERE/'src'/'tables30.bin': (4, 110, 7)}     # the short packets, 30 a second


def numbers(blocks, tones, mode):
    from animation_modem import transport3 as T3
    turn = np.exp(2j*np.pi*np.random.default_rng(9).random((blocks, tones)))
    head = np.zeros(HEADER)
    head[16:272] = T3.profile_preamble(mode)
    head = fftconvolve(head, firwin(63, 14000, fs=48000, window=('kaiser', 8.6)), 'same')
    head *= T3.HEADER_ARRIVAL_PEAK/np.abs(head).max()      # as loud as the pulse word
    return b''.join(np.asarray(part, '<f4').tobytes()
                    for part in (turn.real, turn.imag, head))


def main():
    if '--check' in sys.argv:
        right = True
        for table, kind in TABLES.items():
            stored = np.fromfile(table, '<f4')
            ours = np.frombuffer(numbers(*kind), '<f4')
            right &= stored.shape == ours.shape and np.allclose(stored, ours, atol=1e-5)
        print('the V8 tables are right' if right else
              'the V8 tables are not what this script makes')
        return int(not right)
    for table, kind in TABLES.items():
        print(table.name, table.write_bytes(numbers(*kind)), 'bytes; build again')
    return 0


if __name__ == '__main__':
    sys.exit(main())
