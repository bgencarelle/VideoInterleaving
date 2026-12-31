"""Make src/tables.bin, the numbers V8's sender and receiver share.

    .venv/bin/python native/v8/make_tables.py           write it (changes the wire)
    .venv/bin/python native/v8/make_tables.py --check   is it what this script makes?

The table holds the turn of every tone cell and the filtered header word.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve, firwin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
TABLE = HERE/'src'/'tables.bin'
BLOCKS, TONES, HEADER = 13, 95, 288


def numbers():
    from animation_modem import transport3 as T3
    turn = np.exp(2j*np.pi*np.random.default_rng(9).random((BLOCKS, TONES)))
    head = np.zeros(HEADER)
    head[16:272] = T3.profile_preamble(T3.V8_MODE)
    head = fftconvolve(head, firwin(63, 14000, fs=48000, window=('kaiser', 8.6)), 'same')
    head *= T3.HEADER_ARRIVAL_PEAK/np.abs(head).max()      # as loud as the pulse word
    return b''.join(np.asarray(part, '<f4').tobytes()
                    for part in (turn.real, turn.imag, head))


def main():
    if '--check' in sys.argv:
        stored = np.fromfile(TABLE, '<f4')
        ours = np.frombuffer(numbers(), '<f4')
        right = stored.shape == ours.shape and np.allclose(stored, ours, atol=1e-5)
        print('the V8 tables are right' if right else
              'the V8 tables are not what this script makes')
        return int(not right)
    print(TABLE.write_bytes(numbers()), 'bytes; build again')
    return 0


if __name__ == '__main__':
    sys.exit(main())
