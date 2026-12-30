"""Make src/tables.bin, the numbers V8's sender and receiver share.

    .venv/bin/python native/v8/make_tables.py           write it (changes the wire)
    .venv/bin/python native/v8/make_tables.py --check   does this machine's libaom agree with it?

The table holds the turn of every tone cell, the filtered header word, and what
libaom writes at the start of every picture size. The last is never sent, so
both ends must agree on it.
"""
import ctypes
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve, firwin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
TABLE = HERE/'src'/'tables.bin'
BLOCKS, TONES, HEADER = 13, 95, 288
PLANS, KINDS = 4, 2              # in src/format.rs


def numbers():
    from animation_modem import transport3 as T3
    turn = np.exp(2j*np.pi*np.random.default_rng(9).random((BLOCKS, TONES)))
    head = np.zeros(HEADER)
    head[16:272] = T3.profile_preamble(T3.V8_MODE)
    head = fftconvolve(head, firwin(63, 14000, fs=48000, window=('kaiser', 8.6)), 'same')
    head *= T3.HEADER_ARRIVAL_PEAK/np.abs(head).max()      # as loud as the pulse word
    return b''.join(np.asarray(part, '<f4').tobytes()
                    for part in (turn.real, turn.imag, head))


def openings():
    from animation_modem.v8 import library
    lib = library()
    lib.v8_opening.argtypes = [ctypes.c_size_t]*3+[ctypes.c_char_p]
    lib.v8_opening.restype = ctypes.c_size_t
    out = []
    for index in range(8*PLANS*KINDS):
        room = ctypes.create_string_buffer(512)
        count = lib.v8_opening(index//(KINDS*PLANS), index//KINDS % PLANS, index % KINDS, room)
        if not count:
            raise SystemExit('libaom would not open')
        out.append(room.raw[:count])
    return out


def main():
    if '--check' in sys.argv:
        ours, known = numbers(), TABLE.read_bytes()
        known, stored = known[len(ours):], known[:len(ours)]
        if not np.allclose(np.frombuffer(stored, '<f4'), np.frombuffer(ours, '<f4'), atol=1e-5):
            print('the V8 tables are not what this script makes')
            return 1
        place, bad = 0, 0
        for ours in openings():
            size = known[place]
            # Only the header has to match: the grey picture is a stand-in.
            bad += known[place:place+1+size] != ours[:1+ours[0]]
            place += 2+size+known[place+1+size]
        print('the V8 tables are right and libaom agrees with them' if not bad else
              f'libaom writes {bad} of {8*PLANS*KINDS} headers differently: V8 cannot send from here')
        return bool(bad)
    base = numbers()
    TABLE.write_bytes(base)
    print('numbers written; build, then run again with --openings'
          if '--openings' not in sys.argv else 'writing')
    if '--openings' in sys.argv:
        TABLE.write_bytes(base+b''.join(openings()))
        print(TABLE.stat().st_size, 'bytes; build again')
    return 0


if __name__ == '__main__':
    sys.exit(main())
