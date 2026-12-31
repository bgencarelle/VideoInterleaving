"""Learn src/coder.bin, the picture coder's guesses, from film frames.

    .venv/bin/python native/v8/learn_coder.py FRAMES.npy     (changes the wire: a new VERSION)

FRAMES: pictures x rows x columns x 3, bytes, 4:3. A few hundred, from many
films, with some drawings and letters among them.
"""
import ctypes
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROWS, COLUMNS, BYTES = 180, 240, 2280        # in src/format.rs


def compiled(folder):
    """The coder with its counters. Loaded from ``folder``."""
    path = Path(folder)/'coder.so'
    subprocess.run(['cc', '-O3', '-march=native', '-ffast-math', '-DLEARN', '-shared',
                    '-fPIC', str(HERE/'csrc'/'coder.c'), '-o', str(path), '-lm'], check=True)
    library = ctypes.CDLL(str(path))
    library.coder_ready(None)
    return library


def address(array):
    return array.ctypes.data_as(ctypes.c_void_p)


def values(rgb):
    """What the coder gets: brightness, and colour at half size, around 0."""
    rgb = np.asarray(rgb, np.float32)
    y = rgb@np.float32([.299, .587, .114])
    planes = ((y-128, 1), ((rgb[..., 2]-y)*.564, 2), ((rgb[..., 0]-y)*.713, 2))
    return np.concatenate([np.asarray(Image.fromarray(np.ascontiguousarray(plane)).resize(
        (COLUMNS//cut, ROWS//cut), Image.Resampling.LANCZOS)).ravel()
        for plane, cut in planes]).astype(np.float32)


def learn(library, pictures):
    out = np.zeros(BYTES, np.uint8)
    for turn in (1, 2, 3):                    # sizes; count; then once more with those guesses
        library.coder_learn(turn)
        for picture in pictures:
            library.coder_pack(address(picture), address(out), BYTES)
        library.coder_learnt()


def main():
    frames = np.load(sys.argv[1], mmap_mode='r')
    with tempfile.TemporaryDirectory() as folder:
        library = compiled(folder)
        learn(library, [values(frame) for frame in frames])
        room = np.zeros(8_000_000, np.uint8)
        tables = room[:library.coder_tables(address(room), 0)]
        tables.tofile(HERE/'src'/'coder.bin')
    print(len(frames), 'pictures,', tables.size, 'bytes; build again')


if __name__ == '__main__':
    main()
