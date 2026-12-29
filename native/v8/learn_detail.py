"""Make src/detail.bin: how much each kind of number of the map usually matters.

    .venv/bin/python native/v8/learn_detail.py PICTURE...     (changes the wire)

Every picture is sent through the real base coder, for every plan and at three
shapes. What the base is missing is added up by kind: plane, how busy the base
is there, and place in the 8 x 8 square (see src/detail.rs). Build again after.
"""
import ctypes
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
PLANS, KINDS = 4, 3*8*64         # in src/format.rs and src/detail.rs
SHAPES = (1, 3, 5)               # aspect codes 4:3, 16:9, 3:4


def table(sums, counts):
    """Kinds in order of size, each with its size. A kind seen seldom leans on
    all classes of its plane, and on the other plans."""
    sums, counts = (part.reshape(PLANS, 3, 8, 64) for part in (sums, counts))
    size = sums.sum(0)/np.maximum(counts.sum(0), 1)
    whole = sums.sum((0, 2))/np.maximum(counts.sum((0, 2)), 1)
    for k in range(1, 8):        # busier squares never have less to say
        few = counts.sum(0)[:, k] < 300
        size[:, k] = np.where(few, np.maximum(size[:, k-1], whole), size[:, k])
    size = (sums+200*size)/(counts+200)
    out = []
    for plan in range(PLANS):
        typical = np.sqrt(size[plan]).ravel()
        # brightness is held at half range: the same step of colour looks half as big
        weight = typical*np.repeat((1, .5, .5), KINDS//3)
        order = np.argsort(-weight, kind='stable')
        rows = np.empty(KINDS, [('kind', '<u2'), ('size', '<f4')])
        rows['kind'], rows['size'] = order, typical[order]
        out.append(rows.tobytes())
    return b''.join(out)


def main(paths):
    from animation_modem import v8
    lib = v8.library()
    lib.v8_detail_count.argtypes = [ctypes.c_void_p]*2+[ctypes.c_size_t]*2+[ctypes.c_void_p]*2
    sender = v8.Sender(1e6)
    sums, counts = np.zeros((PLANS, KINDS)), np.zeros((PLANS, KINDS))
    for path in paths:
        rgb = np.asarray(Image.open(path).convert('RGB'))
        for aspect in SHAPES:
            source = v8.Source(rgb, aspect)
            for plan in range(PLANS):
                lib.v8_detail_count(sender._sender, source._source, aspect, plan,
                                    sums[plan].ctypes.data, counts[plan].ctypes.data)
    (HERE/'src'/'detail.bin').write_bytes(table(sums, counts))
    print(len(paths), 'pictures;', int(counts.sum()), 'numbers')


if __name__ == '__main__':
    main(sys.argv[1:])
