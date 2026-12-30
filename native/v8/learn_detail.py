"""Make src/detail.bin: how much each kind of number of the map usually matters.

    .venv/bin/python native/v8/learn_detail.py PICTURE... [--snow PICTURE...]

(changes the wire)

Every picture is sent through the real base coder, for every plan and at three
shapes. What the base is missing is added up by kind: plane, how busy the base
is there, and place in the 8 x 8 square (see src/detail.rs). Build again after,
run once more with --touches in front, for the last touches, and build again.
The last touches in
the file are still version 11's, at that size: learned anew with version 12's
coder a few busy pictures made them twice as large. Version 13 was tried with
0.7 to 3 times the size: larger ones are a little better on a clean line and add
noise on one with slight hiss.
Only these averages are kept. The --snow pictures are frames of TV snow
(pytvProject's make_static.py makes them); some pictures get mixed with them.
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


def settled(new, earlier):
    """The table that goes into the file: halfway from the earlier one to the new.
    The averages alone make large numbers count for less than faces need, and
    all the way costs colour there. Brightness goes first: a step of colour
    counts six tenths."""
    form = [('kind', '<u2'), ('size', '<f4')]
    new, earlier = (np.frombuffer(part, form, PLANS*KINDS).reshape(PLANS, KINDS)
                    for part in (new, earlier))
    out = []
    for plan in range(PLANS):
        sizes = np.empty((2, KINDS))
        for row, part in zip(sizes, (new[plan], earlier[plan])):
            row[part['kind']] = part['size']
        size = np.sqrt(sizes[0])*np.sqrt(sizes[1])
        order = np.argsort(-size*np.repeat((1, .6, .6), KINDS//3), kind='stable')
        rows = np.empty(KINDS, form)
        rows['kind'], rows['size'] = order, size[order]
        out.append(rows.tobytes())
    return b''.join(out)


def pictures(paths, snow):
    """The pictures, and every twelfth once more, half lost in TV snow. (Whole
    screens of snow pull the averages too far: worse for all else.)"""
    chance = np.random.default_rng(12)
    for index, path in enumerate(paths):
        rgb = np.asarray(Image.open(path).convert('RGB'))
        yield rgb
        if snow and index % 12 == 0:
            field = Image.open(snow[index//12 % len(snow)]).convert('RGB')
            field = np.asarray(field.resize(rgb.shape[1::-1], Image.BICUBIC))
            share = chance.uniform(.1, .5)
            yield ((1-share)*rgb+share*field).astype(np.uint8)


def touches(paths, snow):
    """The second pass, with the map's table built in: what finished pictures
    still lack in brightness."""
    from animation_modem import v8
    lib = v8.library()
    lib.v8_touch_count.argtypes = [ctypes.c_void_p]*2+[ctypes.c_size_t]*2+[ctypes.c_void_p]*2
    sender = v8.Sender(1e6)
    kinds = 8*64
    sums, counts = np.zeros((PLANS, kinds)), np.zeros((PLANS, kinds))
    for index, rgb in enumerate(pictures(paths, snow)):
        aspect = SHAPES[index % len(SHAPES)]
        source = v8.Source(rgb, aspect)
        for plan in range(PLANS):
            lib.v8_touch_count(sender._sender, source._source, aspect, plan,
                               sums[plan].ctypes.data, counts[plan].ctypes.data)
    whole = sums.sum(0)/np.maximum(counts.sum(0), 1)
    typical = np.sqrt((sums+200*whole)/(counts+200))
    out = []
    for plan in range(PLANS):
        order = np.argsort(-typical[plan], kind='stable')
        rows = np.empty(kinds, [('kind', '<u2'), ('size', '<f4')])
        rows['kind'], rows['size'] = order, np.maximum(typical[plan][order], .5)
        out.append(rows.tobytes())
    file = HERE/'src'/'detail.bin'
    file.write_bytes(file.read_bytes()[:PLANS*KINDS*6]+b''.join(out))
    print('last touches:', int(counts.sum()), 'numbers')


def main(paths, snow):
    from animation_modem import v8
    lib = v8.library()
    lib.v8_detail_count.argtypes = [ctypes.c_void_p]*2+[ctypes.c_size_t]*2+[ctypes.c_void_p]*2
    sender = v8.Sender(1e6)
    sums, counts = np.zeros((PLANS, KINDS)), np.zeros((PLANS, KINDS))
    for rgb in pictures(paths, snow):
        for aspect in SHAPES:
            source = v8.Source(rgb, aspect)
            for plan in range(PLANS):
                lib.v8_detail_count(sender._sender, source._source, aspect, plan,
                                    sums[plan].ctypes.data, counts[plan].ctypes.data)
    file = HERE/'src'/'detail.bin'
    file.write_bytes(settled(table(sums, counts), file.read_bytes()) +
                     bytes(PLANS*8*64*6))
    print(len(paths), 'pictures;', int(counts.sum()), 'numbers')


if __name__ == '__main__':
    last = '--touches' in sys.argv
    given = [name for name in sys.argv[1:] if name != '--touches']+['--snow']
    cut = given.index('--snow')
    (touches if last else main)(given[:cut], [name for name in given[cut:] if name != '--snow'])
