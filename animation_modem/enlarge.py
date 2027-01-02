"""Enlarging a received picture for the screen, without rings or halos."""
import numpy as np
from PIL import Image
from numba import njit


@njit(cache=True, fastmath=True, nogil=True)
def _hold(out, plane):
    """Keep each enlarged sample between the darkest and brightest of the
    received pixels around it."""
    rows, cols = plane.shape
    height, width = out.shape
    low = np.empty((rows, cols), np.float32)
    high = np.empty((rows, cols), np.float32)
    for y in range(rows):
        for x in range(cols):
            a = b = plane[y, x]
            for j in range(max(0, y-1), min(rows, y+2)):
                for i in range(max(0, x-1), min(cols, x+2)):
                    a = min(a, plane[j, i])
                    b = max(b, plane[j, i])
            low[y, x], high[y, x] = a, b
    left = np.empty(width, np.int64)
    right = np.empty(width, np.int64)
    part = np.empty(width, np.float32)
    for x in range(width):
        at = min(max((x+.5)*cols/width-.5, 0.), cols-1.)
        left[x] = int(at)
        right[x] = min(left[x]+1, cols-1)
        part[x] = at-left[x]
    for y in range(height):
        at = min(max((y+.5)*rows/height-.5, 0.), rows-1.)
        top = int(at)
        under = min(top+1, rows-1)
        v = np.float32(at-top)
        for x in range(width):
            i, j, u = left[x], right[x], part[x]
            a = ((low[top, i]*(1-u)+low[top, j]*u)*(1-v) +
                 (low[under, i]*(1-u)+low[under, j]*u)*v)
            b = ((high[top, i]*(1-u)+high[top, j]*u)*(1-v) +
                 (high[under, i]*(1-u)+high[under, j]*u)*v)
            out[y, x] = min(max(out[y, x], a), b)


# Beside a strong edge, what a coder adds shows as a faint halo. A pixel is evened
# out with its neighbours there, but only with those that differ little compared
# with that edge. Everywhere else (faces, texture) nothing is touched.
HALO_FLOOR = 40/127.5      # weaker edges have no visible halo
HALO_SHARE = .2            # "differs little": this share of the edge above that
HALO_WEIGHT = .5           # of each such neighbour


@njit(cache=True, fastmath=True, nogil=True)
def _edges(plane, reach):
    """Brightest minus darkest pixel around each one."""
    rows, cols = plane.shape
    low = np.empty((rows, cols), np.float32)
    high = np.empty((rows, cols), np.float32)
    out = np.empty((rows, cols), np.float32)
    for y in range(rows):
        for x in range(cols):
            a = b = plane[y, x]
            for i in range(max(0, x-reach), min(cols, x+reach+1)):
                a = min(a, plane[y, i])
                b = max(b, plane[y, i])
            low[y, x], high[y, x] = a, b
    for y in range(rows):
        for x in range(cols):
            a, b = low[y, x], high[y, x]
            for j in range(max(0, y-reach), min(rows, y+reach+1)):
                a = min(a, low[j, x])
                b = max(b, high[j, x])
            out[y, x] = b-a
    return out


@njit(cache=True, fastmath=True, nogil=True)
def _without_halos(luma, floor, share, weight):
    edge = _edges(luma, 3)
    rows, cols = luma.shape
    out = luma.copy()
    for y in range(rows):
        for x in range(cols):
            limit = share*(edge[y, x]-floor)
            if limit <= 0:
                continue
            here = luma[y, x]
            part = 1/(limit*limit)
            total, moved = np.float32(1), np.float32(0)
            for j in range(max(0, y-2), min(rows, y+3)):
                for i in range(max(0, x-2), min(cols, x+3)):
                    away = luma[j, i]-here
                    near = 1-away*away*part
                    if near > 0 and (i != x or j != y):
                        near *= near*weight
                        total += near
                        moved += near*away
            out[y, x] = here+moved/total
    return out


def without_halos(luma):
    """The brightness of a received picture without the faint halos beside its
    strong edges."""
    f = np.float32
    return _without_halos(np.ascontiguousarray(luma, dtype=f), f(HALO_FLOOR),
                          f(HALO_SHARE), f(HALO_WEIGHT))


def reconstruct_pixels(plane, target_shape):
    """One plane of a received picture on a larger pixel grid: a filter with a
    short reach (Lanczos), held between the received pixels, so edges stay sharp
    and flat parts stay flat."""
    plane = np.ascontiguousarray(plane, dtype=np.float32)
    height, width = (int(value) for value in target_shape)
    if plane.shape == (height, width):
        return plane.copy()
    out = np.array(Image.fromarray(plane).resize(
        (width, height), Image.Resampling.LANCZOS), dtype=np.float32, order='C')
    _hold(out, plane)
    return out
