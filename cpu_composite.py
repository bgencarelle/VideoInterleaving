"""Compiled layer blending for renderer.composite_cpu."""
import numpy as np
from numba import njit


@njit(cache=True, nogil=True, fastmath=False)
def blend_layer(target, source, alpha):
    """Blend ``source`` over ``target`` in place with an 8-bit ``alpha``.

    ``(source*alpha + target*(255-alpha)) // 255`` on every pixel. Alpha 0
    leaves the target as it was, so no pixel has to be selected or skipped:
    in the real layers nearly all of them are covered.
    """
    for y in range(target.shape[0]):
        for x in range(target.shape[1]):
            a = np.uint32(alpha[y, x])
            b = np.uint32(255) - a
            for c in range(3):
                target[y, x, c] = np.uint8(
                    (np.uint32(source[y, x, c])*a +
                     np.uint32(target[y, x, c])*b) // np.uint32(255))


def warmup():
    """Compile for side-by-side layers, before the first frame is due."""
    sbs = np.zeros((2, 4, 3), np.uint8)
    blend_layer(np.zeros((2, 2, 3), np.uint8), sbs[:, :2], sbs[:, 2:, 0])
