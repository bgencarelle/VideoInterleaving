"""A received picture as an ordinary image."""
import numpy as np
from PIL import Image


def values_image(values, shapes):
    """An RGB image from a received picture: brightness, then the two colour
    planes, each (rows, columns) of ``shapes``, as values from -1 to 1."""
    values = np.asarray(values, float)
    planes, offset = [], 0
    for rows, cols in shapes:
        count = rows*cols
        pixels = np.uint8(np.clip(np.rint((values[offset:offset+count]+1)*127.5), 0, 255))
        planes.append(Image.fromarray(pixels.reshape(rows, cols)))
        offset += count
    if len(planes) == 1:
        return planes[0].convert('RGB')
    return Image.merge('YCbCr', (planes[0], *[
        plane.resize(planes[0].size, Image.Resampling.BILINEAR)
        for plane in planes[1:]])).convert('RGB')


# 3x5 digits, small enough to read on a 40x48 transmitted image.
