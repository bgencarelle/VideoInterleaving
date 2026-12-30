"""Direct DCT reconstruction of decoded V7 planes at an arbitrary size.

The decoder's planes are band-limited: each is an inverse DCT of a low-
frequency block of coefficients on its coder grid. Displaying one at another
size is then exact by evaluating the same cosine series on the new pixel
grid, which is what padding the spectrum and running a full inverse DCT at
display size computes. Here only the occupied part of the spectrum is
evaluated, as two separable products with cached float32 bases, in one thread
(no FFT or BLAS pools left spinning in a receiver that also plays audio).
"""
from functools import lru_cache
import math

import numpy as np
from PIL import Image
from numba import njit
from scipy.fft import dctn

# Coefficients below this fraction of a plane's largest one are rounding
# residue of the decoder's inverse DCT (float32 planes), not signal.
SUPPORT_RELATIVE_FLOOR = 1e-6


@lru_cache(maxsize=64)
def _basis(size, modes):
    """Orthonormal DCT-II synthesis basis (size x modes), float32."""
    samples = np.arange(size, dtype=np.float64)[:, None]
    orders = np.arange(modes, dtype=np.float64)[None, :]
    basis = np.cos(np.pi*(2*samples+1)*orders/(2*size))*math.sqrt(2.0/size)
    basis[:, 0] /= math.sqrt(2.0)
    basis = np.ascontiguousarray(basis, dtype=np.float32)
    basis.setflags(write=False)
    return basis


@lru_cache(maxsize=64)
def _basis_rows(size, modes):
    rows = np.ascontiguousarray(_basis(size, modes).T)
    rows.setflags(write=False)
    return rows


# Both products below use the symmetry of the DCT basis: an even mode reads the
# same from either end, an odd one changes sign. Even and odd modes are summed
# separately over half the samples and the two ends come from their sum and
# difference, which is half the multiplications.
@njit(cache=True, fastmath=True, nogil=True)
def _add_synthesis(left, coefficients, right_rows, out):
    """``out += left @ coefficients @ right_rows``: ``left`` H x r and
    ``right_rows`` c x W are DCT bases (_basis, _basis_rows)."""
    height, width = out.shape
    rows, cols = coefficients.shape
    half = (width+1)//2
    even_part = np.empty(cols, dtype=np.float32)
    odd_part = np.empty(cols, dtype=np.float32)
    weights = np.empty((2, cols), dtype=np.float32)
    even = np.empty(half, dtype=np.float32)
    odd = np.empty(half, dtype=np.float32)
    for y in range((height+1)//2):
        even_part[:] = 0
        odd_part[:] = 0
        for u in range(rows):
            weight = left[y, u]
            part = odd_part if u & 1 else even_part
            for v in range(cols):
                part[v] += weight*coefficients[u, v]
        for v in range(cols):
            weights[0, v] = even_part[v]+odd_part[v]
            weights[1, v] = even_part[v]-odd_part[v]
        for end in range(2):
            line = y if end == 0 else height-1-y
            if end == 1 and line == y:
                break
            even[:] = 0
            odd[:] = 0
            v = 0
            # Four modes at a time: each half row is read and written less.
            while v+4 <= cols:
                a0 = weights[end, v]
                a1 = weights[end, v+1]
                a2 = weights[end, v+2]
                a3 = weights[end, v+3]
                r0 = right_rows[v]
                r1 = right_rows[v+1]
                r2 = right_rows[v+2]
                r3 = right_rows[v+3]
                for x in range(half):
                    even[x] += a0*r0[x]+a2*r2[x]
                    odd[x] += a1*r1[x]+a3*r3[x]
                v += 4
            while v < cols:
                weight = weights[end, v]
                basis_row = right_rows[v]
                part = odd if v & 1 else even
                for x in range(half):
                    part[x] += weight*basis_row[x]
                v += 1
            row = out[line]
            for x in range(half):
                row[x] += even[x]+odd[x]
            for x in range(half, width):
                row[x] += even[width-1-x]-odd[width-1-x]


@njit(cache=True, fastmath=True, nogil=True)
def _analyse(left, plane, right_rows, coefficients):
    """``coefficients = left.T @ plane @ right_rows.T`` for DCT bases."""
    height, width = plane.shape
    rows, cols = coefficients.shape
    half = width//2
    total = np.empty(half, dtype=np.float32)
    difference = np.empty(half, dtype=np.float32)
    partial = np.empty((height, cols), dtype=np.float32)
    for y in range(height):
        row = plane[y]
        for x in range(half):
            total[x] = row[x]+row[width-1-x]
            difference[x] = row[x]-row[width-1-x]
        for v in range(cols):
            basis_row = right_rows[v]
            folded = difference if v & 1 else total
            value = np.float32(0)
            for x in range(half):
                value += folded[x]*basis_row[x]
            if width & 1:
                value += row[half]*basis_row[half]
            partial[y, v] = value
    coefficients[:, :] = 0
    even = np.empty(cols, dtype=np.float32)
    odd = np.empty(cols, dtype=np.float32)
    for y in range((height+1)//2):
        other = height-1-y
        for v in range(cols):
            if other == y:
                even[v] = odd[v] = partial[y, v]
            else:
                even[v] = partial[y, v]+partial[other, v]
                odd[v] = partial[y, v]-partial[other, v]
        for u in range(rows):
            weight = left[y, u]
            folded = odd if u & 1 else even
            for v in range(cols):
                coefficients[u, v] += weight*folded[v]


@njit(cache=True, fastmath=True, nogil=True)
def _synthesize(left, coefficients, right_rows):
    """``left @ coefficients @ right_rows`` for DCT bases, as a new plane."""
    out = np.zeros((left.shape[0], right_rows.shape[1]), dtype=np.float32)
    _add_synthesis(left, coefficients, right_rows, out)
    return out


def spectral_support(coefficients, floor=SUPPORT_RELATIVE_FLOOR):
    """Rows and columns that hold every coefficient above the floor."""
    magnitude = np.abs(coefficients)
    peak = float(magnitude.max(initial=0.0))
    if peak == 0.0:
        return 1, 1
    occupied = magnitude > peak*floor
    rows = int(np.flatnonzero(occupied.any(axis=1))[-1])+1
    cols = int(np.flatnonzero(occupied.any(axis=0))[-1])+1
    return rows, cols


def reconstruct_plane(plane, target_shape):
    """Evaluate a decoded plane's DCT series on a target_shape pixel grid.

    Equivalent to zero-padding (or truncating) the plane's orthonormal DCT
    to the target size, scaling by sqrt(target area / source area) and
    inverse transforming there.
    """
    plane = np.asarray(plane, dtype=np.float64)
    if plane.ndim != 2 or min(plane.shape) <= 0:
        raise ValueError('DCT reconstruction needs a non-empty 2-D plane')
    target_height, target_width = (int(value) for value in target_shape)
    if target_height <= 0 or target_width <= 0:
        raise ValueError('target dimensions must be positive')
    source_height, source_width = plane.shape
    coefficients = dctn(plane, norm='ortho')
    rows, cols = spectral_support(coefficients)
    rows = min(rows, target_height)
    cols = min(cols, target_width)
    block = coefficients[:rows, :cols]*math.sqrt(
        (target_height*target_width)/(source_height*source_width))
    return _synthesize(_basis(target_height, rows),
                       np.ascontiguousarray(block, dtype=np.float32),
                       _basis_rows(target_width, cols))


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
    """The brightness of a picture of pixels (V8's) without the faint halos
    beside its strong edges."""
    f = np.float32
    return _without_halos(np.ascontiguousarray(luma, dtype=f), f(HALO_FLOOR),
                          f(HALO_SHARE), f(HALO_WEIGHT))


def reconstruct_pixels(plane, target_shape):
    """``reconstruct_plane`` for a picture made of pixels (V8's). On the
    cosine grid its hard edges ring as a mesh across the whole picture, so
    this uses a filter with a short reach (Lanczos), held between the received
    pixels: edges stay sharp and flat parts stay flat."""
    plane = np.ascontiguousarray(plane, dtype=np.float32)
    height, width = (int(value) for value in target_shape)
    out = np.array(Image.fromarray(plane).resize(
        (width, height), Image.Resampling.LANCZOS), dtype=np.float32, order='C')
    _hold(out, plane)
    return out


def viewport_shapes(plane_shapes, viewport_size):
    """Luma at the viewport's (width, height); chroma at the same scale."""
    target_width, target_height = (int(value) for value in viewport_size)
    if target_width <= 0 or target_height <= 0:
        raise ValueError('viewport dimensions must be positive')
    luma_height, luma_width = plane_shapes[0]
    scale_x = target_width/luma_width
    scale_y = target_height/luma_height
    return ((target_height, target_width),) + tuple(
        (max(1, round(rows*scale_y)), max(1, round(cols*scale_x)))
        for rows, cols in plane_shapes[1:])


def reconstruct_planes(planes, viewport_size):
    """Decoded Y[/Cb/Cr] planes straight to a viewport-size display."""
    shapes = tuple(np.shape(plane) for plane in planes)
    return tuple(reconstruct_plane(plane, shape) for plane, shape in zip(
        planes, viewport_shapes(shapes, viewport_size)))


# ------------------------------------------------------------- edge-consistent
# Consistent reconstruction (Gerchberg-Papoulis with a total-variation prior):
# the receiver looks for the picture with the sharpest, flattest regions whose
# DCT still equals exactly the coefficients it received. It alternates a short
# Chambolle TV (ROF) denoise, the black/white clip, and putting the received
# coefficients back, on a working grid EDGE_FACTOR times the coder grid. The
# transmitted information is unchanged; the missing high frequencies are filled
# in to suit flat-shaded pictures (ringing and the dotted ripple go away, edges
# sharpen). The default works on the coder grid itself with four rounds (about
# 1.4 ms per picture); EDGE_HIGH works at twice the grid (about 4 ms) for a
# little more. Real modem with luma adjustment, clean channel, SSIMULACRA2 over
# no reconstruction (cartoon / robot+test card / photos): default +2.7 / +1.2
# / +1.6, high +3.1 / +1.4 / +2.7.
EDGE_FACTOR = 1
EDGE_ROUNDS = 4
EDGE_HIGH = {'factor': 2, 'rounds': 4}
# Chambolle iterations per round (warm-started). Two measure the same as ten
# through the real modem (clean cartoon / robot+card / photos +2.2 / +1.2 /
# +2.3 against +2.2 / +1.2 / +1.9 at 75 % strength) for a third less time.
EDGE_INNER = 2
EDGE_WEIGHT = .05               # TV strength (code units; values span [-1, 1])


@njit(cache=True, fastmath=True, nogil=True)
def _divergence(px, py, out):
    """out = div p (backward differences; Chambolle's discretisation)."""
    height, width = px.shape
    for i in range(height):
        out[i, 0] = -px[i, 0]
        for j in range(1, width):
            out[i, j] = px[i, j-1]-px[i, j]
    for j in range(width):
        out[0, j] -= py[0, j]
    for i in range(1, height):
        for j in range(width):
            out[i, j] += py[i-1, j]-py[i, j]


@njit(cache=True, fastmath=True, nogil=True)
def _edge_rounds(x, values, known, analysis, synthesis_rows, rounds, inner,
                 weight, trust, room):
    """In place: ``rounds`` of TV prox + clip + data consistency on ``x``.

    ``analysis`` is H x r (orthonormal DCT basis columns), ``synthesis_rows``
    c x W; ``values``/``known`` are the r x c received block (scaled to the
    working grid) and its mask. ``room`` (r x c) is how far each received
    coefficient may lie from its value: 0 puts it back exactly, more lets
    the picture keep any value within that distance. Single thread; inner
    loops run over contiguous rows so they vectorise.
    """
    height, width = x.shape
    rows, cols = values.shape
    px = np.zeros((height, width), dtype=np.float32)
    py = np.zeros((height, width), dtype=np.float32)
    out = np.empty((height, width), dtype=np.float32)
    gx = np.empty(width, dtype=np.float32)
    gy = np.empty(width, dtype=np.float32)
    coefficients = np.empty((rows, cols), dtype=np.float32)
    tau = np.float32(.25)
    scale = tau/np.float32(weight)
    one = np.float32(1)
    for _ in range(rounds):
        # Chambolle's dual iteration for min |grad u| + |u - x|^2/(2 weight).
        for _ in range(inner):
            _divergence(px, py, out)
            for i in range(height):
                for j in range(width):
                    out[i, j] += x[i, j]
            for i in range(height):
                for j in range(width-1):
                    gx[j] = out[i, j+1]-out[i, j]
                gx[width-1] = 0
                if i < height-1:
                    for j in range(width):
                        gy[j] = out[i+1, j]-out[i, j]
                else:
                    for j in range(width):
                        gy[j] = 0
                for j in range(width):
                    norm = one+scale*np.sqrt(gx[j]*gx[j]+gy[j]*gy[j])
                    px[i, j] = (px[i, j]-tau*gx[j])/norm
                    py[i, j] = (py[i, j]-tau*gy[j])/norm
        # The TV result, clipped to the displayable range.
        _divergence(px, py, out)
        for i in range(height):
            for j in range(width):
                x[i, j] = min(one, max(-one, x[i, j]+out[i, j]))
        # Put the received coefficients back: x += synthesis(known * (values -
        # analysis(x))).
        _analyse(analysis, x, synthesis_rows, coefficients)
        for u in range(rows):
            for v in range(cols):
                if known[u, v]:
                    # Back inside what was received: exactly the value, or
                    # the nearest point of its bounds.
                    seen = coefficients[u, v]
                    target = min(max(seen, values[u, v]-room[u, v]),
                                 values[u, v]+room[u, v])
                    coefficients[u, v] = np.float32(trust)*(target-seen)
                else:
                    coefficients[u, v] = np.float32(0)
        _add_synthesis(analysis, coefficients, synthesis_rows, x)
    return x


def edge_consistent_plane(plane, factor=EDGE_FACTOR, rounds=EDGE_ROUNDS,
                          inner=EDGE_INNER, weight=EDGE_WEIGHT, trust=1.0,
                          strength=1.0, room=None):
    """A decoded plane rebuilt ``factor`` times larger by consistent
    reconstruction (see above). The received coefficients are those of the
    plane's spectral support above the rounding floor; their values are kept
    exactly. ``strength`` (0 to 1) mixes the result with the plain
    reconstruction: both hold the received coefficients, so every mix does
    too; lower values keep more of the natural texture and more of the
    ripple. Returns float32, ``factor`` x the plane's shape.

    ``room`` is what the decoder knows about the plane's coefficients, when
    it says: a plane-shaped array, infinite where a coefficient was not
    sent and otherwise how far the true value may lie from the decoded one
    (0: exact; half a stair for a nested-fold host). Which coefficients
    were received is then taken from it instead of guessed from the values,
    and each is held within its bounds instead of at its value."""
    plane = np.asarray(plane, dtype=np.float64)
    if plane.ndim != 2 or min(plane.shape) <= 0:
        raise ValueError('edge reconstruction needs a non-empty 2-D plane')
    factor = int(factor)
    if factor < 1:
        raise ValueError('edge reconstruction factor must be at least 1')
    source_height, source_width = plane.shape
    height, width = source_height*factor, source_width*factor
    coefficients = dctn(plane, norm='ortho')
    if room is not None:
        room = np.asarray(room, dtype=np.float64)
        if room.shape != plane.shape:
            raise ValueError('coefficient room must have the plane\'s shape')
        sent = np.isfinite(room)
        rows = int(np.nonzero(sent.any(axis=1))[0][-1])+1 if sent.any() else 1
        cols = int(np.nonzero(sent.any(axis=0))[0][-1])+1 if sent.any() else 1
        block = coefficients[:rows, :cols]
        known = np.ascontiguousarray(sent[:rows, :cols])
        bounds = np.ascontiguousarray(
            np.where(known, room[:rows, :cols], 0.0)*factor, dtype=np.float32)
    else:
        rows, cols = spectral_support(coefficients)
        block = coefficients[:rows, :cols]
        peak = float(np.abs(coefficients).max(initial=0.0))
        known = np.abs(block) > peak*SUPPORT_RELATIVE_FLOOR
        bounds = np.zeros((rows, cols), dtype=np.float32)
    values = np.ascontiguousarray(block*factor, dtype=np.float32)
    analysis = _basis(height, rows)
    synthesis_rows = _basis_rows(width, cols)
    strength = float(strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError('edge reconstruction strength must be from 0 to 1')
    x = _synthesize(analysis, np.where(known, values, 0).astype(np.float32),
                    synthesis_rows)
    if strength == 0.0:
        return x
    plain = x.copy() if strength < 1.0 else None
    x = _edge_rounds(x, values, np.ascontiguousarray(known), analysis,
                     synthesis_rows, int(rounds), int(inner), float(weight),
                     float(trust), bounds)
    if plain is not None:
        x *= np.float32(strength)
        plain *= np.float32(1.0-strength)
        x += plain
    return x



# ---------------------------------------------------------------- guided chroma
# The wire carries colour at half the luma resolution per axis, so colour
# edges are twice as soft as the brightness edges they belong to and bleed
# across them. Within a small neighbourhood colour is close to a linear
# function of brightness, and that relation can be measured in the band both
# planes were sent in. Applying it to the full-band luma predicts the chroma
# detail that was not sent (the guided filter used for joint upsampling; the
# same idea as a codec's chroma-from-luma, here without side information).
# Every received chroma coefficient is then put back exactly, so only
# coefficients the wire did not carry are filled in. The slope is scaled by
# the local squared correlation of the two planes: where colour does not
# follow brightness (fabric folds, shading) nothing is carried over, which
# is what keeps photographs from getting worse. Clean channel, nine pictures
# at their own layouts, against the source: aspect-fold-500 chroma PSNR
# +0.43 dB (every picture +0.1 to +1.4), mean CIEDE2000 -0.22;
# aspect-mono-500 +0.28 dB (+0.03 to +1.2), -0.20.
CHROMA_RADIUS = 3               # neighbourhood half-width, luma grid samples
CHROMA_EPSILON = 3e-3           # luma variance (code units^2) below which
#                                 the relation is not trusted
CHROMA_GAIN_LIMIT = .5          # largest |d chroma / d luma|


@njit(cache=True, fastmath=True, nogil=True)
def _box_mean(values, radius, padded, sums, out):
    """Mean over a (2 radius + 1) square, edge samples repeated outward."""
    height, width = values.shape
    size = 2*radius+1
    for i in range(height):
        for j in range(radius):
            padded[i, j] = values[i, 0]
            padded[i, radius+width+j] = values[i, width-1]
        for j in range(width):
            padded[i, radius+j] = values[i, j]
    scale = np.float32(1.0/(size*size))
    sums[:] = 0
    for i in range(-radius, radius+1):
        row = padded[min(max(i, 0), height-1)]
        for j in range(width+2*radius):
            sums[j] += row[j]
    for i in range(height):
        line = out[i]
        line[:] = 0
        for k in range(size):
            for j in range(width):
                line[j] += sums[j+k]
        for j in range(width):
            line[j] *= scale
        leaving = padded[max(i-radius, 0)]
        entering = padded[min(i+radius+1, height-1)]
        for j in range(width+2*radius):
            sums[j] += entering[j]-leaving[j]


@njit(cache=True, fastmath=True, nogil=True)
def _guided_chroma(luma, received, known, left, right_rows, radius, epsilon,
                   gain_limit):
    """guided_chroma_plane on the r x c block the wire carried."""
    height, width = luma.shape
    rows, cols = received.shape
    coefficients = np.empty((rows, cols), dtype=np.float32)
    plain = np.zeros((height, width), dtype=np.float32)
    _add_synthesis(left, received, right_rows, plain)
    # Luma limited to the same coefficients: the band both planes share.
    _analyse(left, luma, right_rows, coefficients)
    for u in range(rows):
        for v in range(cols):
            if not known[u, v]:
                coefficients[u, v] = 0
    band = np.zeros((height, width), dtype=np.float32)
    _add_synthesis(left, coefficients, right_rows, band)
    padded = np.empty((height, width+2*radius), dtype=np.float32)
    sums = np.empty(width+2*radius, dtype=np.float32)
    product = np.empty((height, width), dtype=np.float32)
    mean_luma = np.empty((height, width), dtype=np.float32)
    mean_chroma = np.empty((height, width), dtype=np.float32)
    variance = np.empty((height, width), dtype=np.float32)
    chroma_variance = np.empty((height, width), dtype=np.float32)
    covariance = np.empty((height, width), dtype=np.float32)
    _box_mean(band, radius, padded, sums, mean_luma)
    _box_mean(plain, radius, padded, sums, mean_chroma)
    for i in range(height):
        for j in range(width):
            product[i, j] = band[i, j]*band[i, j]
    _box_mean(product, radius, padded, sums, variance)
    for i in range(height):
        for j in range(width):
            product[i, j] = plain[i, j]*plain[i, j]
    _box_mean(product, radius, padded, sums, chroma_variance)
    for i in range(height):
        for j in range(width):
            product[i, j] = band[i, j]*plain[i, j]
    _box_mean(product, radius, padded, sums, covariance)
    eps = np.float32(epsilon)
    chroma_eps = np.float32(.25*epsilon)
    limit = np.float32(gain_limit)
    one = np.float32(1)
    slope = product
    for i in range(height):
        for j in range(width):
            together = covariance[i, j]-mean_luma[i, j]*mean_chroma[i, j]
            spread = variance[i, j]-mean_luma[i, j]*mean_luma[i, j]+eps
            colour = (chroma_variance[i, j] -
                      mean_chroma[i, j]*mean_chroma[i, j]+chroma_eps)
            gain = min(limit, max(-limit, together/spread))
            slope[i, j] = gain*min(one, together*together/(spread*colour))
    _box_mean(slope, radius, padded, sums, variance)
    # Only the luma detail outside the shared band is carried over, and only
    # into coefficients the wire did not carry: flat luma, or a slope of
    # zero, returns the chroma exactly as sent.
    detail = product
    for i in range(height):
        for j in range(width):
            detail[i, j] = variance[i, j]*(luma[i, j]-band[i, j])
            plain[i, j] += detail[i, j]
    _analyse(left, detail, right_rows, coefficients)
    for u in range(rows):
        for v in range(cols):
            coefficients[u, v] = (-coefficients[u, v] if known[u, v]
                                  else np.float32(0))
    _add_synthesis(left, coefficients, right_rows, plain)
    return plain


def guided_chroma_plane(luma, chroma, radius=CHROMA_RADIUS,
                        epsilon=CHROMA_EPSILON, gain_limit=CHROMA_GAIN_LIMIT):
    """A decoded chroma plane rebuilt on the luma plane's grid with detail
    predicted from luma. Its DCT equals the received chroma coefficients
    wherever the wire carried one. Returns float32, the luma plane's shape."""
    luma = np.ascontiguousarray(luma, dtype=np.float32)
    chroma = np.asarray(chroma, dtype=np.float64)
    if luma.ndim != 2 or chroma.ndim != 2 or min(chroma.shape) <= 0:
        raise ValueError('guided chroma needs non-empty 2-D planes')
    height, width = luma.shape
    if chroma.shape[0] > height or chroma.shape[1] > width:
        raise ValueError('the chroma plane must not exceed the luma plane')
    coefficients = dctn(chroma, norm='ortho')
    rows, cols = spectral_support(coefficients)
    peak = float(np.abs(coefficients).max(initial=0.0))
    block = coefficients[:rows, :cols]
    known = np.abs(block) > peak*SUPPORT_RELATIVE_FLOOR
    received = np.where(known, block, 0.0)*math.sqrt(
        (height*width)/(chroma.shape[0]*chroma.shape[1]))
    return _guided_chroma(
        luma, np.ascontiguousarray(received, dtype=np.float32),
        np.ascontiguousarray(known), _basis(height, rows),
        _basis_rows(width, cols), int(radius), float(epsilon),
        float(gain_limit))
