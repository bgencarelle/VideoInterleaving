"""Sweeps for a real scope that add up in the eye.

A sound card has 48,000 points a second, or 800 in a 1/60 s sweep, against
12,288 pixels in a picture. The eye blends roughly the last tenth of a second,
so what counts is several sweeps together. These follow known practice:

* 60 sweeps a second, about where flicker stops being seen;
* raster lines split over two sweeps, as interlaced television did;
* a golden-ratio shift of the points from sweep to sweep, which fills the gaps
  between them evenly however many sweeps are blended;
* for raster and the random walk, error diffusion in time: a fading record of
  the light already drawn, and more time for what is still too dark;
* fusion and mix as whole sweeps of one kind each, never point by point.

Counts are per second or per picture. The card's rate only sets how finely the
beam follows them.
"""
import math

import numpy as np
from numba import njit

from scope_bake import _greedy_nearest_order, prepare_render_grid
from scope_numeric import importance_grid

GOLDEN = 0.6180339887498949
LEVEL = 0.9
SWEEP_HZ = 60
STEPS_HZ = 48_000          # walk steps and, at most, stipple dots a second
MEMORY_SECONDS = 0.1       # how long light already drawn is remembered
REST = 0.7                 # share of the time spent on a dot, not travelling
FIELD_ORDER = {1: (0,), 2: (0, 1), 3: (0, 2, 1), 4: (0, 2, 1, 3)}


@njit(cache=True, nogil=True, fastmath=False)
def _tones(grid, gamma, trim):
    out = np.zeros(grid.shape, np.float64)
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            if grid[r, c] > trim:
                out[r, c] = grid[r, c] ** gamma
    return out


@njit(cache=True, nogil=True, fastmath=False)
def _missing_light(light, seen, samples, fade):
    """What each pixel still lacks, given the light of the last sweeps.

    A twentieth of its plain share is the least any lit pixel gets, so a change
    of picture cannot leave part of the new one undrawn.
    """
    total = have = 0.0
    rows, cols = light.shape
    for r in range(rows):
        for c in range(cols):
            seen[r, c] *= fade
            have += seen[r, c]
            total += light[r, c]
    out = np.zeros((rows, cols), np.float64)
    if total <= 0.0:
        return out
    for r in range(rows):
        for c in range(cols):
            share = light[r, c] / total
            out[r, c] = max(0.05 * samples * share,
                            (have + samples) * share - seen[r, c])
    return out


@njit(cache=True, nogil=True, fastmath=False)
def _remember(points, seen):
    """Add a sweep's light, which the beam sheds all along its way."""
    for i in range(1, len(points)):
        dx = points[i, 0] - points[i - 1, 0]
        dy = points[i, 1] - points[i - 1, 1]
        pieces = int(2.0 * max(abs(dx), abs(dy))) + 1
        for k in range(pieces):
            t = (k + 0.5) / pieces
            seen[int(points[i - 1, 1] + t * dy + 0.5),
                 int(points[i - 1, 0] + t * dx + 0.5)] += 1.0 / pieces


@njit(cache=True, nogil=True, fastmath=False)
def _raster_sweep(light, samples, fields, field, backwards, shift):
    """(column, row) positions along every ``fields``-th line, by brightness."""
    rows, cols = light.shape
    size = 0
    px = np.empty(rows * cols, np.float64)
    py = np.empty(rows * cols, np.float64)
    weight = np.empty(rows * cols, np.float64)
    for r in range(field, rows, fields):
        lit = False
        for k in range(cols):
            c = cols - 1 - k if backwards else k
            if light[r, c] > 0.0:
                px[size], py[size], weight[size] = c, r, light[r, c]
                size += 1
                lit = True
        if lit:
            backwards = not backwards
    out = np.empty((samples, 2), np.float64)
    if size < 2:
        return out[:0]
    total = 0.0
    for i in range(1, size):
        total += 0.5 * (weight[i] + weight[i - 1])
    j, before = 1, 0.0
    span = 0.5 * (weight[1] + weight[0])
    for i in range(samples):
        target = (i + shift) / samples * total
        while j < size - 1 and before + span < target:
            before += span
            j += 1
            span = 0.5 * (weight[j] + weight[j - 1])
        part = min(1.0, max(0.0, (target - before) / max(span, 1e-12)))
        if py[j] != py[j - 1]:
            part = 1.0 if part > 0.5 else 0.0       # no light between lines
        out[i, 0] = px[j - 1] + part * (px[j] - px[j - 1])
        out[i, 1] = py[j - 1] + part * (py[j] - py[j - 1])
    return out


@njit(cache=True, nogil=True, fastmath=False)
def _dots(weight, total, count, shift):
    """Pixels at even shares of the light; ``shift`` picks other pixels."""
    rows, cols = weight.shape
    out = np.empty((count, 2), np.float64)
    size, reached = 0, 0.0
    for r in range(rows):
        for k in range(cols):
            c = k if r % 2 == 0 else cols - 1 - k
            reached += weight[r, c] / total * count
            while size < count and size + shift < reached:
                out[size, 0], out[size, 1] = c, r
                size += 1
    return out[:size]


@njit(cache=True, nogil=True, fastmath=False)
def _rest_on(points, samples, rest, shift):
    """Visit the points in order, resting on each and hurrying between."""
    out = np.empty((samples, 2), np.float64)
    last = len(points) - 1
    for i in range(samples):
        t = (i + shift) / samples * last
        j = min(last, int(t))
        part = min(1.0, max(0.0, (t - j - 0.5) / (1.0 - rest) + 0.5))
        k = min(last, j + 1)
        out[i, 0] = points[j, 0] + part * (points[k, 0] - points[j, 0])
        out[i, 1] = points[j, 1] + part * (points[k, 1] - points[j, 1])
    return out


@njit(cache=True, nogil=True, fastmath=False)
def _walk_step(weight, seen, x, y, reach, rng, cumulative, near, best):
    """The candidate that has had the least light for its brightness."""
    rows, cols = weight.shape
    bx, by = x, y
    for _ in range(8):
        if near:
            nx = int(np.floor(x + rng.normal() * reach + 0.5))
            ny = int(np.floor(y + rng.normal() * reach + 0.5))
            if nx < 0 or nx >= cols or ny < 0 or ny >= rows:
                continue
        else:
            flat = min(len(cumulative) - 1, int(np.searchsorted(
                cumulative, rng.random() * cumulative[-1])))
            nx, ny = flat % cols, flat // cols
        if weight[ny, nx] <= 0.0:
            continue
        # More chance here (an exponential draw) gives exact proportions but
        # brings clumps back, which look worse than this slight extra contrast.
        have = (seen[ny, nx] + 0.3 + 0.7 * rng.random()) / weight[ny, nx]
        if have < best:
            best, bx, by = have, nx, ny
    return bx, by, best


@njit(cache=True, nogil=True, fastmath=False)
def _walk(weight, cumulative, seen, steps, x, y, fade, rng):
    """A random walk that evens out its light as it goes, brighter for more."""
    rows, cols = weight.shape
    given = 0.0
    for r in range(rows):
        for c in range(cols):
            seen[r, c] *= fade
            given += seen[r, c]
    total = cumulative[-1]
    out = np.empty((steps, 2), np.float64)
    since = 0
    for i in range(steps):
        nx, ny, best = _walk_step(weight, seen, x, y, 2.0, rng, cumulative,
                                  True, 1e300)
        since += 1
        if since > 16 and best > 1.5 * (given + i) / total:
            # Everything near has had its share; carry on somewhere else.
            nx, ny, best = _walk_step(weight, seen, nx, ny, 0.0, rng,
                                      cumulative, False, best)
            since = 0
        x, y = nx, ny
        seen[y, x] += 1.0
        out[i, 0], out[i, 1] = x, y
    return out, x, y


@njit(cache=True, nogil=True, fastmath=False)
def _to_beam(points, rows, cols, level):
    scale = 2.0 * level / max(rows, cols)
    out = np.empty((len(points), 2), np.float32)
    for i in range(len(points)):
        out[i, 0] = (points[i, 0] + 0.5 - 0.5 * cols) * scale
        out[i, 1] = (0.5 * rows - points[i, 1] - 0.5) * scale
    return out


@njit(cache=True, nogil=True, fastmath=False)
def _along(path, samples, shift):
    """Even samples of a long path, starting ``shift`` of a sample in."""
    out = np.empty((samples, 2), np.float32)
    for i in range(samples):
        j = min(len(path) - 1, int((i + shift) / samples * len(path)))
        out[i, 0], out[i, 1] = path[j, 0], path[j, 1]
    return out


@njit(cache=True, nogil=True, fastmath=False)
def _running_sum(weight):
    out = np.empty(weight.size, np.float64)
    total = 0.0
    for i, value in enumerate(weight.flat):
        total += value
        out[i] = total
    return out


def fusion_order(components):
    """Whole sweeps in turn; raster, which carries the tone, every other one."""
    others = [c for c in "svd" if c in components]
    if "r" not in components:
        return others or ["v"]
    if not others:
        return ["r"]
    return [c for other in others for c in ("r", other)]


@njit(cache=True, nogil=True, fastmath=False)
def _yt_sweep(light, samples, fields, field, backwards, shift, top, across):
    """One screen of every ``fields``-th picture column for a Y-T scope.

    ``light`` has the picture's columns as rows, left to right in time, and
    height along each. Every column gets equal time. A later field starts half
    a slot later, where its columns belong between the first field's. Returns
    (height, time): the one channel first, and what an XY scope needs with it.
    """
    rows, cols = light.shape
    out = np.empty((samples, 2), np.float32)
    for i in range(samples):
        out[i, 0] = -0.936                      # below the picture
        out[i, 1] = across * (2.0 * (i + 0.5) / samples - 1.0)
    step = samples / (rows + fields - 1)
    slot = fields * step
    for r in range(field, rows, fields):
        total = 0.0
        for c in range(cols):
            total += light[r, c]
        if total <= 0.0:
            continue
        begin = int(r * step + 0.5)
        end = min(samples, int(r * step + slot + 0.5))
        down = (((r - field) // fields) % 2 == 1) != backwards
        cell, before = 0, 0.0
        for k in range(end - begin):
            target = min(0.999999, (k + shift) / slot) * total
            while cell < cols - 1 and before + light[r, cell] <= target:
                before += light[r, cell]
                cell += 1
            part = min(1.0, (target - before) / max(1e-12, light[r, cell]))
            i = end - 1 - k if down else begin + k
            out[i, 0] = top * (2.0 * (cell + part) / cols - 1.0)
    return out


@njit(cache=True, nogil=True, fastmath=False)
def pcm(marker, points, channels):
    """The trigger marker and one sweep as 16-bit samples, X first."""
    first = len(marker)
    out = np.empty((first + len(points), channels), np.int16)
    for i in range(len(out)):
        for c in range(channels):
            if i < first:
                value = min(1.0, max(-1.0, marker[i, c]))
            elif c == 0:                        # below the trigger level
                value = min(0.9, max(-0.98, points[i - first, 0]))
            else:
                value = min(1.0, max(-1.0, points[i - first, 1]))
            out[i, c] = int(round(value * 32767.0))
    return out


def warm():
    """Compile everything before the sound starts; compiling stalls it."""
    luma = np.array([[c / 23 for c in range(24)]] * 32, dtype=np.float32)
    for picture in (luma, luma.astype(np.float64)):
        sweeps = Sweeps()
        for mode in ("raster", "vector", "stochastic", "stipple", "yt"):
            for _ in range(2):
                sweep = sweeps.emit(mode, picture, 64, SWEEP_HZ, key=0, dots=16)
    pcm(sweep[:4], sweep, 2)


class Sweeps:
    """One sweep of any mode; remembers what earlier sweeps drew."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self._count = {}
        self._key = None
        self._made = {}
        self._seen = None
        self._drawn = None          # the raster's light, on its own grid
        self._at = (0, 0)
        self._dot = np.zeros(2)

    def emit(self, mode, luma, samples, sweep_hz, *, key, gamma=2.2, trim=0.02,
             edge_gain=0.0, grid=None, levels=None, dots=800):
        """(samples, 2) float32 beam positions, or None for an empty picture.

        ``key`` names the picture and its settings: what is worked out from
        them once is kept until it changes.
        """
        self._key = (key, trim, edge_gain, grid, levels, luma.shape)
        turn = self._count.get(mode, 0)
        self._count[mode] = (turn + 1) % 1_000_000
        shift = (turn * GOLDEN) % 1.0
        rows, cols = luma.shape
        if mode == "vector":
            return self._vector(luma, samples, shift, trim)
        if mode in ("raster", "yt"):
            made = self._once((mode, gamma), lambda: _tones(
                np.ascontiguousarray(prepare_render_grid(
                    luma, 12_800, trim=trim, levels=levels,
                    grid_rows=grid[0] if grid else None,
                    grid_cols=grid[1] if grid else None,
                    yt_fixed=mode == "yt")[0], dtype=np.float64),
                float(gamma), max(0.0, float(trim))))
            fields = min(4, max(1, round(sweep_hz / 30.0)))
            field = FIELD_ORDER[fields][turn % fields]
            backwards = bool(turn // fields % 2)
            if mode == "yt":
                return _yt_sweep(made, samples, fields, field, backwards,
                                 shift, LEVEL * min(1.0, cols / rows),
                                 LEVEL * min(1.0, rows / cols))
            if self._drawn is None or self._drawn.shape != made.shape:
                self._drawn = np.zeros(made.shape)
            points = _raster_sweep(
                _missing_light(made, self._drawn, samples,
                               math.exp(-1.0 / (sweep_hz * MEMORY_SECONDS))),
                samples, fields, field, backwards, shift)
            _remember(points, self._drawn)
            rows, cols = made.shape
        else:
            made = self._once(("light", gamma), lambda: self._light(
                luma, gamma, trim, edge_gain))
            if made is None:
                return None
            weight, cumulative = made
            if mode == "stipple":
                count = max(8, round(dots * SWEEP_HZ / sweep_hz))
                points = _dots(weight, cumulative[-1], count, shift)
                points = points[_greedy_nearest_order(points, self._dot)]
                self._dot = points[-1].copy()
            else:
                points = self._stochastic(weight, cumulative, sweep_hz)
            # The shift moves the rests as well as the choice of points.
            points = _rest_on(points, samples, REST, (turn * 3 * GOLDEN) % 1.0)
        if len(points) < 2:
            return None
        return _to_beam(points, rows, cols, LEVEL)

    def _once(self, name, make):
        if self._made.get(name, (None,))[0] != self._key:
            self._made[name] = (self._key, make())
        return self._made[name][1]

    @staticmethod
    def _light(luma, gamma, trim, edge_gain):
        weight, mass = importance_grid(
            np.ascontiguousarray(luma, dtype=np.float64), float(gamma),
            float(trim), float(edge_gain), False)
        if weight is None or not mass > 1e-12:
            return None
        weight = np.ascontiguousarray(weight, dtype=np.float64)
        return weight, _running_sum(weight)

    def _stochastic(self, weight, cumulative, sweep_hz):
        if self._seen is None or self._seen.shape != weight.shape:
            self._seen = np.zeros(weight.shape)
            self._at = (weight.shape[1] // 2, weight.shape[0] // 2)
        points, x, y = _walk(
            weight, cumulative, self._seen, max(2, round(STEPS_HZ / sweep_hz)),
            *self._at, math.exp(-1.0 / (sweep_hz * MEMORY_SECONDS)), self.rng)
        self._at = (x, y)
        return points

    def _vector(self, luma, samples, shift, trim):
        from scope_live_renderers import LiveVectorEmitter
        path = self._once("vector", lambda: LiveVectorEmitter(
            STEPS_HZ, 12_800, trim=trim, travel=0.05).emit(luma))
        return None if path is None else _along(
            np.ascontiguousarray(path, dtype=np.float32), samples, shift)
