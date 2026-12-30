"""Sweeps for a real scope that add up in the eye.

A sound card has 48,000 points a second, or 800 in a 1/60 s sweep, against
12,288 pixels in a picture. The eye blends roughly the last tenth of a second,
so what counts is several sweeps together. These follow known practice:

* 60 sweeps a second, about where flicker stops being seen;
* raster lines split over a few sweeps, as interlaced television did;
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
HARD_TURN = 12.0            # pixels the beam's step changes by in one sample
LEAST = 4.0                 # samples a line needs to come out straight
REST = 0.7                 # share of the time spent on a dot, not travelling
# One channel: the picture's share of the signal. The rest, above it, is what
# the trigger level has to itself: a sound card blocks DC, so the whole trace
# rides up and down with the picture and the level needs that much room. The
# beam waits REST_BELOW under the picture.
MONO_SPAN = (-0.85, 0.0)
REST_BELOW = 0.06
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
def _worth_drawing(light, samples, least):
    """The light, with every stretch of a line long enough to be drawn.

    With fewer than ``least`` of the ``samples`` the beam cannot follow a line
    and flies about in loops. Of such dim lines only some are drawn, with
    ``least`` samples each, so that together they keep their light. Stretches
    worth less than one sample are left out.
    """
    rows, cols = light.shape
    each = light.sum() / samples            # the light of one sample
    out, owed, kept = light.copy(), 0.5, 0.0
    for r in range(rows):
        first, run = 0, 0.0
        for c in range(cols + 1):
            if c < cols and light[r, c] > 0.0:
                run += light[r, c]
                continue
            if 0.0 < run < least * each:
                gain = 0.0
                if run >= each:
                    owed += run / (least * each)
                    if owed >= 1.0:
                        owed -= 1.0
                        gain = least * each / run
                for k in range(first, c):
                    out[r, k] *= gain
                run *= gain
            kept += run
            first, run = c + 1, 0.0
    return out if kept > 0.5 * light.sum() else light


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
def _remember(points, seen, light):
    """Add a sweep's light, which the beam sheds all along its way: ``light``
    for each point. A little past the edge counts as on it."""
    rows, cols = seen.shape
    for i in range(1, len(points)):
        dx = points[i, 0] - points[i - 1, 0]
        dy = points[i, 1] - points[i - 1, 1]
        pieces = int(2.0 * max(abs(dx), abs(dy))) + 1
        for k in range(pieces):
            t = (k + 0.5) / pieces
            r = int(points[i - 1, 1] + t * dy + 0.5)
            c = int(points[i - 1, 0] + t * dx + 0.5)
            seen[min(rows - 1, max(0, r)),
                 min(cols - 1, max(0, c))] += light / pieces


@njit(cache=True, nogil=True, fastmath=False)
def _round_turns(path):
    """Round off hard turns only. A sound card answers a jump by ringing,
    which draws loops past the edges and beads along them; where the beam is
    slow, which is where the picture is, nothing changes."""
    out = path.copy()
    for i in range(1, len(path) - 1):
        dx = path[i - 1, 0] - 2.0 * path[i, 0] + path[i + 1, 0]
        dy = path[i - 1, 1] - 2.0 * path[i, 1] + path[i + 1, 1]
        part = 0.25 * min(1.0, math.sqrt(dx * dx + dy * dy) / HARD_TURN)
        out[i, 0] += part * dx
        out[i, 1] += part * dy
    return out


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
    return _round_turns(out)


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
def _yt_sweep(light, seen, credit, samples, strokes, phase, shift, backwards,
              fade, margin):
    """One sweep for a Y-T scope: up and down strokes from left to right.

    ``light`` has the picture's columns as rows, left to right in time, and
    height along each. Time moves on at one speed, so a dim column cannot be
    given less of it; instead dim places skip turns, which ``credit`` keeps
    count of, and the beam rests ``margin`` below the picture. ``seen``
    remembers the light, as in the raster. Returns heights in cells, 0 to the
    row length.
    """
    rows, cols = light.shape
    total = np.empty(rows)
    for r in range(rows):
        total[r] = 0.0
        for c in range(cols):
            seen[r, c] *= fade
            total[r] += light[r, c]
    lit = np.sort(total[total > 0.0])
    out = np.full(samples, -margin)
    if len(lit) == 0:
        return out
    full = lit[int(0.55 * (len(lit) - 1))]      # brighter columns take no turns off
    steady = 1.0 / (1.0 - fade)
    weight = np.empty(cols)
    slot = samples / strokes
    down = backwards
    for s in range(-1, strokes + 1):
        begin = int(math.floor((s + phase) * slot + 0.5))
        end = int(math.floor((s + 1 + phase) * slot + 0.5))
        first, last = max(0, begin), min(samples, end)
        length = end - begin
        if first >= last:
            continue
        want = due = 0.0
        for c in range(cols):
            # The stroke slants, so each height is met at its own time.
            along = (c + 0.5) / cols
            if down:
                along = 1.0 - along
            r = min(rows - 1, max(0, int((begin + along * length) / samples * rows)))
            share = light[r, c] * length / full
            due += share
            weight[c] = 0.0
            if share > 0.0:
                near = count = 0.0
                for q in range(max(0, r - 1), min(rows, r + 2)):
                    near += seen[q, c]
                    count += 1.0
                weight[c] = max(0.05 * share,
                                share * steady - near / count * rows / strokes)
            want += weight[c]
        here = min(rows - 1, max(0, int((begin + 0.5 * length) / samples * rows)))
        credit[here] += min(1.0, due / length)
        low, high = max(0, here - 1), min(rows, here + 2)
        saved = 0.0
        for q in range(low, high):
            saved += credit[q]
        if want > 0.0 and saved >= 0.5:
            for q in range(low, high):
                credit[q] -= 1.0 / (high - low)
            cell, before = 0, 0.0
            for k in range(length):
                target = min(0.999999, (k + shift) / length) * want
                while cell < cols - 1 and before + weight[cell] <= target:
                    before += weight[cell]
                    cell += 1
                i = end - 1 - k if down else begin + k
                if 0 <= i < samples:
                    out[i] = cell + min(1.0, (target - before)
                                        / max(1e-12, weight[cell]))
            down = not down
    for i in range(1, samples):                 # light along the way
        r = min(rows - 1, int(i / samples * rows))
        step = out[i] - out[i - 1]
        pieces = int(2.0 * abs(step)) + 1
        for k in range(pieces):
            c = int(math.floor(out[i - 1] + step * (k + 0.5) / pieces))
            if 0 <= c < cols:
                seen[r, c] += 1.0 / pieces
    return out


@njit(cache=True, nogil=True, fastmath=False)
def _against_time(heights, cells, low, high, across):
    """(level, time) samples: the one channel, and what XY needs with it."""
    count = len(heights)
    out = np.empty((count, 2), np.float32)
    for i in range(count):
        out[i, 0] = low + (high - low) * heights[i] / cells
        out[i, 1] = across * (2.0 * (i + 0.5) / count - 1.0)
    return out


@njit(cache=True, nogil=True, fastmath=False)
def mono_screen(sweep, skip):
    """A one-channel sweep as (x, y) on the screen of a Y-T scope that is set
    so that the picture fills it. ``skip`` leaves out the trigger marker."""
    low, high = MONO_SPAN
    out = np.empty((len(sweep) - skip, 2), np.float32)
    for i in range(len(out)):
        out[i, 0] = sweep[skip + i, 1]
        out[i, 1] = LEVEL * (2.0 * (sweep[skip + i, 0] - low) / (high - low) - 1.0)
    return out


@njit(cache=True, nogil=True, fastmath=False)
def pcm(marker, points):
    """The trigger marker and one sweep as 16-bit samples, X first."""
    first = len(marker)
    out = np.empty((first + len(points), 2), np.int16)
    for i in range(len(out)):
        for c in range(2):
            if i < first:
                value = min(1.0, max(-1.0, marker[i, c]))
            elif c == 0:                        # below the trigger level
                value = min(0.9, max(-0.98, points[i - first, 0]))
            else:
                value = min(1.0, max(-1.0, points[i - first, 1]))
            out[i, c] = int(round(value * 32767.0))
    return out


@njit(cache=True, nogil=True, fastmath=False)
def through_card(points):
    """What leaves a sound card: the smooth curve through the samples, up to
    20 kHz at 48 kHz, as four positions for each sample."""
    reach, count = 12, len(points)
    out = np.zeros((4 * count, 2), np.float32)
    for part in range(4):
        taps = np.empty(2 * reach)
        total = 0.0
        for k in range(2 * reach):
            t = k - reach + 1 - part / 4.0
            wave = math.sin(math.pi * 0.833 * t) / (math.pi * t) if t else 0.833
            taps[k] = wave * (0.5 + 0.5 * math.cos(math.pi * t / (reach + 1)))
            total += taps[k]
        for i in range(count):
            for k in range(2 * reach):
                j = min(count - 1, max(0, i + k - reach + 1))
                out[4 * i + part, 0] += points[j, 0] * taps[k] / total
                out[4 * i + part, 1] += points[j, 1] * taps[k] / total
    return out


def warm():
    """Compile everything before the sound starts; compiling stalls it."""
    luma = np.array([[c / 23 for c in range(24)]] * 32, dtype=np.float32)
    for picture in (luma, luma.astype(np.float64)):
        sweeps = Sweeps()
        for mode in ("raster", "vector", "stochastic", "stipple", "yt"):
            for _ in range(2):
                sweep = sweeps.emit(mode, picture, 64, SWEEP_HZ, key=0, dots=16)
    pcm(sweep[:4], sweep)
    through_card(mono_screen(sweep, 0))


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
        self._drawn = None          # the raster's light, on its own grid,
        self._drawn_key = None      # and the picture it is of
        self._column = None         # Y-T: light, and turns saved up
        self._at = (0, 0)
        self._dot = np.zeros(2)

    def emit(self, mode, luma, samples, sweep_hz, *, key, gamma=2.2, trim=0.02,
             edge_gain=0.0, grid=None, levels=None, dots=800, mono=False):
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
            # Each line needs some 24 samples, or the card's smoothing rubs
            # out eyes and mouths: a quarter of the lines a sweep at 48 kHz,
            # half at 96 kHz. Fewer than that and the lines flicker.
            fields = min(4, max(1, round(sweep_hz / 30.0), min(
                round(sweep_hz / 15.0), round(24 * made.shape[0] / samples))))
            field = FIELD_ORDER[fields][turn % fields]
            backwards = bool(turn // fields % 2)
            if mode == "yt":
                return self._one_channel(made, samples, sweep_hz, turn, shift, mono)
            made = self._once((mode, gamma, samples * fields),
                              lambda: _worth_drawing(made, samples * fields, LEAST))
            # A new picture starts afresh: the light of the one before says
            # nothing about this one and would show through it.
            if self._drawn is None or self._drawn_key != self._key:
                self._drawn, self._drawn_key = np.zeros(made.shape), self._key
            points = _raster_sweep(
                _missing_light(made, self._drawn, samples,
                               math.exp(-1.0 / (sweep_hz * MEMORY_SECONDS))),
                samples, fields, field, backwards, shift)
            # Where the light really lands, after the card.
            _remember(through_card(points.astype(np.float32)), self._drawn, 0.25)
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

    def _one_channel(self, light, samples, sweep_hz, turn, shift, mono):
        rows, cols = light.shape
        if self._column is None or self._column[0].shape != light.shape:
            saved = np.array([(r * GOLDEN) % 1.0 - 0.5 for r in range(rows)])
            self._column = (np.zeros(light.shape), saved)
        seen, saved = self._column
        low, high = MONO_SPAN if mono else (-LEVEL, LEVEL)
        # 12 samples a stroke at 48 kHz. A faster card first makes the strokes
        # finer, up to the 96 columns of a bake, and then more exact.
        strokes = int(min(96, max(24, 64 + 16 * math.log2(samples / 800.0))))
        heights = _yt_sweep(
            light, seen, saved, samples, strokes,
            (0.5 * turn + 0.5 * GOLDEN * (turn // 2)) % 1.0, shift,
            bool(turn // 2 % 2), math.exp(-1.0 / (sweep_hz * MEMORY_SECONDS)),
            REST_BELOW * cols / (high - low))
        return _against_time(heights, cols, low, high,
                             LEVEL * min(1.0, rows / cols))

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
