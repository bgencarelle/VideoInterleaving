"""Whole pictures of any scope mode for the web page, drawn on demand.

A sound card sets how many points a trace may have; at 96 kHz and 30 traces a
second that is 3200, against the 12,288 pixels of a baked picture. A web page
has no such limit, so these draw one complete trace per picture with as many
points as the bake has detail for, using the same emitters as the scope
output. Settings that only serve a real scope (trigger, border, sweep,
fields, filters, AC compensation) do not apply here.
"""
import threading
import time
from collections import namedtuple

import numpy as np
from numba import njit

from scope_bake import (StippleEmitter, StochasticEmitter, TraceEmitter,
                        calibrate, composite_luma, prepare_render_grid)
from scope_live_renderers import LiveVectorEmitter
from scope_numeric import luma_bytes, scale_float32
from scope_out import LEVEL, mirror_frame

MODES = ("raster", "vector", "stochastic", "stipple", "fusion", "mix", "yt")

# Fusion and mix are whole passes of the others, one after another.
PASSES = {
    "raster": (("raster", 25_600),),
    "vector": (("vector", 12_800),),
    "stochastic": (("stochastic", 38_400),),
    "stipple": (("stipple", 19_200),),
    "fusion": (("vector", 6_400), ("raster", 25_600), ("stochastic", 12_800)),
    "mix": (("vector", 6_400), ("raster", 12_800), ("stochastic", 9_600),
            ("stipple", 9_600)),
    "yt": (("yt", 25_600),),
}
STIPPLE_DOTS = 4_096
# Beam width on a 512 px picture. The tone modes need neighbouring rows of the
# bake (4 px apart) to meet; lines should stay thin.
BEAM = {"raster": 2.2, "vector": 0.8, "stochastic": 1.6, "stipple": 1.6,
        "fusion": 1.4, "mix": 1.2, "yt": 2.2}
NOMINAL_RATE = 15            # only relates the emitters' clocks to a picture

Tuning = namedtuple("Tuning", "gamma walk_gamma trim edge_gain invert rotation mirror")
Frame = namedtuple("Frame", "main floating index key tuning at")


def frame_luma(frame, raw, yt=False):
    """The picture's brightness as the output sweeps it.

    A Y-T scope shows one channel against time: the rows of the raster run
    left to right and the position along a row is height. ``yt`` turns the
    picture a further quarter clockwise, so that it stands upright there.
    """
    luma = composite_luma(frame.main, frame.index, frame.floating, frame.index,
                          raw=raw, invert=frame.tuning.invert)
    if luma is not None and frame.tuning.rotation:
        luma = np.ascontiguousarray(np.rot90(luma, frame.tuning.rotation // 90))
    if luma is not None and yt:
        # The mirror goes first: after the turn, left and right are in time.
        if frame.tuning.mirror:
            luma = luma[:, ::-1]
        luma = np.ascontiguousarray(np.rot90(luma, -1))
    return luma


@njit(cache=True, nogil=True, fastmath=False)
def _yt_sweep(grid, samples, gamma, trim, width, height):
    """One sweep of a Y-T screen: each row of the grid is a column of the
    picture, drawn upwards in its own equal share of the time.

    A column lights the screen for as long as it is bright and spends the rest
    of its share below the screen, so dark columns stay dark.
    """
    rows, cols = grid.shape
    weight = np.zeros((rows, cols), np.float64)
    most = 0.0
    for r in range(rows):
        total = 0.0
        for c in range(cols):
            if grid[r, c] > trim:
                weight[r, c] = grid[r, c] ** gamma
                total += weight[r, c]
        most = max(most, total)
    share = samples // rows
    out = np.empty((share * rows, 2), np.float32)
    for r in range(rows):
        total = 0.0
        for c in range(cols):
            total += weight[r, c]
        cell, before = 0, 0.0
        for k in range(share):
            i = r * share + k
            out[i, 0] = width * (2.0 * (i + 0.5) / len(out) - 1.0)
            light = most * (k + 0.5) / share - 0.5 * (most - total)
            if light <= 0.0 or light >= total:
                out[i, 1] = -1.5
                continue
            while cell < cols - 1 and before + weight[r, cell] <= light:
                before += weight[r, cell]
                cell += 1
            part = (light - before) / weight[r, cell]
            out[i, 1] = height * (2.0 * (cell + min(1.0, part)) / cols - 1.0)
    return out


class ModePicture:
    """Draws one mode; keeps the walk and the fixed tone between pictures."""

    def __init__(self, mode, main_libs, float_libs, tuning):
        self.mode, self.tuning = mode, tuning
        self.beam = BEAM[mode]
        self.emitters = []
        for name, points in PASSES[mode]:
            rate = points * NOMINAL_RATE
            if name in ("raster", "yt"):
                cal = calibrate(main_libs, float_libs, points,
                                trim=tuning.trim, invert=tuning.invert)
                grid = (cal["grid_rows"], cal["grid_cols"]) if cal else None
                turned = bool(tuning.rotation % 180) != (name == "yt")
                emitter = TraceEmitter(
                    rate, points, gamma=tuning.gamma, trim=tuning.trim,
                    grid=(grid[::-1] if grid and turned else grid),
                    levels=cal.get("levels"))
            elif name == "vector":
                emitter = LiveVectorEmitter(rate, points, trim=tuning.trim,
                                            travel=0.05)
            elif name == "stochastic":
                # A step per point, and enough fresh starts to reach every
                # bright region within the one picture.
                emitter = StochasticEmitter(
                    rate, points, gamma=tuning.walk_gamma, trim=tuning.trim,
                    edge_gain=tuning.edge_gain, walk_hz=rate,
                    reseed_ms=1000.0 * 160 / rate)
            else:
                emitter = StippleEmitter(
                    rate, points, points=min(STIPPLE_DOTS, points // 3),
                    gamma=tuning.walk_gamma, trim=tuning.trim,
                    edge_gain=tuning.edge_gain)
            self.emitters.append((name, emitter))

    def _draw_against_time(self, frame):
        luma = frame_luma(frame, raw=False, yt=True)
        if luma is None:
            return None
        sizes = self.emitters[0][1]          # the raster's own grid and tone
        rows, cols = sizes.grid or (None, None)
        grid = prepare_render_grid(luma, sizes.n, grid_rows=rows, grid_cols=cols,
                                   trim=sizes.trim, levels=sizes.levels,
                                   yt_fixed=True)[0]
        columns, across = luma.shape
        return _yt_sweep(np.ascontiguousarray(grid, dtype=np.float64), sizes.n,
                         float(sizes.gamma), max(0.0, float(sizes.trim)),
                         min(1.0, columns / across), min(1.0, across / columns))

    def draw(self, frame):
        """(n, 2) float32 beam positions; +-1 is the edge of the picture."""
        if self.mode == "yt":
            return self._draw_against_time(frame)
        traces, lumas = [], {}
        for name, emitter in self.emitters:
            raw = name != "raster"
            if raw not in lumas:
                lumas[raw] = frame_luma(frame, raw)
            trace = None if lumas[raw] is None else emitter.emit(lumas[raw])
            if trace is not None and len(trace):
                traces.append(np.asarray(trace, dtype=np.float32))
        if not traces:
            return None
        trace = traces[0] if len(traces) == 1 else np.concatenate(traces)
        return scale_float32(mirror_frame(trace, frame.tuning.mirror), 1.0 / LEVEL)


class PictureSource:
    """What the display loop is showing now, for web viewers to draw from.

    The loop offers the current picture; request threads draw it. ``want``
    keeps the loop choosing pictures while somebody watches, without making
    it produce a trace.
    """

    def __init__(self, main_libs, float_libs, mode, wake=None):
        self.libraries = (main_libs, float_libs)
        self.mode = mode if mode in MODES else "raster"
        self._wake = wake or threading.Event()
        self._wanted_until = 0.0
        self._frame = None

    def want(self, seconds=3.0):
        asleep = not self.wanted
        self._wanted_until = time.monotonic() + seconds
        if asleep:
            self._wake.set()

    @property
    def wanted(self):
        return time.monotonic() < self._wanted_until

    def offer(self, main, floating, index, key, tuning):
        self._frame = Frame(main, floating, index, key, tuning, time.monotonic())

    def frame(self, max_age=0.2):
        """The current picture, or None while the loop is still waking."""
        frame = self._frame
        if frame is None or time.monotonic() - frame.at > max_age:
            return None
        return frame

    def picture(self, mode, tuning):
        return ModePicture(mode, *self.libraries, tuning)

    def luma(self, frame, yt=False):
        """uint8 brightness for the browser's own renderer."""
        luma = frame_luma(frame, raw=False, yt=yt)
        if luma is None:
            return None
        luma = luma_bytes(np.asarray(luma, dtype=np.float32))
        return np.ascontiguousarray(luma[:, ::-1]) if frame.tuning.mirror and not yt else luma


current = None       # set by the display loop when it draws from a bake
