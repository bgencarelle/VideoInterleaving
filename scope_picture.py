"""What a scope gets at 48 kHz, for the web page: to play and to look at.

Both come from the same sweeps (scope_sweeps) as a sound card's, so the page
shows what the scope will show. Pictures are chosen by the display loop; web
request threads draw them. Settings that only serve a real output (border,
sweep, fields, filters, AC compensation) do not apply here.
"""
import threading
import time
from collections import deque, namedtuple

import numpy as np

from scope_bake import TriangleMixScheduler, calibrate, composite_luma
from scope_numeric import scale_float32
from scope_out import LEVEL, Scope, mirror_frame
from scope_sweeps import (SWEEP_HZ, Sweeps, fusion_order, mono_screen, pcm,
                          through_card)

MODES = ("raster", "vector", "stochastic", "stipple", "fusion", "mix", "yt")

PASS_NAMES = {"v": "vector", "r": "raster", "s": "stochastic"}

Tuning = namedtuple("Tuning", "gamma walk_gamma trim edge_gain invert rotation mirror")
Frame = namedtuple("Frame", "main floating index key tuning at")
LiveFrame = namedtuple("LiveFrame", "luma key tuning")


def frame_luma(frame, raw, yt=False):
    """The picture's brightness as the output sweeps it.

    A Y-T scope shows one channel against time: the rows of the raster run
    left to right and the position along a row is height. ``yt`` turns the
    picture a further quarter clockwise, so that it stands upright there.
    """
    if isinstance(frame, LiveFrame):            # already turned and mirrored
        luma = scale_float32(np.asarray(frame.luma, np.float32), 1.0 / 255.0)
        return np.ascontiguousarray(np.rot90(luma, -1)) if yt else luma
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
        self._tones = {}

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

    def tones(self, tuning, trim, turned):
        """(grid, levels) shared by the whole library, so nothing pumps."""
        key = (trim, tuning.invert)
        if key not in self._tones:
            self._tones[key] = calibrate(*self.libraries, 12_800, trim=trim,
                                         invert=tuning.invert) or {}
        found = self._tones[key]
        grid = (found["grid_rows"], found["grid_cols"]) if found else None
        return (grid[::-1] if grid and turned else grid), found.get("levels")


class OutputPictures:
    """The same for live images: the brightness the output last drew."""

    mode = "raster"
    tuning = Tuning(2.2, 2.0, 0.02, 0.0, False, 0, False)

    def want(self, seconds=3.0):
        Scope.want_tap(seconds)

    def frame(self):
        key, luma = Scope.read_luma()
        return None if luma is None else LiveFrame(luma, key, self.tuning)

    def tones(self, tuning, trim, turned):
        return None, None


class Sound:
    """One listener's sound: 60 finished sweeps a second, in any mode.

    The page only plays these. Each sweep is of the picture showing when it is
    made, so the sound is as live as the clock that chooses the pictures.
    Always stereo: X and Y, or for Y-T the one signal on both channels.
    """

    def __init__(self, source, mode, rate=48_000, gamma=2.2,
                 trim=0.1, marker=None):
        self.source, self.mode = source, mode
        self.samples = rate // SWEEP_HZ
        self.gamma, self.trim = gamma, trim
        self.marker = np.empty((0, 2), np.float32) if marker is None else marker
        self.sweeps, self.turn = Sweeps(), 0
        self.mix = TriangleMixScheduler() if mode == "mix" else None
        self.frame = None

    def _component(self):
        if self.mix is not None:
            return self.mix.next_mode()
        if self.mode == "fusion":
            order = fusion_order("vrs")
            return PASS_NAMES[order[self.turn % len(order)]]
        return self.mode

    def draw(self, frame):
        """(mode, positions) of the next sweep."""
        name = self._component()
        self.turn += 1
        toned, yt = name in ("raster", "yt"), name == "yt"
        tuning = frame.tuning
        luma = frame_luma(frame, raw=not toned, yt=yt)
        points = None
        count = self.samples - len(self.marker)
        if luma is not None:
            trim = self.trim if toned else tuning.trim
            grid, levels = self.source.tones(
                tuning, trim, bool(tuning.rotation % 180) != yt)
            points = self.sweeps.emit(
                name, luma, count, SWEEP_HZ, key=(frame.key, tuning),
                gamma=self.gamma if toned else tuning.walk_gamma, trim=trim,
                edge_gain=tuning.edge_gain, grid=grid, levels=levels,
                mono=yt)
        if points is None:
            points = np.zeros((count, 2), np.float32)       # an empty picture
        elif not yt:
            points = mirror_frame(points, tuning.mirror)
        return name, points

    def sweep(self):
        """The next sweep as 16-bit samples, or None before any picture."""
        self.source.want(3.0)
        self.frame = self.source.frame() or self.frame
        if self.frame is None:
            return None
        name, points = self.draw(self.frame)
        marker = self.marker
        if name == "yt":
            points, marker = points[:, (0, 0)], marker[:, (0, 0)]
        return pcm(np.ascontiguousarray(marker, dtype=np.float32),
                   np.ascontiguousarray(points, dtype=np.float32))


class ScopeView:
    """The page's picture: the last sweeps of the 48 kHz sound, as a card
    smooths it and a scope draws it.

    Four sweeps are one whole raster, and of one film picture: more would show
    two at once, which the eye does by itself. Modes made of dots, or of
    several kinds of sweep, need eight to fill in.
    """

    def __init__(self, source, mode, tuning):
        self.mode, self.tuning, self.beam = mode, tuning, 1.6
        self.sound = Sound(source, mode, gamma=tuning.gamma, trim=tuning.trim)
        self.sweeps = deque(
            maxlen=4 if mode in ("raster", "vector", "yt") else 8)

    def draw(self, frame):
        for _ in range(4 if self.sweeps else self.sweeps.maxlen):    # 15 pictures a second
            points = np.ascontiguousarray(self.sound.draw(frame)[1],
                                          dtype=np.float32)
            self.sweeps.append(mono_screen(points, 0) if self.mode == "yt"
                               else points)
        return scale_float32(through_card(np.concatenate(self.sweeps)),
                             1.0 / LEVEL)


current = None       # set by the display loop when it draws from a bake
