"""The scope web page: every mode, shared drawing, and pausing unwatched."""
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import cv2
import scope_out
import scope_picture
import settings
import web_service
from scope_bake import (PreviewWorkspace, StochasticEmitter, TraceEmitter,
                        _greedy_nearest_order, calibrate, mode_frame,
                        preview_frame)
from scope_frame_scheduler import ScopeFrameScheduler
from scope_out import Scope
from tests.test_scope_yt_cli import YtConfigurationTests


class ScopePortTests(YtConfigurationTests):
    """main's real configuration, without its servers."""

    def test_port_is_honoured_and_plain_scope_keeps_its_own(self):
        self.configure("--device", "null", "--port", "9444")
        self.assertEqual(settings.WEB_PORT, 9444)
        self.restore_settings()
        self.configure("--device", "null")
        self.assertEqual(settings.WEB_PORT, 8890)


# Only the new cases run here, not the inherited ones again.
for _name in dir(YtConfigurationTests):
    if _name.startswith("test_"):
        setattr(ScopePortTests, _name, None)
del YtConfigurationTests


class Bake:
    """One baked folder of pictures: brightness and full coverage."""

    def __init__(self, picture):
        self.thumbs = np.stack([picture, np.full_like(picture, 255)], -1)[None]

    def __len__(self):
        return len(self.thumbs)

    def thumb(self, _index):
        return self.thumbs[0]


def portrait():
    """Smooth shapes on black, about as busy as a face at bake size."""
    y, x = np.mgrid[0:128, 0:96].astype(float)
    def spot(cx, cy, rx, ry):
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1
    picture = 200.0 * spot(48, 62, 34, 48)
    for shape in (spot(35, 48, 8, 5), spot(61, 48, 8, 5), spot(48, 88, 14, 5)):
        picture[shape] = 30
    return cv2.GaussianBlur(picture, (0, 0), 1.0).astype(np.uint8)


TUNING = scope_picture.Tuning(2.2, 2.0, .02, 0.0, False, 0, False)


class ModePictureTests(unittest.TestCase):
    def draw(self, mode, tuning=TUNING, size=256):
        library = Bake(portrait())
        source = scope_picture.PictureSource([library], [None], mode)
        frame = scope_picture.Frame(library, None, 0, 0, tuning, 0)
        picture = source.picture(mode, tuning)
        for _ in range(2):
            trace = picture.draw(frame)
        # Y-T parks the beam well below the screen; nothing else leaves it.
        shown = trace[trace[:, 1] > -1.4] if mode == "yt" else trace
        self.assertLessEqual(np.abs(shown).max(), 1.001)
        return mode_frame(trace, size, picture.beam, 1.0,
                          PreviewWorkspace(size))[:, :, 1].astype(float)

    def likeness(self, image, target):
        """Correlation once both are softened to what the eye takes in."""
        full = np.zeros((128, 128))
        full[:target.shape[0], (128 - target.shape[1]) // 2:][:, :target.shape[1]] = target
        full = cv2.resize(full, image.shape[::-1])
        soft = [cv2.GaussianBlur(a, (0, 0), 5.0).ravel() for a in (image, full)]
        return np.corrcoef(*soft)[0, 1]

    def test_every_filled_mode_looks_like_its_picture(self):
        for mode, least in (("raster", .95), ("stochastic", .85),
                            ("stipple", .85), ("fusion", .85), ("mix", .85),
                            ("yt", .95)):
            with self.subTest(mode=mode):
                self.assertGreater(self.likeness(self.draw(mode), portrait()), least)

    def test_vector_draws_the_edges_and_not_the_way_between_them(self):
        image = self.draw("vector")
        self.assertGreater((image > 128).mean(), .02)
        self.assertLess((image > 128).mean(), .25)
        # Between an eye and the mouth there is no edge to draw.
        self.assertLess(image[128:160, 100:112].mean(), 60)

    def test_mirror_and_quarter_turn(self):
        lopsided = portrait()
        lopsided[:, :40] = 0
        with patch(f"{__name__}.portrait", return_value=lopsided):
            flipped = self.draw("raster", TUNING._replace(mirror=True))
            self.assertGreater(self.likeness(flipped, lopsided[:, ::-1]), .95)
            turned = self.draw("raster", TUNING._replace(rotation=180))
            self.assertGreater(self.likeness(turned, lopsided[::-1, ::-1]), .95)

    def test_against_time_the_picture_is_upright(self):
        # Two unequal patches, so that any wrong turn or flip shows. Raster
        # draws the same scene without going through the turn.
        scene = np.zeros((128, 96), np.uint8)
        scene[8:50, 6:40] = np.linspace(120, 240, 34)
        scene[90:120, 70:90] = 240
        def soft(image):
            return cv2.GaussianBlur(image, (0, 0), 5.0)
        with patch(f"{__name__}.portrait", return_value=scene):
            for rotation in (0, 90, 180, 270):
                for mirror in (False, True):
                    tuning = TUNING._replace(rotation=rotation, mirror=mirror)
                    with self.subTest(rotation=rotation, mirror=mirror):
                        image = soft(self.draw("yt", tuning))
                        right = soft(self.draw("raster", tuning))
                        def like(other):
                            return np.corrcoef(image.ravel(), other.ravel())[0, 1]
                        self.assertGreater(like(right), .95)
                        for wrong in (right[::-1], right[:, ::-1], right.T,
                                      right[::-1, ::-1]):
                            self.assertLess(like(wrong), .8)

    def test_browser_sound_gets_the_same_turn(self):
        library = Bake(portrait())
        source = scope_picture.PictureSource([library], [None], "raster")
        for mirror in (False, True):
            frame = scope_picture.Frame(library, None, 0, 0,
                                        TUNING._replace(mirror=mirror), 0)
            np.testing.assert_array_equal(source.luma(frame, yt=True),
                                          np.rot90(source.luma(frame), -1))

    def test_scan_lines_are_even(self):
        # Every row the same, with a real range for the tone to stretch over.
        library = Bake(np.tile(np.linspace(40, 220, 96).astype(np.uint8), (128, 1)))
        frame = scope_picture.Frame(library, None, 0, 0, TUNING, 0)
        picture = scope_picture.ModePicture("raster", [library], [], TUNING)
        trace = picture.draw(frame)
        for size in (512, 700):
            image = mode_frame(trace, size, picture.beam, .5,
                               PreviewWorkspace(size))[:, :, 1].astype(float)
            middle = image[size // 12:-size // 12, size // 2 - 20:size // 2 + 20]
            rows = middle.mean(axis=1)
            self.assertLess(np.ptp(rows), .12 * rows.mean(), size)


class PictureRequestTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, scope_picture, "current", None)
        for key in ("scope_page_mode",):
            self.addCleanup(web_service.monitor_data.pop, key, None)

    def mode(self, query):
        return web_service._scope_picture_mode("/scope/stream.mjpg?" + query)

    def test_which_picture_a_request_gets(self):
        self.assertIsNone(self.mode("mode=vector"))            # live pictures
        scope_picture.current = object()
        web_service.monitor_data["scope_page_mode"] = "stipple"   # no card
        self.assertEqual(self.mode("mode=vector"), "vector")
        self.assertEqual(self.mode(""), "stipple")
        self.assertEqual(self.mode("mode=../x"), "stipple")
        web_service.monitor_data["scope_page_mode"] = ""          # a real card
        self.assertIsNone(self.mode(""))
        self.assertEqual(self.mode("mode=fusion"), "fusion")
        self.assertEqual(self.mode("mode=yt"), "yt")

    def test_viewer_wakes_the_loop_and_waits_for_a_fresh_choice(self):
        wake = threading.Event()
        library = Bake(portrait())
        source = scope_picture.PictureSource([library], [None], "raster", wake)
        feed = web_service._ModeFeed(128, 1.0, "raster", source)
        source.offer(library, None, 0, (0, 0, 0), TUNING)
        time.sleep(.25)
        self.assertIsNone(feed.draw(None))                   # too old to show
        self.assertFalse(source.wanted)
        feed.want()
        self.assertTrue(wake.is_set() and source.wanted)
        source.offer(library, None, 0, (1, 0, 0), TUNING)
        shows, jpeg = feed.draw(None)
        self.assertEqual(shows[0], (1, 0, 0))
        self.assertEqual(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).shape,
                         (128, 128, 3))
        self.assertIsNone(feed.draw(shows))


class OutputRateTests(unittest.TestCase):
    """What a sound card's rate decides, and what it does not."""

    def rate(self, name, best, asked=None, **kwargs):
        def check(device, channels, dtype, samplerate):
            if samplerate > best:
                raise ValueError("Invalid sample rate")
        with patch.object(scope_out, "sd", SimpleNamespace(
                check_output_settings=check)), \
                patch.object(settings, "SCOPE_SAMPLE_RATE", asked):
            return scope_out.output_rate(
                3, {"name": name, "default_samplerate": 44100.0}, 2, **kwargs)

    def test_direct_outputs_run_at_48_khz_and_mixers_at_their_own(self):
        self.assertEqual(self.rate("DAC: USB Audio (hw:1,0)", 192000), 48000)
        self.assertEqual(self.rate("DAC: USB Audio (hw:1,0)", 44100), 44100)
        self.assertEqual(self.rate("pulse", 384000), 44100)
        self.assertEqual(self.rate("pulse", 384000, asked=96000), 96000)
        self.assertEqual(self.rate("DAC (hw:1,0)", 192000, fixed_samples=True), 44100)

    def test_the_picture_does_not_depend_on_the_card(self):
        picture = portrait() / 255.0
        points = settings.SCOPE_RASTER_POINTS
        drawn = []
        for rate in (44100, 48000, 96000, 192000):
            samples = rate // 30
            raster = TraceEmitter(rate, samples, grid=(128, 96),
                                  geometry_samples=points)
            trace = raster.emit(picture)
            self.assertEqual(len(trace), samples)
            drawn.append(set(np.round((trace[:, 1] / .9 + 1) * 63.5)))
            walk = StochasticEmitter(rate, samples, seed=1,
                                     walk_hz=settings.SCOPE_WALK_HZ,
                                     reseed_ms=settings.SCOPE_WALK_RESEED_MS)
            for _ in range(3):
                walk.emit(picture)
            self.assertAlmostEqual(
                walk._count, 3 * samples * settings.SCOPE_WALK_HZ / rate, delta=9)
        # The slowest card visits the same rows of the bake as the fastest.
        self.assertGreater(len(drawn[0]), 90)
        for rows in drawn[1:]:
            self.assertLessEqual(len(rows ^ drawn[0]), 2)

    def test_calibrated_grid_is_the_whole_bake(self):
        cal = calibrate([Bake(portrait())], [], settings.SCOPE_RASTER_POINTS)
        self.assertEqual((cal["grid_rows"], cal["grid_cols"]), (128, 96))


class PreviewTests(unittest.TestCase):
    def test_web_picture_is_within_two_levels_of_the_exact_one(self):
        rng = np.random.default_rng(3)
        walk = np.sin(np.cumsum(rng.normal(0, .03, (3200, 2)), axis=0))
        parked = walk.copy()
        parked[1200:] = .25               # one dot thousands of times brighter
        for points, size, exposure in ((walk, 256, 1.0), (walk, 512, .4),
                                       (walk, 700, 4.0), (parked, 512, 1.0)):
            points = points.astype(np.float32)
            workspace = PreviewWorkspace(size)
            exact = preview_frame(points, size=size, exposure=exposure).astype(int)
            web = preview_frame(points, size=size, exposure=exposure,
                                workspace=workspace, bgr=True).astype(int)
            self.assertLessEqual(np.abs(exact[:, :, ::-1] - web).max(), 2)

    def test_viewers_with_the_same_settings_share_each_drawing(self):
        trace = [0]
        drawn, got = [], [[] for _ in range(4)]

        def draw(last):
            if trace[0] == last:
                return None
            drawn.append(trace[0])
            time.sleep(.005)
            return trace[0], b"%d" % trace[0]

        def watch(pictures):
            channel = web_service._ScopePreviewChannel.join(
                "same", lambda: SimpleNamespace(want=lambda: None, draw=draw))
            number = 0
            try:
                while number < 6:
                    number, blob = channel.next(number)
                    pictures.append(blob)
            finally:
                channel.leave()

        stop = threading.Event()

        def produce():
            while not stop.wait(.01):
                trace[0] += 1

        threading.Thread(target=produce, daemon=True).start()
        with patch.object(settings, "SCOPE_PREVIEW_FPS", 25):
            viewers = [threading.Thread(target=watch, args=(p,)) for p in got]
            for viewer in viewers:
                viewer.start()
            for viewer in viewers:
                viewer.join(10)
        stop.set()
        self.assertLessEqual(len(drawn), 7)
        self.assertTrue(all(len(p) >= 4 for p in got))
        self.assertEqual(web_service._ScopePreviewChannel._open, {})

    def test_a_stopped_scope_lets_viewers_go(self):
        channel = web_service._ScopePreviewChannel.join(
            "stopped", lambda: SimpleNamespace(want=lambda: None,
                                               draw=lambda _last: None))
        self.assertIsNone(channel.next(0, idle_limit=.1))
        channel.leave()


class StippleOrderTests(unittest.TestCase):
    @staticmethod
    def full_scan(points, start):
        left, order, at = np.ones(len(points), bool), [], np.asarray(start, float)
        for _ in points:
            distance = ((points - at) ** 2).sum(1)
            distance[~left] = np.inf
            order.append(int(distance.argmin()))
            left[order[-1]] = False
            at = points[order[-1]]
        return order

    def test_order_is_the_full_scan_order(self):
        rng = np.random.default_rng(5)
        cases = [np.zeros((40, 2)), np.full((9, 2), 1e6), np.zeros((1, 2)),
                 np.c_[np.linspace(-1, 1, 300), np.zeros(300)],
                 np.r_[rng.normal(0, 1e-7, (300, 2)), [[1., 1.]]]]
        for count in (2, 7, 50, 768, 1500):
            cases += [rng.uniform(-.9, .9, (count, 2)),
                      np.round(rng.normal(0, .4, (count, 2)) * 30) / 30,
                      rng.integers(0, 128, (count, 2)).astype(float)]
        for i, points in enumerate(cases):
            for start in ((0., 0.), (5., -3.), tuple(points[-1])):
                with self.subTest(case=i, start=start):
                    self.assertEqual(list(_greedy_nearest_order(points, start)),
                                     self.full_scan(points, start))


class PauseTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, Scope, "_tap_until", 0.0)
        self.scope = Scope(device="null", samplerate=48000, fps=60)
        self.scope.stream.start()
        self.addCleanup(self.scope.stream.close)

    def test_null_output_stops_and_restarts_with_no_old_picture(self):
        Scope.want_tap(5)
        self.scope.show_frame(np.zeros((800, 2), np.float32))
        Scope.publish_luma(np.ones((4, 4), np.float32))
        self.assertIsNotNone(Scope.read_tap()[1])
        self.scope.pause_output()
        time.sleep(.05)
        drawn = self.scope.frames_drawn
        time.sleep(.1)
        self.assertEqual(self.scope.frames_drawn, drawn)
        self.assertIsNone(Scope.read_tap()[1])
        self.assertIsNone(Scope.read_luma()[1])
        self.scope.resume_output()
        time.sleep(.15)
        self.assertGreater(self.scope.frames_drawn, drawn)
        self.scope.pause_output()
        self.scope.stream.close()                  # must also end a paused clock
        self.scope.stream._t.join(1)
        self.assertFalse(self.scope.stream._t.is_alive())

    def test_real_output_never_pauses(self):
        self.scope.null = False
        self.scope.pause_output()
        self.assertFalse(self.scope.output_paused)

    def test_producer_keeps_up_when_woken_by_the_output(self):
        producer = ScopeFrameScheduler()
        self.addCleanup(producer.close)
        frame = np.random.default_rng(1).uniform(-.5, .5, (800, 2)).astype(np.float32)
        producer.publish(self.scope, lambda: self.scope.show_frame(frame), version=1)
        time.sleep(.2)
        before, start = self.scope.frames_adopted, time.monotonic()
        time.sleep(1)
        rate = (self.scope.frames_adopted - before) / (time.monotonic() - start)
        expected = self.scope.samplerate / self.scope.trace_samples
        self.assertGreater(rate, .85 * expected)
        self.assertEqual(self.scope.on_consumed, producer.wake)


if __name__ == "__main__":
    unittest.main()
