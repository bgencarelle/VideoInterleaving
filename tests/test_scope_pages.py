"""The /scope/<page>/ sites: ports, shared preview, and pausing unwatched."""
import re
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import settings
import web_service
from scope_bake import PreviewWorkspace, _greedy_nearest_order, preview_frame
from scope_frame_scheduler import ScopeFrameScheduler
from scope_out import Scope
from server_config import SCOPE_PAGE_PORTS
from tests.test_scope_yt_cli import YtConfigurationTests

ROOT = Path(__file__).resolve().parents[1]


class ScopePageCliTests(YtConfigurationTests):
    """main's real configuration, without its servers."""

    def test_each_page_picks_renderer_port_and_no_sound_card(self):
        for page, port in SCOPE_PAGE_PORTS.items():
            with self.subTest(page=page):
                self.restore_settings()
                self.configure("--scope-page", page)
                self.assertEqual(settings.WEB_PORT, port)
                self.assertEqual(settings.SCOPE_DEVICE, "null")
                self.assertEqual(settings.SCOPE_RENDER_MODE,
                                 "vector" if page == "mix" else page)
                self.assertEqual(bool(settings.SCOPE_MIX), page == "mix")
                self.assertTrue(settings.LOG_FILE_PATH.endswith(f"_scope_{port}.log"))

    def test_explicit_port_wins_and_plain_scope_keeps_its_own(self):
        self.configure("--scope-page", "fusion", "--port", "9444")
        self.assertEqual(settings.WEB_PORT, 9444)
        self.restore_settings()
        self.configure("--device", "null")
        self.assertEqual(settings.WEB_PORT, SCOPE_PAGE_PORTS["raster"])

    def test_page_with_a_second_renderer_is_refused(self):
        with self.assertRaises(SystemExit):
            self.configure("--scope-page", "vector", "--scope-raster")


# Only the new cases run here, not the inherited ones again.
for _name in dir(YtConfigurationTests):
    if _name.startswith("test_"):
        setattr(ScopePageCliTests, _name, None)
del YtConfigurationTests


class ScopePageRouteTests(unittest.TestCase):
    def test_nginx_and_services_know_every_page(self):
        script = (ROOT / "scripts/setup_nginx.sh").read_text()
        listed = re.search(r"SCOPE_PAGES=\((.*?)\)", script).group(1).split()
        self.assertEqual({p: int(n) for p, n in (e.split(":") for e in listed)},
                         SCOPE_PAGE_PORTS)
        names = " ".join(SCOPE_PAGE_PORTS)
        self.assertIn(f"for page in {names}; do",
                      (ROOT / "scripts/setup_app.sh").read_text())
        page = (ROOT / "templates/scope.html").read_text()
        self.assertIn(", ".join(f'"{p}"' for p in SCOPE_PAGE_PORTS), page)

    def test_rendered_routes_keep_nginx_variables(self):
        script = (ROOT / "scripts/setup_nginx.sh").read_text()
        start = script.index("SCOPE_PAGES=(")
        end = script.index("\n}\n", script.index("render_scope_pages()")) + 3
        out = subprocess.run(
            ["bash", "-c", "APP_PORTS=()\n" + script[start:end] + "render_scope_pages"],
            check=True, capture_output=True, text=True).stdout
        self.assertIn("location = /scope/mix/ {\n"
                      "        proxy_pass http://127.0.0.1:8895/scope;", out)
        self.assertIn("proxy_pass http://127.0.0.1:8891/;", out)
        self.assertEqual(out.count("proxy_set_header Host $host;"),
                         2 * len(SCOPE_PAGE_PORTS))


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
        scope = SimpleNamespace(want_tap=lambda _s: None,
                                read_tap=lambda: (trace[0], object()))
        drawn, got = [], [[] for _ in range(4)]

        def draw(size, pts, **_kwargs):
            drawn.append(trace[0])
            time.sleep(.005)
            return b"%d" % trace[0]

        def watch(pictures):
            channel = web_service._ScopePreviewChannel.join(256, 1.0)
            number = 0
            try:
                while number < 6:
                    number, blob = channel.next(scope, number)
                    pictures.append(blob)
            finally:
                channel.leave()

        stop = threading.Event()

        def produce():
            while not stop.wait(.01):
                trace[0] += 1

        threading.Thread(target=produce, daemon=True).start()
        with patch.object(web_service, "_scope_jpeg", side_effect=draw), \
                patch.object(settings, "SCOPE_PREVIEW_FPS", 25):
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
        scope = SimpleNamespace(want_tap=lambda _s: None, read_tap=lambda: (0, None))
        channel = web_service._ScopePreviewChannel.join(128, 1.0)
        self.assertIsNone(channel.next(scope, 0, idle_limit=.1))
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
