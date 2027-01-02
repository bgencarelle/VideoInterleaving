"""The picture on the screen: layout, status line and what the graphics card
draws in both views."""
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from tools.modem_gl_viewer import (VIEWS, PictureRenderer, _diagnostic_image,
                                   _toolbar_image, fit_viewport, float_planes,
                                   title_for_status, toolbar_layout,
                                   whole_pixels)
from tools.modem_receiver_gui import (_draw_scissored_ui_regions,
                                      _scissors_outside_viewport)


class GLViewerHelperTests(unittest.TestCase):
    def test_viewport_letterboxes_without_distorting_aspect(self):
        self.assertEqual(fit_viewport((1920, 1080), 4/3),
                         (240, 0, 1440, 1080))
        self.assertEqual(fit_viewport((800, 600), 16/9),
                         (0, 75, 800, 450))

    def test_zero_sized_framebuffer_has_empty_viewport(self):
        self.assertEqual(fit_viewport((0, 720), 4/3), (0, 0, 0, 0))

    def test_exact_pixels_all_take_the_same_number_of_screen_pixels(self):
        self.assertEqual(whole_pixels((10, 20, 1100, 850), (80, 104)),
                         (40, 45, 1040, 800))
        self.assertEqual(whole_pixels((0, 0, 60, 50), (80, 104)), (0, 0, 60, 50))

    def test_exact_pixels_keep_the_shape_of_the_picture(self):
        for rows, cols in ((180, 240), (240, 320), (360, 480), (480, 640)):
            for ratio in (1, 4/3, 3/2, 16/9, 2.39):
                with self.subTest(size=(cols, rows), ratio=ratio):
                    for shape, aspect in (((rows, cols), ratio),
                                          ((cols, rows), 1/ratio)):
                        area = fit_viewport((1900, 1900), aspect)
                        x, y, width, height = whole_pixels(area, shape, aspect)
                        self.assertAlmostEqual(width/height, aspect, delta=.01*aspect)
                        # every pixel is there, and whole at least one way
                        self.assertGreaterEqual(width, shape[1])
                        self.assertGreaterEqual(height, shape[0])
                        self.assertTrue(width % shape[1] == 0 or height % shape[0] == 0)
                        self.assertGreaterEqual(x, area[0])
                        self.assertLessEqual(x+width, area[0]+area[2])
        # As wide as TV shows it: 16:9 was drawn as 4:3.
        area = fit_viewport((1280, 720), 16/9)
        self.assertEqual(whole_pixels(area, (360, 480), 16/9), (0, 0, 1280, 720))

    def test_toolbar_has_its_buttons_and_is_drawn(self):
        self.assertEqual(set(toolbar_layout(960)),
                         {'view_button', 'panel_button', 'fullscreen_button'})
        self.assertNotIn('fullscreen_button', toolbar_layout(400))
        for view in VIEWS:
            pixels = _toolbar_image((960, 720), view, True)
            self.assertEqual(pixels.shape[1:], (960, 4))

    def test_float_planes_preserve_unclipped_values_and_leave_input_unchanged(self):
        values = np.array([-1.2, 0.0, 1.3, -.5, .25, .75, .1, .2, .3],
                          np.float64)
        original = values.copy()
        planes = float_planes(values, ((1, 3), (1, 3), (1, 3)))

        self.assertEqual([plane.dtype for plane in planes], [
            np.dtype(np.float32)]*3)
        self.assertEqual([plane.shape for plane in planes], [(1, 3)]*3)
        np.testing.assert_allclose(planes[0], [[-1.2, 0.0, 1.3]],
                                   rtol=0.0, atol=1e-7)
        np.testing.assert_array_equal(planes[1], [[-.5, .25, .75]])
        np.testing.assert_array_equal(values, original)

    def test_grayscale_float_planes_get_neutral_chroma(self):
        y, cb, cr = float_planes(np.array([-1.0, 0.0, 1.0]), ((1, 3),))

        self.assertEqual(y.shape, (1, 3))
        neutral = np.full((1, 1), 1.0/255.0, np.float32)
        np.testing.assert_array_equal(cb, neutral)
        np.testing.assert_array_equal(cr, neutral)

    def test_float_plane_validation_rejects_mismatched_or_nonfinite_values(self):
        with self.assertRaisesRegex(ValueError, 'do not match'):
            float_planes(np.zeros(2), ((2, 2),))
        with self.assertRaisesRegex(ValueError, 'must be finite'):
            float_planes(np.array([0, np.nan]), ((1, 2),))

    def test_diagnostic_cards_expand_for_decode_cpu_and_gui_resources(self):
        diagnostics = {
            'status': ('RECEIVED',),
            'sync': ('shown 1 / 10',),
            'decode': ('good 1 · lost 0',),
            'input': ('peak mono -2 dBFS',),
            'signal': ('aspect 4:3',),
            'audio': ('queue 80 ms · underruns 2',
                      'input xruns 1 · output xruns 0'),
            'decode_cpu': ('last 3.1 ms/frame', 'average 8% / core'),
            'resources': ('thread 2% · proc 12%', 'RSS 256 MiB'),
        }
        pixels = _diagnostic_image((960, 194), diagnostics)
        self.assertEqual(pixels.shape, (194, 960, 4))

    def test_audio_diagnostic_card_reflects_fifo_and_xrun_counts(self):
        diagnostics = {
            'status': ('RECEIVED',),
            'sync': ('shown 1 / 10',),
            'decode': ('good 1 · lost 0',),
            'input': ('peak L/R -2/-3 dBFS',),
            'signal': ('aspect 4:3',),
            'audio': ('queue 80 ms · underruns 0',
                      'input xruns 0 · output xruns 0'),
        }
        quiet = _diagnostic_image((800, 240), diagnostics)
        diagnostics['audio'] = ('queue 3 ms · underruns 7',
                                'input xruns 2 · output xruns 1')
        starved = _diagnostic_image((800, 240), diagnostics)

        self.assertFalse(np.array_equal(quiet, starved))

    def test_title_keeps_status_and_optional_live_metrics(self):
        meter = {'status': 'received', 'source_index': 42, 'lag_ms': -35.0,
                 'input_fps': 29.97, 'auto_gain': 1.5, 'dropped': 2,
                 'device': 'BlackHole', 'capture_rate': 48000,
                 'input_channels': 2}
        title = title_for_status(meter)
        self.assertIn('RECEIVED', title)
        self.assertIn('BlackHole · 48 kHz · 2 ch', title)
        self.assertIn('view TV', title)
        self.assertIn('view Exact pixels',
                      title_for_status(meter, view='pixels'))
        self.assertIn('index 42', title)
        self.assertIn('lag -35 ms', title)
        detailed = title_for_status(meter, details=True)
        self.assertIn('30.0 fps', detailed)
        self.assertIn('gain 1.5x', detailed)
        self.assertIn('drops 2', detailed)


class DrawnPictureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import moderngl
        except ImportError as exc:
            raise unittest.SkipTest(f'ModernGL is unavailable: {exc}')
        try:
            cls.context = moderngl.create_standalone_context(
                require=330, backend='egl')
        except Exception as exc:
            raise unittest.SkipTest(f'headless OpenGL is unavailable: {exc}')
        cls.moderngl = moderngl
        cls.addClassCleanup(cls.context.release)

    def _draw(self, rgb, view, size):
        """An RGB picture as received values, drawn; rows from the top."""
        planes = np.asarray(Image.fromarray(rgb).convert('YCbCr'), np.float32)
        rows, cols = rgb.shape[:2]
        frame = SimpleNamespace(
            values=(planes.transpose(2, 0, 1)/127.5-1).reshape(-1),
            shapes=((rows, cols),)*3)
        output = self.context.texture(size, 4, dtype='f4')
        framebuffer = self.context.framebuffer(color_attachments=[output])
        renderer = PictureRenderer(self.context)
        try:
            self.assertFalse(renderer.ready)
            renderer.view = view
            renderer.upload(frame)
            self.assertTrue(renderer.ready)
            framebuffer.use()
            renderer.render((0, 0, *size))
            drawn = np.frombuffer(
                framebuffer.read(components=3, dtype='f4'), np.float32)
            return drawn.reshape(size[1], size[0], 3)[::-1].copy()
        finally:
            renderer.release()
            framebuffer.release()
            output.release()

    def test_colours_match_pillow_in_both_views(self):
        for view, slack in (('pixels', 1.01), ('tv', 2.01)):   # TV: with noise
            for color in ((0, 0, 0), (255, 255, 255), (128, 128, 128),
                          (255, 0, 0), (0, 255, 0), (0, 0, 255), (64, 128, 192)):
                with self.subTest(view=view, color=color):
                    picture = np.full((8, 8, 3), color, np.uint8)
                    drawn = self._draw(picture, view, (32, 32))
                    wanted = np.asarray(Image.fromarray(picture).convert(
                        'YCbCr').convert('RGB'))[0, 0]/255
                    self.assertLessEqual(
                        float(np.abs(drawn-wanted).max()), slack/255)

    def test_exact_pixels_are_plain_squares(self):
        rng = np.random.default_rng(1)
        picture = np.repeat(rng.integers(0, 256, (12, 16, 1)), 3, 2).astype(np.uint8)
        drawn = self._draw(picture, 'pixels', (64, 48))
        np.testing.assert_allclose(
            drawn, np.kron(picture, np.ones((4, 4, 1)))/255, atol=1.01/255)

    def test_tv_is_smooth_and_does_not_ring(self):
        picture = np.zeros((24, 32, 3), np.uint8)
        picture[:, :16], picture[:, 16:] = 60, 200
        row = self._draw(picture, 'tv', (512, 384))[192, :, 0]*255
        self.assertGreaterEqual(float(row.min()), 60-2.5)
        self.assertLessEqual(float(row.max()), 200+2.5)
        # No jump of the full height from one screen pixel to the next.
        self.assertLess(float(np.abs(np.diff(row)).max()), 40)

    def test_the_menu_is_drawn_inside_its_rectangle_only(self):
        from tools.modem_gl_viewer import FRAGMENT_SHADER, VERTEX_SHADER

        size = (8, 8)
        output = self.context.texture(size, 4)
        framebuffer = self.context.framebuffer(color_attachments=[output])
        overlay = self.context.texture(
            size, 4, bytes((255, 0, 0, 255))*size[0]*size[1])
        program = self.context.program(
            vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        program['image'].value = 0
        vertex_array = self.context.vertex_array(program, [])
        try:
            framebuffer.use()
            self.context.viewport = (0, 0, *size)
            self.context.clear(0, 0, 1, 1)

            _draw_scissored_ui_regions(
                self.context, size, ((2, 2, 3, 3),), overlay,
                vertex_array, self.moderngl.TRIANGLES)

            pixels = np.frombuffer(output.read(alignment=1), dtype=np.uint8)
            pixels = pixels.reshape(size[1], size[0], 4)
            np.testing.assert_array_equal(pixels[3, 3, :3], (255, 0, 0))
            np.testing.assert_array_equal(pixels[0, 0, :3], (0, 0, 255))
        finally:
            vertex_array.release()
            program.release()
            overlay.release()
            framebuffer.release()
            output.release()

    def test_ui_background_draw_skips_the_picture_rectangle(self):
        from tools.modem_gl_viewer import FRAGMENT_SHADER, VERTEX_SHADER

        size = (8, 8)
        output = self.context.texture(size, 4)
        framebuffer = self.context.framebuffer(color_attachments=[output])
        ui = self.context.texture(
            size, 4, bytes((255, 0, 0, 255))*size[0]*size[1])
        picture = self.context.texture(
            size, 4, bytes((0, 0, 255, 255))*size[0]*size[1])
        program = self.context.program(
            vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        program['image'].value = 0
        vertex_array = self.context.vertex_array(program, [])
        try:
            framebuffer.use()
            self.context.viewport = (0, 0, *size)
            self.context.clear(0, 1, 0, 1)

            _draw_scissored_ui_regions(
                self.context, size,
                _scissors_outside_viewport(size, (2, 2, 4, 4)), ui,
                vertex_array, self.moderngl.TRIANGLES)
            self.context.scissor = (2, 2, 4, 4)
            picture.use(location=0)
            vertex_array.render(mode=self.moderngl.TRIANGLES, vertices=3)
            self.context.scissor = None

            pixels = np.frombuffer(output.read(alignment=1), dtype=np.uint8)
            pixels = pixels.reshape(size[1], size[0], 4)
            np.testing.assert_array_equal(pixels[0, 0, :3], (255, 0, 0))
            np.testing.assert_array_equal(pixels[3, 3, :3], (0, 0, 255))
        finally:
            self.context.scissor = None
            vertex_array.release()
            program.release()
            picture.release()
            ui.release()
            framebuffer.release()
            output.release()


if __name__ == '__main__':
    unittest.main()
