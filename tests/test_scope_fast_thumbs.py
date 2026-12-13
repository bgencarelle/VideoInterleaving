"""Live scope thumbnails match the previous Pillow/Lanczos path closely.

The decoder now shrinks pictures while decoding where it can (keeping at least
4x the thumbnail size) and resamples with a Numba Lanczos-3 that clamps each
output to its footprint, so it is not bit-identical to two Pillow resizes:
it differs at hard edges, where Pillow rings. These tests bound the
difference, pin the layout (letterbox, alpha source), and check the filter
itself: passband, aliasing, no overshoot, and the optional linear light.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import scope_image_source
from scope_image_source import RuntimeScopeImageSource


def reference_thumb(path, width, height):
    """The previous implementation: full decode, two Lanczos resizes."""
    with Image.open(path) as image:
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            rgb, alpha = rgba.convert("RGB"), rgba.getchannel("A")
        elif Path(path).suffix.lower() in (".jpg", ".jpeg"):
            rgb = image.convert("RGB")
            half = rgb.width // 2
            alpha = rgb.crop((half, 0, half * 2, rgb.height)).convert("L")
            rgb = rgb.crop((0, 0, half, rgb.height))
        else:
            rgb = image.convert("RGB")
            alpha = Image.new("L", rgb.size, 255)
        scale = min(width / rgb.width, height / rgb.height)
        size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
        rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        alpha = alpha.resize(size, Image.Resampling.LANCZOS)
    out = np.zeros((height, width, 2), np.uint8)
    x, y = (width - size[0]) // 2, (height - size[1]) // 2
    out[y:y + size[1], x:x + size[0], 0] = np.asarray(rgb.convert("L"))
    out[y:y + size[1], x:x + size[0], 1] = np.asarray(alpha)
    return out


def smooth_picture(rng, height, width):
    yy, xx = np.mgrid[0:height, 0:width]
    rgb = np.dstack([127 + 120 * np.sin(xx / 23 + c) * np.cos(yy / 17 - c)
                     for c in (0.0, 1.3, 2.6)])
    rgb += rng.normal(0, 6, rgb.shape)
    mask = (((xx - width * .45) ** 2 / (width * .3) ** 2
             + (yy - height * .5) ** 2 / (height * .35) ** 2) < 1) * 255.0
    return (np.clip(rgb, 0, 255).astype(np.uint8),
            np.clip(mask, 0, 255).astype(np.uint8))


class FastThumbTests(unittest.TestCase):
    def setUp(self):
        Path('tmp').mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir='tmp')
        self.dir = Path(self.tmp.name)
        self.rng = np.random.default_rng(7)

    def tearDown(self):
        self.tmp.cleanup()

    def decode(self, path, width=128, **options):
        source = RuntimeScopeImageSource([[str(path)]], [[str(path)]], width=width,
                                         **options)
        try:
            return source._decode(str(path)), source.height
        finally:
            source.close()

    def assert_close(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, np.uint8)
        self.assertFalse(actual.flags.writeable)
        diff = np.abs(actual.astype(int) - expected.astype(int))
        # Measured: mean <= 0.18, 99th percentile <= 4, max <= 10 (the max is
        # at the alpha mask's hard edge, where Pillow overshoots and we clamp).
        self.assertLess(diff.mean(), 0.4)
        self.assertLessEqual(np.percentile(diff, 99), 6)
        self.assertLessEqual(diff.max(), 14)

    def test_side_by_side_jpeg(self):
        for width, (h, w) in ((128, (720, 1280)), (256, (720, 1280)), (128, (301, 517)),
                                 (128, (333, 1001))):
            rgb, mask = smooth_picture(self.rng, h, w)
            path = self.dir / f'sbs_{w}_{h}.jpg'
            Image.fromarray(np.concatenate([rgb, np.repeat(mask[..., None], 3, 2)], 1)
                            ).save(path, quality=92)
            thumb, height = self.decode(path, width)
            expected = reference_thumb(path, width, height)
            self.assert_close(thumb, expected)
            with patch.object(scope_image_source, '_jpeg_decoder', return_value=None):
                fallback, _ = self.decode(path, width)
            self.assert_close(fallback, expected)

    def test_jpeg_uses_turbojpeg_with_dct_scaling(self):
        decoder = scope_image_source._jpeg_decoder()
        if decoder is None:
            self.skipTest('TurboJPEG not installed')
        rgb, mask = smooth_picture(self.rng, 720, 1280)
        path = self.dir / 'scaled.jpg'
        Image.fromarray(np.concatenate([rgb, np.repeat(mask[..., None], 3, 2)], 1)
                        ).save(path, quality=92)
        with patch.object(decoder, 'decode', wraps=decoder.decode) as decode:
            self.decode(path, 128)
        self.assertEqual(decode.call_args.kwargs['scaling_factor'], (1, 2))

    def test_webp_with_alpha_libwebp_and_pillow_fallback(self):
        rgb, mask = smooth_picture(self.rng, 720, 1280)
        path = self.dir / 'layer.webp'
        Image.fromarray(np.dstack([rgb, mask]), 'RGBA').save(path, quality=90)
        expected = reference_thumb(path, 128, 72)
        thumb, _ = self.decode(path)
        self.assert_close(thumb, expected)
        with patch.object(scope_image_source, '_decode_webp_rgba', return_value=None):
            fallback, _ = self.decode(path)
        self.assert_close(fallback, expected)

    def test_opaque_png_is_fully_covered_and_letterboxed(self):
        rgb, _ = smooth_picture(self.rng, 400, 400)   # square into a 16:9 canvas
        path = self.dir / 'square.png'
        Image.fromarray(rgb).save(path)
        thumb, height = self.decode(path)
        self.assert_close(thumb, reference_thumb(path, 128, height))
        columns = np.flatnonzero(thumb[..., 1].max(axis=0))
        self.assertTrue(np.all(thumb[:, columns, 1] == 255))
        self.assertTrue(np.all(thumb[:, :columns[0]] == 0))
        self.assertTrue(np.all(thumb[:, columns[-1] + 1:] == 0))

    def test_upscaling_a_small_picture(self):
        rgb, mask = smooth_picture(self.rng, 30, 50)
        path = self.dir / 'tiny.webp'
        Image.fromarray(np.dstack([rgb, mask]), 'RGBA').save(path, lossless=True)
        thumb, height = self.decode(path)
        expected = reference_thumb(path, 128, height)
        self.assertEqual(thumb.shape, expected.shape)
        # Measured mean 0.73: 4x upscaling rings hard at the mask edge in
        # Pillow; the clamp removes that.
        self.assertLess(np.abs(thumb.astype(int) - expected.astype(int)).mean(), 1.5)

    def stripes(self, name, cycles_per_thumb_pixel, low=64, high=192, size=(720, 1280)):
        """Opaque vertical sine stripes, saved lossless; returns the thumbnail."""
        h, w = size
        x = np.arange(w) * 128 / w           # in thumbnail pixels
        row = (low + high) / 2 + (high - low) / 2 * np.cos(
            2 * np.pi * cycles_per_thumb_pixel * x)
        rgb = np.repeat(np.repeat(np.round(row)[None, :, None], h, 0), 3, 2)
        path = self.dir / f'{name}.webp'
        Image.fromarray(rgb.astype(np.uint8)).save(path, lossless=True)
        thumb, height = self.decode(path)
        return thumb[8:-8, 8:-8, 0].astype(float), path, height

    def test_passband_and_aliasing_match_lanczos(self):
        # Below the thumbnail's Nyquist limit (0.5 cycles/px) detail is kept...
        kept, _, _ = self.stripes('pass', 0.3)
        self.assertGreater(kept.std() * np.sqrt(2) / 64, 0.9)
        # ...above it, it must not fold back as false stripes. Area averaging
        # let 0.37 of the contrast through at 0.7 cycles/px; Lanczos 0.02.
        for cycles in (0.6, 0.7, 0.8, 1.5, 3.0):
            folded, path, height = self.stripes(f'alias_{cycles}', cycles)
            pillow = reference_thumb(path, 128, height)[8:-8, 8:-8, 0].astype(float)
            self.assertLessEqual(folded.std(), pillow.std() + 2, cycles)
            self.assertLess(folded.std() * np.sqrt(2) / 64, 0.3, cycles)

    def test_hard_edges_do_not_ring(self):
        rgb = np.full((720, 1280, 3), 64, np.uint8)
        rgb[:, 645:] = 192                   # off the thumbnail pixel grid
        rgb[200:500, 300:301] = 192          # a 1px line: a sub-pixel feature
        path = self.dir / 'edge.webp'
        Image.fromarray(rgb).save(path, lossless=True)
        thumb, height = self.decode(path)
        pillow = reference_thumb(path, 128, height)[..., 0]
        self.assertTrue(pillow.min() < 60 or pillow.max() > 196)  # Pillow rings
        area = thumb[..., 1] == 255
        self.assertGreaterEqual(thumb[..., 0][area].min(), 64)
        self.assertLessEqual(thumb[..., 0][area].max(), 192)
        # The edge itself stays as sharp as Lanczos: at most one grey column.
        middle = thumb[thumb.shape[0] // 2, :, 0].astype(int)
        self.assertLessEqual(np.count_nonzero((middle > 70) & (middle < 186)), 2)

    def test_linear_light_keeps_texture_brightness(self):
        checker = (np.indices((720, 1280)).sum(0) % 2 * 255).astype(np.uint8)
        path = self.dir / 'checker.webp'
        Image.fromarray(np.dstack([checker] * 3)).save(path, lossless=True)
        plain, _ = self.decode(path)
        linear, _ = self.decode(path, linear_light=True)
        # Half the light of white is 188 in sRGB codes, not 128.
        self.assertLessEqual(abs(int(np.median(plain[..., 0])) - 128), 1)
        self.assertLessEqual(abs(int(np.median(linear[..., 0])) - 188), 1)
        self.assertTrue(np.all(linear[..., 1] == 255))


if __name__ == '__main__':
    unittest.main()
