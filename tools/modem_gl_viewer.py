"""The picture on the screen: GLFW/ModernGL drawing for the receiver window and
the plain viewer. There are two views (VIEWS): like a TV, and the received pixels
exactly."""
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FULLSCREEN_TOOLBAR_HIDE_SECONDS = 2.0
FULLSCREEN_TOOLBAR_EDGE = 14
VIEWS = {'tv': 'TV', 'pixels': 'Exact pixels'}
# TV: enlarged this many times on the processor (animation_modem/enlarge.py: no
# halos, no ringing), then by the graphics card's bicubic to the window.
TV_SCALE = 4
# TV: +-1 code of triangular noise per channel before the 8-bit screen rounds, so
# a smooth gradient enlarged over a big screen does not band.
DITHER_AMOUNT = 1.0/255.0


def toolbar_layout(width):
    """Logical-pixel hit regions for the compact in-viewer toolbar."""
    width = max(320, int(width))
    hits = {'view_button': (12, 7, 168, 42), 'panel_button': (180, 7, 300, 42)}
    if width >= 500:
        hits['fullscreen_button'] = (width-102, 7, width-12, 42)
    return hits


def _contains(rect, x, y):
    return rect[0] <= x < rect[2] and rect[1] <= y < rect[3]


def _toolbar_image(size, view, show_details):
    width = max(320, int(size[0]))
    image = Image.new('RGBA', (width, 48), (9, 16, 24, 246))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 12)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle((0, 46, width, 47), fill=(50, 70, 89, 255))
    labels = {'view_button': f'View: {VIEWS[view]}',
              'panel_button': f'Info panel: {"on" if show_details else "off"}',
              'fullscreen_button': 'Fullscreen'}
    for name, box in toolbar_layout(width).items():
        draw.rounded_rectangle((box[0], box[1], box[2], box[3]-1), radius=5,
                               fill=(25, 39, 52, 255),
                               outline=(66, 94, 116, 255), width=1)
        draw.text((box[0]+10, 17), labels[name],
                  fill=(232, 240, 246, 255), font=font)
    if width >= 760:
        draw.text((320, 17), 'V view  ·  I info  ·  F fullscreen  ·  Esc exit',
                  fill=(137, 162, 184, 255), font=font)
    return np.ascontiguousarray(np.asarray(image, dtype=np.uint8))


def float_planes(values, shapes):
    """Copy decoded Y/Cb/Cr values into owned, unclipped float32 planes."""
    values = np.asarray(values)
    shapes = tuple((int(rows), int(cols)) for rows, cols in shapes)
    if len(shapes) not in (1, 3) or any(rows <= 0 or cols <= 0
                                       for rows, cols in shapes):
        raise ValueError('display planes need one or three positive shapes')
    expected = sum(rows*cols for rows, cols in shapes)
    if values.ndim != 1 or values.size != expected:
        raise ValueError('decoded values do not match their display shapes')
    if not np.all(np.isfinite(values)):
        raise ValueError('decoded display values must be finite')
    planes = []
    offset = 0
    for rows, cols in shapes:
        count = rows*cols
        planes.append(np.array(values[offset:offset+count].reshape(rows, cols),
                               dtype=np.float32, order='C', copy=True))
        offset += count
    if len(planes) == 1:
        # Code 128 is the neutral chroma value in the 8-bit Pillow convention.
        neutral_chroma = np.full((1, 1), 1.0/255.0, np.float32)
        planes.extend((neutral_chroma.copy(), neutral_chroma))
    return tuple(planes)


def tv_scale(rows, cols):
    """How many times the TV view enlarges a picture. Larger pictures less: four
    times 640 x 480 took longer than a packet lasts."""
    wide = max(rows, cols)
    return TV_SCALE if wide <= 320 else 3 if wide <= 480 else 2


def tv_planes(planes):
    """The received pixels enlarged for the TV view. Colour gets half the size
    of brightness: the graphics card does the rest, and the eye sees no
    difference."""
    from animation_modem.enlarge import reconstruct_pixels, without_halos
    luma = planes[0]
    scale = tv_scale(*luma.shape)
    rows, cols = luma.shape[0]*scale, luma.shape[1]*scale
    return (reconstruct_pixels(without_halos(luma), (rows, cols)), *(
        reconstruct_pixels(plane, (max(1, plane.shape[0]*scale//2),
                                   max(1, plane.shape[1]*scale//2)))
        for plane in planes[1:]))


VERTEX_SHADER = '''#version 330
out vec2 uv;
void main() {
    vec2 position;
    if (gl_VertexID == 0) position = vec2(-1.0, -1.0);
    else if (gl_VertexID == 1) position = vec2(3.0, -1.0);
    else position = vec2(-1.0, 3.0);
    gl_Position = vec4(position, 0.0, 1.0);
    uv = vec2((position.x + 1.0) * 0.5, (1.0 - position.y) * 0.5);
}
'''

FRAGMENT_SHADER = '''#version 330
uniform sampler2D image;
in vec2 uv;
out vec4 color;
void main() {
    color = texture(image, uv);
}
'''


FLOAT_FRAGMENT_SHADER = '''#version 330
uniform sampler2D plane_y;
uniform sampler2D plane_cb;
uniform sampler2D plane_cr;
uniform float dither_amount;
uniform int smooth_view;
in vec2 uv;
out vec4 color;

float mitchell_weight(float distance) {
    float x = abs(distance);
    if (x < 1.0)
        return ((7.0*x - 12.0)*x*x + 16.0/3.0)/6.0;
    if (x < 2.0)
        return ((-7.0/3.0*x + 12.0)*x - 20.0)*x/6.0 + 16.0/9.0;
    return 0.0;
}

float sample_mitchell(sampler2D plane, vec2 coord) {
    ivec2 size = textureSize(plane, 0);
    vec2 sample_position = coord*vec2(size) - 0.5;
    vec2 fraction = fract(sample_position);
    ivec2 base = ivec2(floor(sample_position));
    float value = 0.0;
    float weight_sum = 0.0;
    for (int y = -1; y <= 2; ++y) {
        float wy = mitchell_weight(float(y) - fraction.y);
        for (int x = -1; x <= 2; ++x) {
            float weight = wy*mitchell_weight(float(x) - fraction.x);
            ivec2 at = clamp(base + ivec2(x, y), ivec2(0), size-1);
            value += texelFetch(plane, at, 0).r*weight;
            weight_sum += weight;
        }
    }
    return value/weight_sum;
}

float sample_plane(sampler2D plane, vec2 coord) {
    return smooth_view == 1 ? sample_mitchell(plane, coord)
                            : texture(plane, coord).r;
}

float dither_hash(ivec2 pixel, int salt) {
    uint h = uint(pixel.x)*1973u + uint(pixel.y)*9277u + uint(salt)*104729u;
    h = (h ^ (h >> 16u))*0x45d9f3bu;
    h = (h ^ (h >> 16u))*0x45d9f3bu;
    h = h ^ (h >> 16u);
    return float(h & 0xffffffu)/16777216.0;
}

void main() {
    float y_code = sample_plane(plane_y, uv);
    float cb_code = sample_plane(plane_cb, uv);
    float cr_code = sample_plane(plane_cr, uv);
    // Values are code/127.5 - 1. Recover full-range Y and 8-bit BT.601 chroma
    // centered at code 128, matching Pillow's YCbCr conversion convention.
    float y = (y_code + 1.0)*0.5;
    float cb = cb_code*0.5 - 0.5/255.0;
    float cr = cr_code*0.5 - 0.5/255.0;
    vec3 rgb = vec3(y + 1.402*cr,
                    y - 0.344136*cb - 0.714136*cr,
                    y + 1.772*cb);
    if (dither_amount > 0.0) {
        ivec2 pixel = ivec2(gl_FragCoord.xy);
        rgb += dither_amount*(
            vec3(dither_hash(pixel, 2), dither_hash(pixel, 3),
                 dither_hash(pixel, 4)) +
            vec3(dither_hash(pixel, 5), dither_hash(pixel, 6),
                 dither_hash(pixel, 7)) - 1.0);
    }
    color = vec4(clamp(rgb, 0.0, 1.0), 1.0);
}
'''


class PictureRenderer:
    """Draws the received picture in one of the two VIEWS."""

    def __init__(self, context, adapt=lambda shader: shader):
        """``adapt``: changes a shader for this context (OpenGL ES)."""
        self.context = context
        self.view = 'tv'
        self._textures = []
        self._sizes = None
        self._program = context.program(
            vertex_shader=adapt(VERTEX_SHADER),
            fragment_shader=adapt(FLOAT_FRAGMENT_SHADER))
        for unit, name in enumerate(('plane_y', 'plane_cb', 'plane_cr')):
            self._program[name].value = unit
        self._array = context.vertex_array(self._program, [])

    @property
    def ready(self):
        return len(self._textures) == 3

    def upload(self, frame):
        import moderngl
        planes = float_planes(frame.values, frame.shapes)
        if self.view == 'tv':
            planes = tv_planes(planes)
        sizes = tuple((plane.shape[1], plane.shape[0]) for plane in planes)
        if sizes != self._sizes:
            for texture in self._textures:
                texture.release()
            self._textures = [
                self.context.texture(size, 1, plane.tobytes(), dtype='f4')
                for size, plane in zip(sizes, planes)]
            for texture in self._textures:
                texture.repeat_x = texture.repeat_y = False
                texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._sizes = sizes
        else:
            for texture, plane in zip(self._textures, planes):
                texture.write(plane.tobytes())

    def render(self, viewport):
        import moderngl
        if not self.ready:
            return
        self.context.viewport = viewport
        for unit, texture in enumerate(self._textures):
            texture.use(location=unit)
        tv = self.view == 'tv'
        self._program['smooth_view'].value = int(tv)
        self._program['dither_amount'].value = DITHER_AMOUNT if tv else 0.0
        self._array.render(mode=moderngl.TRIANGLES, vertices=3)

    def release(self):
        for item in (*self._textures, self._array, self._program):
            item.release()
        self._textures = []


def fit_viewport(framebuffer_size, image_aspect):
    """Return a centered letterbox viewport preserving the transmitted aspect."""
    width, height = (max(0, int(value)) for value in framebuffer_size)
    if width == 0 or height == 0 or image_aspect <= 0:
        return 0, 0, 0, 0
    window_aspect = width/height
    if window_aspect > image_aspect:
        view_height = height
        view_width = max(1, round(height*image_aspect))
    else:
        view_width = width
        view_height = max(1, round(width/image_aspect))
    return ((width-view_width)//2, (height-view_height)//2,
            view_width, view_height)


def whole_pixels(viewport, shape, aspect=None):
    """``viewport`` cut down so that every pixel of a (rows, columns) picture
    covers the same whole number of screen pixels; as it is when too small.

    ``aspect``: the picture's true width over height. V8 squeezes every shape
    into a 4:3 or 3:4 grid, so a pixel of another shape is not square: it is a
    whole number of screen pixels one way and a little longer the other way
    (by one screen pixel more or less from one to the next)."""
    x, y, width, height = viewport
    rows, cols = shape
    grid = cols/rows
    aspect = aspect if aspect and aspect > 0 else grid
    if abs(aspect/grid-1) <= .005:
        times = min(width//cols, height//rows)
        new = times*cols, times*rows
    elif aspect > grid:                         # wider: whole from top to bottom
        times = height//rows
        new = round(times*rows*aspect), times*rows
    else:
        times = width//cols
        new = times*cols, round(times*cols/aspect)
    if times < 1:
        return viewport
    new = min(new[0], width), min(new[1], height)
    return x+(width-new[0])//2, y+(height-new[1])//2, *new


def title_for_status(meter, details=False, view='tv'):
    """Keep receiver state visible without putting diagnostic widgets over video."""
    status = str(meter.get('status') or 'acquiring').upper()
    parts = ['Receiver', f'view {VIEWS[view]}']
    device = meter.get('device')
    if device is not None:
        rate = float(meter.get('capture_rate') or 0)/1000
        channels = meter.get('input_channels') or 1
        parts.append(f'{device} · {rate:g} kHz · {channels} ch')
    parts.append(status)
    index = meter.get('source_index')
    if index is not None:
        parts.append(f'index {index}')
    lag_ms = meter.get('lag_ms')
    if lag_ms is not None:
        parts.append(f'lag {lag_ms:+.0f} ms')
    if details:
        incoming = meter.get('input_fps') or 0.0
        gain = meter.get('auto_gain') or 1.0
        dropped = meter.get('dropped') or 0
        parts.extend((f'{incoming:.1f} fps', f'gain {gain:.1f}x',
                      f'drops {dropped}'))
    return '  |  '.join(parts)


def _diagnostic_image(size, diagnostics):
    """Build compact diagnostic cards at a low, fixed refresh rate."""
    width, height = size
    image = Image.new('RGBA', (max(1, width), max(1, height)),
                      (9, 16, 24, 224))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype('DejaVuSansMono.ttf', 14)
        heading_font = ImageFont.truetype('DejaVuSans.ttf', 13)
    except OSError:
        try:
            font = ImageFont.load_default(size=14)
            heading_font = ImageFont.load_default(size=13)
        except TypeError:
            font = heading_font = ImageFont.load_default()

    padding = 14
    gap = 12
    heading_height = 20
    status = diagnostics.get('status', ('ACQUIRING',))[0].upper()
    draw.text((padding, 3),
              f'{status}  ·  F full  ·  I info  ·  C setup  ·  Esc exit',
              fill=(132, 153, 173, 255), font=heading_font)
    specs = [
        ('SYNC  /  INDEX', 'sync'),
        ('DECODE  /  FLOW', 'decode'),
        ('INPUT  /  LEVEL', 'input'),
        ('PICTURE  /  SIGNAL', 'signal'),
    ]
    if 'audio' in diagnostics:
        specs.append(('AUDIO FIFO  /  XRUNS', 'audio'))
    if 'decode_cpu' in diagnostics:
        specs.append(('DECODE CPU', 'decode_cpu'))
    if 'resources' in diagnostics:
        specs.append(('GUI RESOURCES', 'resources'))
    columns = (2 if width < 600 else
               4 if width >= 720 and len(specs) > 6 else
               3 if len(specs) > 4 else 2)
    rows = (len(specs)+columns-1)//columns
    card_width = max(1, (width-2*padding-(columns-1)*gap)//columns)
    card_height = max(
        1, (height-2*padding-heading_height-(rows-1)*gap)//rows)
    for index, (heading, key) in enumerate(specs):
        col, row = index % columns, index // columns
        x = padding + col*(card_width+gap)
        y = padding+heading_height + row*(card_height+gap)
        box = (x, y, x+card_width, y+card_height)
        draw.rounded_rectangle(box, radius=5, fill=(19, 30, 41, 232),
                               outline=(50, 70, 89, 230), width=1)
        draw.text((x+10, y+7), heading, fill=(137, 162, 184, 255),
                  font=heading_font)
        line_y = y+26
        available_width = max(1, card_width-20)
        max_lines = max(0, (card_height-46)//17+1)
        lines = [str(line) for line in diagnostics.get(key, ())]
        visible_lines = lines[:max_lines]
        if len(lines) > max_lines and visible_lines:
            visible_lines[-1] = f'{visible_lines[-1]} …'
        for line in visible_lines:
            line = _fit_diagnostic_text(line, font, available_width)
            draw.text((x+10, line_y), line, fill=(227, 237, 245, 255),
                      font=font)
            line_y += 17
    return np.ascontiguousarray(np.asarray(image, dtype=np.uint8))


def _fit_diagnostic_text(text, font, width):
    """Keep diagnostic lines inside their card at compact window sizes."""
    text = str(text)
    if font.getlength(text) <= width:
        return text
    ellipsis = '…'
    while text and font.getlength(text+ellipsis) > width:
        text = text[:-1]
    return text+ellipsis if text else ellipsis


def run(frame_source, status_source, aspect_ratios, fullscreen=False,
        show_diagnostics=True, diagnostics_source=None,
        profile_cpu=False, image_only=False, stop_event=None, on_present=None,
        view='tv'):
    """Display new frames on a vsynced GL window, sleeping between events.
    ``view``: 'tv' or 'pixels' (VIEWS); the V key changes it.

    GLFW and ModernGL are imported here so headless receive stays independent
    of the graphics stack. The context is owned by this thread; decoded frames
    arrive through the receiver's latest-frame mailbox.
    """
    import glfw
    import moderngl

    if not glfw.init():
        raise RuntimeError('GLFW initialization failed')

    image_only = bool(image_only)
    fullscreen = bool(fullscreen or image_only)

    window = None
    picture = None
    overlay = None
    toolbar = None
    context = None
    overlay_program = None
    overlay_array = None
    try:
        glfw.default_window_hints()
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
        glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
        if image_only:
            glfw.window_hint(glfw.DECORATED, glfw.FALSE)
        monitor = glfw.get_primary_monitor() if fullscreen else None
        if fullscreen:
            mode = glfw.get_video_mode(monitor) if monitor else None
            width = mode.size.width if mode else 1280
            height = mode.size.height if mode else 720
        else:
            width, height = 960, 720
        title = 'Receiver · Image only' if image_only else 'Receiver'
        window = glfw.create_window(width, height, title, monitor, None)
        if not window:
            raise RuntimeError('GLFW could not create the receiver window')
        glfw.make_context_current(window)
        if image_only:
            glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_HIDDEN)
        glfw.swap_interval(1)

        context = moderngl.create_context(require=330)
        picture = PictureRenderer(context)
        picture.view = view
        overlay_program = context.program(
            vertex_shader=VERTEX_SHADER,
            fragment_shader=FRAGMENT_SHADER)
        overlay_program['image'].value = 0
        overlay_array = context.vertex_array(overlay_program, [])

        windowed_bounds = {'position': (80, 80), 'size': (960, 720)}
        is_fullscreen = bool(fullscreen)
        show_details = bool(show_diagnostics) and not image_only
        last_frame_generation = None
        uploaded = None                    # generation of the picture on the card
        last_presented_generation = None
        last_viewport = None
        last_title = None
        overlay_key = None
        toolbar_key = None
        toolbar_visible = not is_fullscreen
        last_ui_activity = time.monotonic()
        toolbar_hits = toolbar_layout(width)
        last_overlay_update = 0.0
        last_window_size = (width, height)
        profile_wall = time.monotonic()
        profile_process = time.process_time()
        profile_thread = time.thread_time()

        def toggle_fullscreen():
            nonlocal is_fullscreen, toolbar_visible, last_ui_activity
            nonlocal toolbar_key, dirty
            primary = glfw.get_primary_monitor()
            if primary is None:
                return
            if is_fullscreen:
                x, y = windowed_bounds['position']
                w, h = windowed_bounds['size']
                glfw.set_window_monitor(window, None, x, y, w, h,
                                        glfw.DONT_CARE)
                is_fullscreen = False
            else:
                windowed_bounds['position'] = glfw.get_window_pos(window)
                windowed_bounds['size'] = glfw.get_window_size(window)
                mode = glfw.get_video_mode(primary)
                glfw.set_window_monitor(window, primary, 0, 0,
                                        mode.size.width, mode.size.height,
                                        mode.refresh_rate)
                is_fullscreen = True
            toolbar_visible = not is_fullscreen
            last_ui_activity = time.monotonic()
            toolbar_key = None
            dirty = True

        def on_cursor_position(_window, _x, y):
            nonlocal toolbar_visible, last_ui_activity, toolbar_key, dirty
            if not is_fullscreen or image_only:
                return
            now = time.monotonic()
            if toolbar_visible:
                last_ui_activity = now
            elif y <= FULLSCREEN_TOOLBAR_EDGE:
                toolbar_visible = True
                last_ui_activity = now
                toolbar_key = None
                dirty = True

        def change_view():
            nonlocal last_title, uploaded
            picture.view = 'tv' if picture.view == 'pixels' else 'pixels'
            last_title = uploaded = None

        def on_key(_window, key, _scancode, action, _mods):
            nonlocal show_details, last_title
            nonlocal toolbar_key, dirty, toolbar_visible, last_ui_activity
            if action != glfw.PRESS:
                return
            if image_only:
                if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
                    glfw.set_window_should_close(window, True)
                return
            was_hidden = not toolbar_visible
            toolbar_visible = True
            last_ui_activity = time.monotonic()
            if was_hidden:
                toolbar_key = None
                dirty = True
            if key == glfw.KEY_F:
                toggle_fullscreen()
            elif key == glfw.KEY_I:
                show_details = not show_details
                last_title = None
            elif key == glfw.KEY_V:
                change_view()
            elif key == glfw.KEY_ESCAPE:
                if is_fullscreen:
                    toggle_fullscreen()
                else:
                    glfw.set_window_should_close(window, True)
            toolbar_key = None
            dirty = True

        glfw.set_key_callback(window, on_key)
        glfw.set_cursor_pos_callback(window, on_cursor_position)
        dirty = True

        def on_mouse_button(_window, button, action, _mods):
            nonlocal show_details, toolbar_key, last_title, dirty
            nonlocal toolbar_visible, last_ui_activity
            if button != glfw.MOUSE_BUTTON_LEFT or action != glfw.PRESS:
                return
            if not image_only:
                was_hidden = not toolbar_visible
                toolbar_visible = True
                last_ui_activity = time.monotonic()
                if was_hidden:
                    toolbar_key = None
                    dirty = True
                    return
            x, y = glfw.get_cursor_pos(window)
            key = next((name for name, rect in toolbar_hits.items()
                        if _contains(rect, x, y)), None)
            if key == 'view_button':
                change_view()
            elif key == 'panel_button':
                show_details = not show_details
                last_title = None
            elif key == 'fullscreen_button':
                toggle_fullscreen()
            toolbar_key = None
            dirty = True

        glfw.set_mouse_button_callback(window, on_mouse_button)

        def on_refresh(_window):
            nonlocal dirty
            dirty = True

        glfw.set_window_refresh_callback(window, on_refresh)
        while (not glfw.window_should_close(window) and
               not (stop_event is not None and stop_event.is_set())):
            # Wait for input/resize events; this caps polling at 60 Hz without
            # consuming a CPU core while the decoder has no new picture.
            glfw.wait_events_timeout(1/60)

            meter = status_source()
            title = title_for_status(meter, show_details, picture.view)
            if title != last_title:
                glfw.set_window_title(window, title)
                last_title = title

            frame = frame_source()
            if frame is not None and frame.generation != last_frame_generation:
                last_frame_generation = frame.generation
                dirty = True

            if frame is not None and frame.generation != uploaded:
                picture.upload(frame)
                uploaded = frame.generation
                dirty = True

            now = time.monotonic()
            if is_fullscreen and not image_only:
                cursor_y = glfw.get_cursor_pos(window)[1]
                toolbar_was_visible = toolbar_visible
                if cursor_y <= FULLSCREEN_TOOLBAR_EDGE:
                    toolbar_visible = True
                elif (toolbar_visible and
                      now-last_ui_activity >= FULLSCREEN_TOOLBAR_HIDE_SECONDS):
                    toolbar_visible = False
                if toolbar_visible != toolbar_was_visible:
                    toolbar_key = None
                    dirty = True
            details_visible = (show_details and
                               (not is_fullscreen or toolbar_visible))
            window_size = glfw.get_window_size(window)
            if details_visible and diagnostics_source is not None and (
                    now-last_overlay_update >= .2 or
                    window_size != last_window_size):
                last_overlay_update = now
                last_window_size = window_size
                diagnostics = diagnostics_source()
                key = tuple((name, tuple(lines))
                            for name, lines in diagnostics.items())
                if key != overlay_key:
                    logical_w = max(320, int(window_size[0]))
                    logical_h = max(160, round(window_size[1]*.36))
                    overlay_pixels = _diagnostic_image(
                        (logical_w, logical_h), diagnostics)
                    if overlay is not None:
                        overlay.release()
                    overlay = context.texture(
                        (logical_w, logical_h), 4,
                        data=overlay_pixels.tobytes(), dtype='f1')
                    overlay.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    overlay.repeat_x = False
                    overlay.repeat_y = False
                    overlay_key = key
                    dirty = True
            elif not details_visible and overlay is not None:
                overlay.release()
                overlay = None
                overlay_key = None
                dirty = True

            fb_size = glfw.get_framebuffer_size(window)
            window_size = glfw.get_window_size(window)
            toolbar_fb_height = 0
            show_toolbar = (not image_only and
                            (not is_fullscreen or toolbar_visible))
            if show_toolbar:
                toolbar_state = (window_size, picture.view, show_details,
                                 toolbar_visible, is_fullscreen)
                toolbar_size = (max(320, int(window_size[0])), 48)
                if (toolbar is None or toolbar.size != toolbar_size or
                        toolbar_key != toolbar_state):
                    toolbar_pixels = _toolbar_image(
                        window_size, picture.view, show_details)
                    if toolbar is not None:
                        toolbar.release()
                    toolbar = context.texture(
                        toolbar_size, 4, data=toolbar_pixels.tobytes(), dtype='f1')
                    toolbar.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    toolbar.repeat_x = False
                    toolbar.repeat_y = False
                    toolbar_key = toolbar_state
                    toolbar_hits = toolbar_layout(window_size[0])
                    dirty = True
                toolbar_fb_height = (
                    round(fb_size[1]*toolbar_size[1]/window_size[1])
                    if window_size[1] else 0)
            else:
                toolbar_hits = {}
            ratio = (getattr(frame, 'ratio', None) or
                     aspect_ratios[frame.aspect & 7]
                     if frame is not None else 4/3)
            panel_height = (round(fb_size[1]*.36)
                            if details_visible and overlay is not None else 0)
            picture_area = (fb_size[0], max(
                0, fb_size[1]-panel_height-toolbar_fb_height))
            picture_viewport = fit_viewport(picture_area, ratio)
            viewport = ((picture_viewport[0],
                         panel_height+picture_viewport[1],
                         picture_viewport[2], picture_viewport[3]))
            if frame is not None and picture.view == 'pixels':
                viewport = whole_pixels(viewport, frame.shapes[0], ratio)
            if viewport != last_viewport:
                last_viewport = viewport
                dirty = True
            if dirty and viewport[2] and viewport[3]:
                context.viewport = (0, 0, *fb_size)
                context.clear(.025, .032, .045, 1.0)
                if frame is not None:
                    picture.render(viewport)
                if details_visible and overlay is not None and panel_height:
                    context.enable(moderngl.BLEND)
                    context.blend_func = (moderngl.SRC_ALPHA,
                                          moderngl.ONE_MINUS_SRC_ALPHA)
                    context.viewport = (0, 0, fb_size[0], panel_height)
                    overlay.use(location=0)
                    overlay_array.render(mode=moderngl.TRIANGLES, vertices=3)
                    context.disable(moderngl.BLEND)
                if show_toolbar and toolbar is not None and toolbar_fb_height:
                    context.enable(moderngl.BLEND)
                    context.blend_func = (moderngl.SRC_ALPHA,
                                          moderngl.ONE_MINUS_SRC_ALPHA)
                    context.viewport = (0, fb_size[1]-toolbar_fb_height,
                                        fb_size[0], toolbar_fb_height)
                    toolbar.use(location=0)
                    overlay_array.render(mode=moderngl.TRIANGLES, vertices=3)
                    context.disable(moderngl.BLEND)
                glfw.swap_buffers(window)
                if (frame is not None and on_present is not None and
                        frame.generation != last_presented_generation):
                    last_presented_generation = frame.generation
                    on_present(frame)
                dirty = False

            if profile_cpu:
                elapsed = time.monotonic()-profile_wall
                if elapsed >= 5.0:
                    process_cpu = time.process_time()-profile_process
                    thread_cpu = time.thread_time()-profile_thread
                    print(
                        'Viewer CPU over '
                        f'{elapsed:.1f}s: process {100*process_cpu/elapsed:.1f}% '
                        f'(all threads), UI {100*thread_cpu/elapsed:.1f}% '
                        '(viewer thread; event waits excluded)',
                        file=sys.stderr, flush=True)
                    profile_wall = time.monotonic()
                    profile_process = time.process_time()
                    profile_thread = time.thread_time()
    finally:
        if overlay_array is not None:
            overlay_array.release()
        if overlay_program is not None:
            overlay_program.release()
        if picture is not None:
            picture.release()
        if overlay is not None:
            overlay.release()
        if toolbar is not None:
            toolbar.release()
        if context is not None:
            context.release()
        if window is not None:
            glfw.destroy_window(window)
        glfw.terminate()
