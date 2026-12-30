"""``main.py --mode modem``: the pictures of the picture folders sent as sound, on
the application's own image clock.

Loading, layering and timing are here. A picture becomes a packet in the live
sender's encoder (tools/v8_sender.py), so both send the same.
"""
import json
import math
import sys
from pathlib import Path
import time
import wave

import numpy as np

from animation_modem.audio_common import device, pair, pcm
from animation_modem.resampling import speed_length, speed_resample
from animation_modem.playback import PacketOutput, latency
from animation_modem import wire


def _wav_packet_limit(frames, speed, ips, pingpong, packet_count=0,
                      cycles=None):
    """Return the finite packet count for an offline IPS-paced WAV."""
    if packet_count:
        return int(packet_count)
    span = (wire.loop_period(frames, pingpong) * int(cycles)
            if cycles is not None else frames)
    return max(1, math.ceil(span * wire.PULSE_FPS * speed / float(ips)))


def fixed_pair(value):
    if value is None:
        return None
    try:
        result = tuple(int(v) for v in value.split(','))
        if len(result) != 2 or min(result) < 0:
            raise ValueError()
        return result
    except ValueError:
        raise ValueError('--modem-pair needs zero-based face,float indices, e.g. 1,0')


def send_args(args):
    """The live sender's arguments for ``main.py --mode modem``: its shipped
    defaults, and what --modem-send-arg adds."""
    from tools import modem_live
    # The encode opens no device; the name only satisfies the parser.
    parsed = modem_live.parser().parse_args(
        ['send', '--device', 'main.py',
         *(getattr(args, 'modem_send_arg', None) or ())])
    # A file is never late: its pictures get all the time they need.
    parsed.write = getattr(args, 'modem_wav', None)
    parsed.speed = float(getattr(args, 'modem_speed', 1.0))
    return parsed


def encoded_picture(encoder, library, index, main_folder, float_folder, *,
                    background=(4, 4, 4), rotation=0, mirror=False):
    """(picture, aspect code): one composited picture, loaded and made ready as
    the live sender does."""
    from tools.modem_capture import CapturedFrame
    image = library.composite(index, main_folder, float_folder,
                              background, rotation, mirror)
    return encoder.frame_values(
        CapturedFrame(np.asarray(image.convert('RGB')), image.size))


def wire_packet(encoder, value, aspect_code, absolute, source_index, *,
                loop=None, direction=1):
    """One 48 kHz packet of a picture, numbered ``absolute`` and carrying
    ``source_index`` and the loop."""
    stamps = {} if loop is None else {int(source_index): (loop, direction)}
    return encoder.wire_audio([value], [aspect_code], absolute,
                              [int(source_index)], stamps)


class PicturesAhead:
    """One current/next picture handoff for timestamped audio packets.

    Each job loads, composites and prepares an exact source index. The live
    application uses ``wait_exact`` and rejects expired audio reservations;
    it never substitutes the legacy ``take`` helper's nearest-ready picture.
    """

    def __init__(self, make, frames, workers=1, keep=2):
        from collections import OrderedDict
        from concurrent.futures import ThreadPoolExecutor
        self._make = make
        self.frames = max(1, int(frames))
        self.keep = int(keep)
        self._jobs = OrderedDict()
        self._pool = ThreadPoolExecutor(max_workers=workers,
                                        thread_name_prefix='modem-ahead')
        self.exact = self.nearest = self.waited = 0

    def request(self, index, folders):
        key = (int(index), tuple(int(v) for v in folders))
        if key in self._jobs:
            self._jobs.move_to_end(key)
            return
        self._jobs[key] = self._pool.submit(self._make, *key)
        while len(self._jobs) > self.keep:
            _old, future = self._jobs.popitem(last=False)
            future.cancel()                    # not started yet: skip it

    def _distance(self, a, b):
        d = abs(int(a)-int(b)) % self.frames
        return min(d, self.frames-d)

    def take(self, index, folders, wait_seconds=0.0):
        """(index sent, (values, aspect)): the picture for ``index`` if it is
        finished, else the nearest finished one for these folders. An optional
        bounded exact-job wait precedes fallback; with no ready job, wait."""
        folders = tuple(int(v) for v in folders)
        key = (int(index), folders)
        exact = self._jobs.get(key)
        if exact is not None and not exact.done() and wait_seconds > 0:
            from concurrent.futures import TimeoutError
            try:
                result = exact.result(timeout=wait_seconds)
            except TimeoutError:
                pass
            else:
                self.exact += 1
                return key[0], result
        if exact is not None and exact.done() and not exact.cancelled():
            self.exact += 1
            return key[0], exact.result()
        ready = [(self._distance(i, index), i, future)
                 for (i, f), future in self._jobs.items()
                 if f == folders and future.done() and not future.cancelled()
                 and future.exception() is None]
        if ready:
            _d, i, future = min(ready, key=lambda item: item[:2])
            self.nearest += 1
            return i, future.result()
        self.request(index, folders)
        self.waited += 1
        return key[0], self._jobs[key].result()

    def wait_exact(self, index, folders):
        """Prime a specific job; nearest-ready fallback is only for playback."""
        self.request(index, folders)
        key = (int(index), tuple(int(v) for v in folders))
        return key[0], self._jobs[key].result()

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._jobs.clear()


def encoder_packet(encoder, library, absolute, source_index, selection, *,
                   background=(4, 4, 4), rotation=0, mirror=False,
                   loop=None, direction=1):
    """One 48 kHz packet of the composited picture, carrying ``source_index``
    and the loop."""
    index, main_folder, float_folder = selection
    value, aspect_code = encoded_picture(
        encoder, library, index, main_folder, float_folder,
        background=background, rotation=rotation, mirror=mirror)
    audio = wire_packet(encoder, value, aspect_code, absolute, source_index,
                        loop=loop, direction=direction)
    return audio, _packet_report(encoder, audio, absolute, source_index,
                                 main_folder, float_folder, aspect_code)


def _packet_report(encoder, audio, absolute, source_index, main_folder,
                   float_folder, aspect_code):
    return {
        'frame': absolute,
        'source_index': source_index,
        'face_folder': main_folder,
        'float_folder': float_folder,
        'aspect_code': aspect_code,
        'packet_samples': len(audio),
        'peak': float(np.max(np.abs(audio))) if audio.size else 0.0,
        'pcm_clip_samples': int(np.count_nonzero(np.abs(audio) >= 1.0)),
        'profile': encoder.wire.wire_profile,
    }


def _folders(args, library, index, selected, previous):
    if selected is not None:
        return selected, index
    from folder_selector import update_folder_selection, folder_dictionary
    if index != previous:
        update_folder_selection(index, len(library.floats), len(library.mains))
    return folder_dictionary['Main_and_Float_Folders'], index


def _open_midi_input(index_calculator):
    """Open the selected legacy MIDI clock before the live send loop polls it."""
    if not index_calculator.midi_mode:
        return None
    midi = index_calculator.midi_control
    if midi is None or not midi.mido.get_input_names():
        raise RuntimeError('A MIDI clock was selected, but no MIDI input is available')
    midi.midi_control_stuff_main()
    if midi.input_port is None:
        raise RuntimeError('The MIDI clock input could not be opened')
    return midi.input_port


def run_modem(args):
    from tools.modem_runtime import blas_budget
    with blas_budget():
        return _run_modem(args)


def _run_modem(args):
    import settings
    import index_calculator

    from modem_image_source import RuntimeImageLibrary
    # Modem mode returns before main.py's shared list-refresh path. Always
    # rebuild, so lists of a previous source directory cannot leak into this run.
    library = RuntimeImageLibrary(rebuild=True, capacity=1)
    if library.frames > wire.MAX_SOURCE_INDEX + 1:
        raise ValueError('A packet can number at most 32767 source frames')

    selected = fixed_pair(getattr(args, 'modem_pair', None))
    if selected is not None:
        if selected[0] >= len(library.mains) or selected[1] >= len(library.floats):
            raise ValueError('--modem-pair is outside the folder lists')
    elif len(library.mains) < 2:
        raise ValueError('The live selector needs a rest folder plus another face folder; '
                         'use --modem-pair 0,0 for one pair')
    if getattr(args, 'modem_wav', None) and selected is None:
        raise ValueError('--modem-wav requires --modem-pair, e.g. 1,0')

    background = getattr(settings, 'BACKGROUND_COLOR', (4, 4, 4))
    rotation = getattr(args, 'rotation', None)
    rotation = rotation if rotation is not None else getattr(settings, 'INITIAL_ROTATION', 0)
    mirror = getattr(args, 'mirror', None)
    mirror = mirror if mirror is not None else bool(getattr(settings, 'INITIAL_MIRROR', 0))
    from tools import modem_live
    encoder = modem_live.build_send_encoder(send_args(args))
    encoder.warmup()

    channels = pair(args.modem_channels)
    output_latency = latency(args.modem_latency)
    index_calculator.set_clock_mode(args.modem_clock)
    index_calculator.png_paths_len = library.frames
    index_calculator.frame_duration = args.modem_frame_duration
    if index_calculator.midi_mode and args.modem_time_offset_ms:
        raise ValueError('--modem-time-offset-ms requires the free clock; MIDI events cannot be predicted')
    prepare_ms = args.modem_prepare_ms
    receive_margin_ms = args.modem_receive_margin_ms + args.modem_time_offset_ms
    index_offset_ns = round(getattr(args, 'modem_index_offset_ms', 0.0) * 1_000_000)
    # Loop constants the packets carry in turn: N and the loop phase p (the
    # clock epoch reduced modulo the loop), so any receiver with a correct
    # clock can rebuild the live index and measure how late its picture is.
    # Under a MIDI clock the index does not follow wall time: send N only.
    pingpong = bool(settings.PINGPONG)
    if index_calculator.midi_mode:
        loop = wire.LoopInfo(library.frames, wire.LOOP_NO_CLOCK, pingpong)
    else:
        loop = wire.LoopInfo.from_epoch(library.frames, index_calculator.launch_time,
                                       pingpong)
    previous = None
    sent = 0
    speed = float(getattr(args, 'modem_speed', 1.0))
    if (not math.isfinite(speed) or
            not wire.MIN_PLAYBACK_SPEED <= speed <= wire.MAX_PLAYBACK_SPEED):
        raise SystemExit(
            f'[MODEM] --modem-speed must be between '
            f'{wire.MIN_PLAYBACK_SPEED:g} and {wire.MAX_PLAYBACK_SPEED:g}')
    print(f'[MODEM] {library.root}: {library.frames} images, '
          f'{len(library.mains)} face / {len(library.floats)} float folders; '
          f'wire {wire.PULSE_FPS*speed:.3f} fps at {speed:g}x, '
          f'source {settings.IPS:g} IPS, '
          f'loop N={loop.frames} p='
          f'{"none (MIDI clock)" if not loop.clocked else loop.phase} ; '
          f'picture on {encoder.wire.side}, '
          f'shape {encoder.wire.layout}')

    def make_packet(absolute, index, folders, at_time_ns=None):
        started = time.perf_counter()
        # Which way the loop is going at this packet's moment: a ping-pong
        # index alone cannot say, and the receiver needs it to compare with
        # its own clock.
        direction = (wire.loop_direction(wire.loop_ticks(at_time_ns), loop)
                     if loop.clocked and at_time_ns is not None else 1)
        audio, report = encoder_packet(
            encoder, library, absolute, index, (index, *folders),
            background=background, rotation=rotation, mirror=mirror,
            loop=loop, direction=direction)
        report['direction'] = direction
        report['encode_ms'] = (time.perf_counter() - started) * 1000
        report['fifo_hits'] = library.fifo_hits
        report['source_index_misses'] = library.index_misses
        return audio, report

    def prefetch(index, folders, next_index=None):
        library.prefetch(index, *folders)
        if next_index is None:
            next_index = (index + 1) % library.frames
        if library.frames > 1 and next_index != index:
            library.prefetch(next_index, *folders)

    if getattr(args, 'modem_wav', None):
        path = Path(args.modem_wav)
        path.parent.mkdir(parents=True, exist_ok=True)
        packet_samples = speed_length(wire.PULSE_FRAME, wire.RATE, speed)
        # A WAV has no wall clock, so synthesize the same free-clock timeline
        # the live sender samples.  One default pass therefore lasts
        # library.frames / settings.IPS seconds, regardless of packet rate or
        # playback speed.  A requested cycle uses the full folded loop period:
        # 2N ticks for ping-pong, N for a one-way loop.
        limit = _wav_packet_limit(
            library.frames, speed, settings.IPS, pingpong,
            packet_count=args.modem_frames, cycles=args.modem_cycles)
        try:
            with wave.open(str(path), 'wb') as sink:
                sink.setparams((2, 2, wire.RATE, 0, 'NONE', 'not compressed'))
                folders = selected or (0, 0)
                for n in range(limit):
                    at_time_ns = (index_calculator.launch_time +
                                  (n * packet_samples * 1_000_000_000) // wire.RATE)
                    index, _ = index_calculator.calculate_free_clock_index(
                        library.frames, pingpong, at_time_ns=at_time_ns,
                        publish=False)
                    next_at_time_ns = (index_calculator.launch_time +
                                       ((n + 1) * packet_samples * 1_000_000_000)
                                       // wire.RATE)
                    next_index, _ = index_calculator.calculate_free_clock_index(
                        library.frames, pingpong,
                        at_time_ns=next_at_time_ns, publish=False)
                    prefetch(index, folders, next_index)
                    audio, report = make_packet(n + 1, index, folders,
                                                at_time_ns)
                    sink.writeframesraw(pcm(speed_resample(audio, wire.RATE, speed)))
                    if args.modem_log_frames:
                        print(json.dumps(report), flush=True)
            print(f'[MODEM] Wrote {limit} packets to {path}')
        finally:
            library.close()
        return

    retry_seconds = 1 / (settings.FPS or 60)
    midi_input = None
    # Pictures are loaded and encoded ahead by workers; the send loop hands
    # a finished one to the wire at its slot.
    ahead = PicturesAhead(
        lambda index, folders: encoded_picture(
            encoder, library, index, *folders, background=background,
            rotation=rotation, mirror=mirror),
        library.frames)
    # Those workers run alongside the audio callback, which needs Python's
    # lock within one output buffer (2.7 ms at low latency). Python hands the
    # lock over every 5 ms by default; hand it over sooner.
    switch_interval = sys.getswitchinterval()
    sys.setswitchinterval(min(switch_interval, .0005))
    # Resolve initial folders before opening audio. Exact priming below uses
    # the opened device's cadence and its reserved presentation timestamp.
    now_ns = time.time_ns()
    first, _ = index_calculator.calculate_free_clock_index(
        library.frames, settings.PINGPONG, at_time_ns=now_ns,
        time_offset_ns=index_offset_ns, publish=False)
    first = max(0, min(int(first), library.frames - 1))
    first_folders, previous = _folders(args, library, first, selected, previous)
    try:
        midi_input = _open_midi_input(index_calculator)
        with PacketOutput(device(args.scope_device), channels, output_latency,
                          frame=wire.PULSE_FRAME, packet=wire.PULSE_FRAME,
                          speed=speed,
                          block=getattr(args, 'modem_block_samples', None)) as output:
            print(f'[MODEM] output {output.rate:g} Hz, {output.fps:.2f} fps')
            packet_ns = round(output.emit_frame/output.rate * 1_000_000_000)
            # The opened device determines cadence and latency. Prime around
            # the reserved receiver presentation time before the first packet.
            startup_slot = None
            if not index_calculator.midi_mode:
                startup_slot = output.reserve(max(prepare_ms, 500), receive_margin_ms)
                first_target = startup_slot.target_time_ns
                priming = []
                for step in range(2):
                    wanted, _ = index_calculator.calculate_free_clock_index(
                        library.frames, settings.PINGPONG,
                        at_time_ns=first_target + step * packet_ns,
                        time_offset_ns=index_offset_ns, publish=False)
                    if step == 0:
                        first_folders, previous = _folders(
                            args, library, wanted, selected, previous)
                    priming.append(wanted)
                    ahead.request(wanted, first_folders)
                for wanted in priming:
                    ahead.wait_exact(wanted, first_folders)
            while not args.modem_frames or sent < args.modem_frames:
                started = time.perf_counter()
                output.wait_ready()
                index, _ = index_calculator.update_index(library.frames, settings.PINGPONG)
                index = max(0, min(int(index), library.frames - 1))
                slot = None
                target_time_ns = None
                next_index = None
                if not index_calculator.midi_mode:
                    if sent == 0 and startup_slot is not None:
                        slot, startup_slot = startup_slot, None
                    else:
                        slot = output.reserve(prepare_ms, receive_margin_ms)
                    if slot is not None:
                        target_time_ns = slot.target_time_ns
                        index, _ = index_calculator.calculate_free_clock_index(
                            library.frames, settings.PINGPONG,
                            at_time_ns=target_time_ns,
                            time_offset_ns=index_offset_ns, publish=False)
                        index = max(0, min(int(index), library.frames - 1))
                        next_at_time_ns = (
                            target_time_ns +
                            round(output.emit_frame/output.rate * 1_000_000_000))
                        next_index, _ = index_calculator.calculate_free_clock_index(
                            library.frames, settings.PINGPONG,
                            at_time_ns=next_at_time_ns,
                            time_offset_ns=index_offset_ns, publish=False)
                        next_index = max(0, min(int(next_index),
                                                library.frames - 1))
                folders, previous = _folders(args, library, index, selected, previous)
                # Ask for this packet's picture and the next few packets'
                # (by the clock at their send times), then take the finished
                # one for this slot.
                upcoming = [index]
                for step in range(1, 2):
                    if target_time_ns is None:
                        break  # A future MIDI event is not predictable.
                    later, _ = index_calculator.calculate_free_clock_index(
                        library.frames, settings.PINGPONG,
                        at_time_ns=target_time_ns + step*packet_ns,
                        time_offset_ns=index_offset_ns, publish=False)
                    upcoming.append(max(0, min(int(later), library.frames - 1)))
                for wanted in upcoming:
                    ahead.request(wanted, folders)
                handoff = time.perf_counter()
                # Never substitute a nearby picture for a timestamped index.
                # If preparation is late, submit rejects the expired slot and
                # the next iteration samples a fresh presentation timestamp.
                sent_index, (value, aspect_code) = ahead.wait_exact(index, folders)
                direction = (wire.loop_direction(wire.loop_ticks(target_time_ns), loop)
                             if loop.clocked and target_time_ns is not None else 1)
                audio = wire_packet(encoder, value, aspect_code, sent + 1,
                                    sent_index, loop=loop, direction=direction)
                report = _packet_report(encoder, audio, sent + 1, sent_index,
                                        *folders, aspect_code)
                report.update(direction=direction, wanted_index=index,
                              exact_picture=sent_index == index,
                              encode_ms=(time.perf_counter()-handoff)*1000)
                report['fifo_hits'] = library.fifo_hits
                report['source_index_misses'] = library.index_misses
                prepare_ms = max(args.modem_prepare_ms, report['encode_ms'] * 1.5)
                if output.submit(audio, slot):
                    sent += 1
                    if args.modem_log_frames:
                        report['target_time_ns'] = target_time_ns
                        print(json.dumps(report), flush=True)
                else:
                    # A missed reservation leaves the output ready. Yield before
                    # recomputing/re-encoding rather than retrying in a tight loop.
                    delay = retry_seconds - (time.perf_counter() - started)
                    if delay > 0:
                        time.sleep(delay)
            output.finish()
    finally:
        ahead.close()
        sys.setswitchinterval(switch_interval)
        try:
            if midi_input is not None:
                midi_input.close()
        finally:
            library.close()
