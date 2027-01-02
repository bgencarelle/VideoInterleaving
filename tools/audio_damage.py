#!/usr/bin/env python3
"""How pictures come through damaged sound: the one test for comparing modem versions.

The kinds of damage and their strengths are published ones, not ours:

RAW-Bench (Sony, Interspeech 2025, github.com/SonyResearch/raw_bench): 18 of its
    20 kinds. "mild" is the limit up to which its listeners barely noticed the
    damage, "strong" the far end of its range: audible, still acceptable. Left
    out: the two neural codecs.
Audio Degradation Toolbox (Mauch & Ewert, ISMIR 2013): its real-world chains.
Ours: the files a recording is likely to be kept in, MP3 and AAC, with the picture on
    one channel and nothing or a film's sound on the other.
ChowTape (Chowdhury, github.com/jatinchowdhury18/AnalogTapeModel): the real tape
    plugin, official Linux build. Needs ``pip install pedalboard``.

Written anew after their settings. Background noise and rooms come from the
toolbox's recordings (GPL; fetched into tmp/, never committed), where RAW-Bench
uses other collections; the equaliser is close to theirs, not the same.

    .venv/bin/python tools/audio_damage.py fetch          # the recordings, once
    .venv/bin/python tools/audio_damage.py run --out tmp/damage/new
    .venv/bin/python tools/audio_damage.py run --tree ../old --out tmp/damage/old
    .venv/bin/python tools/audio_damage.py compare Old=tmp/damage/old New=tmp/damage/new

``run`` sends 24 pictures as one stream through the real sender, damages the
sound and gives it to the real receiver, once for each kind. ``--tree``: another
checkout (V8 built) whose sender and receiver are used. ``compare`` prints a table
and writes labelled picture sheets: look at those first, the numbers second.
"""
import argparse
import contextlib
import hashlib
import importlib
import io
import itertools
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile
from scipy.signal import fftconvolve, lfilter, resample_poly

ROOT = Path(__file__).resolve().parent.parent
RECORDINGS = ROOT/'tmp/audio_damage/recordings'
SOURCE = ('https://media.githubusercontent.com/media/sevagh/'
          'audio-degradation-toolbox/master/samples/')
CHOW = ROOT/'tmp/audio_damage/chowtape'
CHOW_DEB = ('https://github.com/jatinchowdhury18/AnalogTapeModel/releases/download/'
            'v2.11.4/ChowTapeModel-Linux-x64-2.11.4.deb',
            '71aaae1c454ac83ac16b248d4cc99c12bf6d11452a87376fcb6b1e79060e3a5c')
SHA256 = {
    'IR_GoogleNexusOneFrontMic':
        'a5582971dfe2c13a9ff0119711bae245b2bae503a5f8ecf3ab53fc00ad1246a6',
    'IR_GoogleNexusOneFrontSpeaker':
        'e9406b20731d6991681f188897083c7c3a8d7239562673dd29f91bd8bf4d741b',
    'IR_GreatHall':
        '77493d64f1260c39e905dad8071aeb8b6486f69d4a13ca5f4f7241482a176dfd',
    'IR_VinylPlayer1960':
        '2a84e2d8b99889a3b808dd19b0179bea8e5201a5f7daf968a8efc0bd9db72d55',
    'Noise_OldDustyRecording':
        '7ce53022adde457e32ba9a2d839ec00664e274afd0bd705fbc5eebee9d4f1ab9',
    'restaurant08':
        'ada1f0cae6349aa1ca62e0bbc96b706cf136273dc2cacafd82b23524f4f97f45',
}
RATE = 48_000
COUNT = 24                              # pictures sent
SIDE = 3                                # and so many again before and after them
LOOK = range(0, COUNT, 3)               # those that are kept, scored and shown


# --- the damage: functions of (sound, strength, random generator) ---------

def recording(name):
    path = RECORDINGS/f'{name}.wav'
    if not path.exists():
        raise FileNotFoundError(f'{path}: run "tools/audio_damage.py fetch"')
    rate, x = wavfile.read(path)
    x = x/np.iinfo(x.dtype).max if x.dtype.kind == 'i' else x.astype(float)
    step = np.gcd(rate, RATE)
    return x if rate == RATE else resample_poly(x, RATE//step, rate//step)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def add(x, noise, snr_db):
    noise = np.resize(noise, len(x))
    return x+noise*rms(x)/rms(noise)*10**(-snr_db/20)


def white(x, snr_db, rng):
    return add(x, rng.normal(size=len(x)), snr_db)


def pink(x, snr_db, rng):
    spectrum = np.fft.rfft(rng.normal(size=len(x)))
    return add(x, np.fft.irfft(spectrum/np.sqrt(np.arange(len(spectrum))+1.),
                               len(x)), snr_db)


def biquad(x, hz, high):
    """The usual second-order filter with Q = 0.707, as torchaudio's."""
    w = 2*np.pi*hz/RATE
    alpha, c = np.sin(w)/np.sqrt(2), np.cos(w)
    b = ([(1+c)/2, -(1+c), (1+c)/2] if high else [(1-c)/2, 1-c, (1-c)/2])
    return lfilter(b, [1+alpha, -2*c, 1-alpha], x)


@njit                                   # not cached: with --tree, `tools` is another one
def _squash(x, threshold_db, ratio, attack_ms, release_ms):
    """pydub's compressor: the level over the last ``attack_ms``, gain in ramps."""
    window = max(int(attack_ms*RATE/1000), 1)
    up, down = attack_ms*RATE/1000, release_ms*RATE/1000
    limit = 10**(threshold_db/20)
    out = x.copy()
    energy = less = 0.
    for i in range(len(x)):
        energy += x[i]**2-(x[i-window]**2 if i >= window else 0.)
        level = np.sqrt(max(energy, 0.)/window)
        over = max(20*np.log10(level/limit), 0.) if level > 0 else 0.
        most = (1-1/ratio)*over
        if level > limit and less <= most:
            less = min(less+most/up, most)
        else:
            less = max(less-most/down, 0.)
        out[i] *= 10**(-less/20)
    return out


def compress(x, threshold_db, ratio, attack_ms=5., release_ms=50.):
    peak = np.abs(x).max()
    return peak*_squash(x/peak, float(threshold_db), float(ratio),
                        float(attack_ms), float(release_ms))


def room(x, name, direct_db=None):
    """Heard as recorded there. ``direct_db``: the first 5 ms over the rest."""
    ir = recording(name)
    ir = ir[np.argmax(np.abs(ir) > .05*np.abs(ir).max()):]
    if direct_db is not None:
        first = RATE//200
        direct, rest = ir[:first], ir[first:RATE//2]
        have = 10*np.log10(np.sum(direct**2)/np.sum(rest**2))
        ir = np.concatenate([direct, rest*10**((have-direct_db)/20)])
    y = fftconvolve(x, ir)[:len(x)]
    return y*rms(x)/rms(y)


def equalise(x, most, rng):
    """A chain of bell filters, one for each of 24 Bark bands, each at least half
    of ``most`` up or down (natural logarithm: 0.75 is 6.5 dB)."""
    edges = [0, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720,
             2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000,
             15500]
    for low, high in zip(edges, edges[1:]):
        gain = rng.uniform(.5*most, most)*rng.choice([-1, 1])
        middle, a = (low+high)/2, np.exp(gain/2)
        w = 2*np.pi*middle/RATE
        alpha, c = np.sin(w)*(high-low)/middle/2, -2*np.cos(w)
        x = lfilter([1+alpha*a, c, 1-alpha*a], [1+alpha/a, c, 1-alpha/a], x)
    return x


def read_at(x, places):
    """The sound between its samples (windowed sinc)."""
    whole = np.floor(places).astype(int)
    part = places-whole
    padded, y = np.pad(x, 16), np.zeros(len(places))
    for k in range(-11, 13):
        d = k-part
        y += (padded[np.clip(whole+k+16, 0, len(padded)-1)]
              * np.sinc(d)*np.cos(np.pi*d/25)**2)
    return y


def jitter(x, samples, rng):
    return read_at(x, np.arange(len(x))+rng.normal(0, samples, len(x)))


def speed(x, factor):
    return read_at(x, np.arange(int(len(x)/factor))*factor)


def wow(x, percent, hz):
    t = np.arange(len(x))/RATE
    return read_at(x, np.arange(len(x))+RATE*percent/100/(2*np.pi*hz)
                   * np.sin(2*np.pi*hz*t))


def stretch(x, rate):
    """Another speed at the same pitch: a phase vocoder, as librosa's."""
    size, hop = 2048, 512
    window = np.hanning(size+1)[:-1]
    padded = np.pad(x, size//2)
    frames = np.array([np.fft.rfft(window*padded[i:i+size])
                       for i in range(0, len(padded)-size, hop)])
    places = np.arange(0, len(frames)-1, rate)
    normal = np.pi*hop*np.linspace(0, 1, size//2+1)
    phase = np.angle(frames[0])
    out, weight = (np.zeros(len(places)*hop+size) for _ in range(2))
    for i, place in enumerate(places):
        k = int(place)
        a, b, part = frames[k], frames[k+1], place-k
        here = slice(i*hop, i*hop+size)
        out[here] += window*np.fft.irfft(
            ((1-part)*np.abs(a)+part*np.abs(b))*np.exp(1j*phase))
        weight[here] += window**2
        turn = np.angle(b)-np.angle(a)-normal
        phase = phase+normal+turn-2*np.pi*np.round(turn/2/np.pi)
    return out/np.maximum(weight, 1e-3)


def steps(x, bits):
    half = 2**(bits-1)-1
    return np.round((x+1)*half)/half-1


def clip_share(x, share):
    return .99*np.clip(x/np.quantile(np.abs(x), 1-share), -1, 1)


def film_sound(count):
    """Speech and music as they lie beside the picture: a test film's, repeated."""
    film = ROOT/'modem_tests/fixtures/v7_robot_count_sync_test.mp4'
    heard = subprocess.run(
        ['ffmpeg', '-nostdin', '-v', 'error', '-i', film, '-ar', str(RATE), '-ac', '1',
         '-f', 'f32le', '-'], check=True, stdout=subprocess.PIPE).stdout
    heard = np.resize(np.frombuffer(heard, np.float32).astype(float), count)
    return .7*heard/np.abs(heard).max()


def codec(x, extension, encoder, kbits, sound=False):
    """Through a file. ``sound``: with a film's sound on the other channel."""
    with tempfile.TemporaryDirectory() as folder:
        first, coded, last = (f'{folder}/{n}' for n in
                              ('a.wav', f'b.{extension}', 'c.wav'))
        peak = max(np.abs(x).max()/.98, 1)
        wavfile.write(first, RATE, np.float32(
            np.stack([film_sound(len(x)), x/peak], 1) if sound else x/peak))
        for source, options in (
                (first, ['-c:a', encoder, '-b:a', f'{kbits}k', coded]),
                (coded, ['-ar', str(RATE), '-c:a', 'pcm_f32le', last])):
            subprocess.run(['ffmpeg', '-nostdin', '-y', '-v', 'error',
                            '-i', source, *options], check=True)
        heard = wavfile.read(last)[1].astype(float)
        return heard[:, 1] if sound else heard


def chow(**settings):
    """The ChowTape plugin with these settings, all others as it opens."""
    def through(x, _rng):
        plugin = CHOW/'usr/lib/vst3/CHOWTapeModel.vst3'
        try:
            import pedalboard
        except ImportError:
            raise FileNotFoundError('pedalboard') from None
        if not plugin.exists():
            raise FileNotFoundError(plugin)
        tape = pedalboard.load_plugin(str(plugin))
        for name, value in settings.items():
            setattr(tape, name, value)
        twice = np.float32(resample_poly(x, 2, 1))      # it runs at 96 kHz
        out = np.asarray(tape(np.stack([twice, twice]), 2*RATE, reset=True))[0]
        return resample_poly(np.float64(out), 1, 2)[:len(x)]
    return through


def _both(name, function, mild, strong):
    return [(f'{name}, {word}', lambda x, rng, v=value: function(x, v, rng))
            for word, value in (('mild', mild), ('strong', strong))]


RAW_BENCH = [
    ('Clean', lambda x, rng: x),
    *_both('White noise (40 / 20 dB)', white, 40, 20),
    *_both('Restaurant noise (35 / 20 dB)',
           lambda x, v, rng: add(x, recording('restaurant08'), v), 35, 20),
    *_both('Reverb (direct 6 / 0 dB over the room)',
           lambda x, v, rng: room(x, 'IR_GreatHall', v), 6, 0),
    *_both('Compressor 4:1 (-18 / -36 dB)',
           lambda x, v, rng: compress(x, v, 4), -18, -36),
    *_both('Limiter (-18 / -36 dB)',
           lambda x, v, rng: compress(x, v, 1e9), -18, -36),
    # Theirs turns loud parts down too, by three times what they are over.
    *_both('Expander (-12 / -16 dB)',
           lambda x, v, rng: compress(x, v, -.5), -12, -16),
    *_both('Low-pass (6 / 3.5 kHz)',
           lambda x, v, rng: biquad(x, v, False), 6000, 3500),
    *_both('High-pass (250 / 500 Hz)',
           lambda x, v, rng: biquad(x, v, True), 250, 500),
    *_both('Equaliser, 24 bands (3 / 6.5 dB)', equalise, .375, .75),
    *_both('Time stretch, same pitch (0.95 / 0.75)',
           lambda x, v, rng: stretch(x, v), .95, .75),
    *_both('Clock jitter (0.1 / 0.2 sample)', jitter, .1, .2),
    ('Upside down', lambda x, rng: -x),
    *_both('Quieter (x 0.5 / x 0.2)', lambda x, v, rng: x*v, .5, .2),
    *_both('Coarse steps (12 / 8 bit)', lambda x, v, rng: steps(x, v), 12, 8),
    ('Shifted by 0.1 s', lambda x, rng: np.concatenate([np.zeros(RATE//10), x])),
    *_both('MP3 (128 / 64 kbit/s)',
           lambda x, v, rng: codec(x, 'mp3', 'libmp3lame', v), 128, 64),
    *_both('Ogg Vorbis (64 / 48 kbit/s)',
           lambda x, v, rng: codec(x, 'ogg', 'libvorbis', v), 64, 48),
    *_both('AAC (128 / 64 kbit/s)',
           lambda x, v, rng: codec(x, 'm4a', 'aac', v), 128, 64),
]
TOOLBOX = [
    ('Radio broadcast',
     lambda x, rng: speed(compress(x, -40, 1.7, .2, .2), 1.02)),
    ('Vinyl record',
     lambda x, rng: wow(pink(add(room(x, 'IR_VinylPlayer1960'), recording(
         'Noise_OldDustyRecording'), 40), 40, rng), 1.3, .55)),
    ('Phone loudspeaker',
     lambda x, rng: pink(room(x, 'IR_GoogleNexusOneFrontSpeaker'), 40, rng)),
    ('Phone microphone',
     lambda x, rng: pink(clip_share(compress(room(
         x, 'IR_GoogleNexusOneFrontMic'), -35, 2, .2, .2), .3), 35, rng)),
    ('Concert hall', lambda x, rng: pink(room(x, 'IR_GreatHall'), 40, rng)),
    ('MP3 at 32 kbit/s', lambda x, rng: codec(x, 'mp3', 'libmp3lame', 32)),
]
# How recordings are kept: the picture alone, or with the film's sound on the other channel.
FILES = [
    ('MP3 at 320 kbit/s, picture alone',
     lambda x, rng: codec(x, 'mp3', 'libmp3lame', 320)),
    *((f'MP3 at {v} kbit/s, picture and sound',
       lambda x, rng, v=v: codec(x, 'mp3', 'libmp3lame', v, True))
      for v in (320, 256, 192)),
    *((f'AAC at {v} kbit/s, picture and sound',
       lambda x, rng, v=v: codec(x, 'm4a', 'aac', v, True)) for v in (320, 256)),
]
TAPE = [
    ('ChowTape, as it opens', chow()),
    ('ChowTape, preset Old Tape', chow(
        degrade_on_off=True, degrade_depth=.2, degrade_amount=.15,
        degrade_variance=.25)),
    ('ChowTape, 7.5 inches a second', chow(tape_speed=7.5)),
    ('ChowTape, cassette speed', chow(tape_speed=1.875)),
    ('ChowTape, driven hard', chow(tape_drive=.8, tape_saturation=.8)),
    ('ChowTape, wow 0.25', chow(wow_depth=.25)),
    ('ChowTape, flutter 0.25', chow(flutter_depth=.25)),
    ('ChowTape, worn 0.25', chow(
        degrade_on_off=True, degrade_depth=.25, degrade_amount=.25)),
    ('ChowTape, chewed 0.25', chow(chew_on_off=True, chew_depth=.25, chew_freq=.25)),
]
# The case numbers seed the damage: add new ones at the end.
CASES = RAW_BENCH+TOOLBOX+FILES+TAPE


def damaged(sound, case, channel=0):
    """``sound`` (48 kHz, one channel) after CASES[case]; the same every time."""
    out = CASES[case][1](np.asarray(sound, float),
                         np.random.default_rng([case, channel]))
    return out/max(np.abs(out).max(), 1)


# --- running it ----------------------------------------------------------

def fetch(_args=None):
    RECORDINGS.mkdir(parents=True, exist_ok=True)
    for name, wanted in SHA256.items():
        path = RECORDINGS/f'{name}.wav'
        if path.exists():
            continue
        with urllib.request.urlopen(SOURCE+path.name, timeout=60) as reply:
            data = reply.read()
        if hashlib.sha256(data).hexdigest() != wanted:
            raise SystemExit(f'{name}: not the recording this test was made with')
        path.write_bytes(data)
        print(path)
    if not (CHOW/'usr/lib/vst3/CHOWTapeModel.vst3').exists():
        address, wanted = CHOW_DEB
        with urllib.request.urlopen(address, timeout=60) as reply:
            data = reply.read()
        if hashlib.sha256(data).hexdigest() != wanted:
            raise SystemExit('ChowTape: not the build this test was made with')
        CHOW.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix='.deb') as package:
            package.write(data)
            package.flush()
            subprocess.run(['dpkg-deb', '-x', package.name, str(CHOW)], check=True)
        print(CHOW)


def pictures(args):
    """COUNT pictures of one size: from --pictures, or spread over the videos."""
    if args.pictures:
        have = np.load(args.pictures, mmap_mode='r')
        if len(have) < COUNT:
            raise SystemExit(f'--pictures needs at least {COUNT} pictures')
        return np.stack([have[i*(len(have)//COUNT)] for i in range(COUNT)])
    videos = args.video or sorted((ROOT/'modem_tests/fixtures').glob('*.mp4'))
    out = []
    for i in range(COUNT):
        video, turn = videos[i % len(videos)], i//len(videos)
        seconds = float(subprocess.run(
            ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of',
             'csv=p=0', str(video)], capture_output=True, text=True, check=True).stdout)
        raw = subprocess.run(
            ['ffmpeg', '-nostdin', '-v', 'error', '-ss',
             str(seconds*(turn+.5)/(COUNT//len(videos)+1)), '-i', str(video),
             '-frames:v', '1', '-vf', 'scale=480:360:force_original_aspect_ratio='
             'increase,crop=480:360', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'],
            capture_output=True, check=True).stdout
        out.append(np.frombuffer(raw, np.uint8).reshape(360, 480, 3))
    return np.stack(out)


def run(args):
    if args.resolution is not None:
        os.environ['V8_RESOLUTION'] = args.resolution
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    chosen = [i for i, (name, _) in enumerate(CASES)
              if args.only.lower() in name.lower()]
    if args.part is None:
        for old in out.glob('part*.npz'):
            old.unlink()
        source = pictures(args)
        np.save(out/'source.npy', source)
        _film(source, out/'film.mkv')
        me = [sys.executable, __file__, 'run', '--profile', args.profile,
              '--out', str(out), '--only', args.only, '--jobs', str(args.jobs)]
        if args.tree:
            me += ['--tree', str(Path(args.tree).resolve())]
        _send(args, out)
        calm = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                'NUMBA_NUM_THREADS': '1'}
        jobs = [subprocess.Popen([*me, '--part', str(k)], env=calm)
                for k in range(args.jobs)]
        if any([job.wait() for job in jobs]):
            raise SystemExit('a part failed')
        return
    source, results = np.load(out/'source.npy'), {}
    for case in chosen[args.part::args.jobs]:
        seen = _receive(args, out, source, case)
        results[f'count{case}'] = -1 if seen is None else len(seen)
        for i, picture in (seen or {}).items():
            if i in LOOK:
                results[f'{case}|{i}'] = picture
        print(f'{CASES[case][0]:46s} '+('missing: fetch' if seen is None
              else f'{len(seen):2d} of {COUNT} pictures'), flush=True)
    np.savez_compressed(out/f'part{args.part}.npz', **results)


def _rate():
    """Pictures a second of the format that is tested."""
    return '30' if os.environ.get('V8_RESOLUTION') == 'fast-30' else '600/49'


def _film(source, path):
    order = [*range(COUNT-SIDE, COUNT), *range(COUNT), *range(SIDE)]
    height, width = source.shape[1:3]
    subprocess.run(
        ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
         f'{width}x{height}', '-r', _rate(), '-i', '-', '-c:v', 'ffv1',
         '-pix_fmt', 'gbrp', str(path)], check=True,
        input=b''.join(source[i].tobytes() for i in order))


def _live_name(tree):
    """The live sender and receiver were tools/v7_live.py up to V8 version 13."""
    return 'modem_live' if (Path(tree)/'tools/modem_live.py').exists() else 'v7_live'


def _live(args):
    tree = str(Path(args.tree).resolve() if args.tree else ROOT)
    sys.path.insert(0, tree)
    os.chdir(tree)
    return importlib.import_module(f'tools.{_live_name(tree)}')


def _send(args, out):
    tree = str(Path(args.tree).resolve() if args.tree else ROOT)
    subprocess.run([sys.executable, f'{tree}/tools/{_live_name(tree)}.py', 'send', '--profile',
                    args.profile, '--source', 'video', '--video', str(out/'film.mkv'),
                    '--frames', str(COUNT+2*SIDE), '--write', str(out/'sent.wav')],
                   cwd=tree, check=True, stdout=subprocess.DEVNULL)


def _small(image):
    v = np.asarray(image.convert('L').resize((56, 56), Image.BOX), float).ravel()
    return (v-v.mean())/(v.std()+1e-9)


def _receive(args, out, source, case):
    """The received pictures by number of the source picture, or None."""
    import warnings
    live = _live(args)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rate, wire = wavfile.read(out/'sent.wav')
    if rate != RATE:
        raise SystemExit('the sender must write 48 kHz')
    wire = wire/32768 if wire.dtype == np.int16 else wire.astype(float)
    quiet = np.zeros(RATE//5)
    try:
        # Both channels alike where both carry the picture, else only its own.
        both = np.abs(wire[:, 0]).max() > .01
        sound = np.stack([damaged(np.concatenate([wire[:, c], quiet]), case, c)
                          for c in ((0, 1) if both else (1,))], 1)
    except FileNotFoundError:
        return None
    sound = np.concatenate([np.zeros((len(quiet), sound.shape[1])), sound])
    if not both:
        sound = np.concatenate([np.zeros_like(sound), sound], 1)
    path = out/f'heard{args.part}.wav'
    wavfile.write(path, RATE, np.float32(sound))
    got, publish = [], live.FRAME_BUFFER.publish

    def keep(*a, **k):
        publish(*a, **k)
        got.append(live.FRAME_BUFFER.snapshot())
    live.FRAME_BUFFER.publish = keep
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            live.run_receive(live.parser().parse_args(
                ['receive', '--read', str(path), '--headless']))
    finally:
        live.FRAME_BUFFER.publish = publish
        path.unlink()
    size, seen = source.shape[2:0:-1], {}
    known = np.stack([_small(Image.fromarray(p)) for p in source])
    for frame in got:
        planes, at = [], 0
        for rows, cols in frame.shapes:
            values = frame.values[at:at+rows*cols].reshape(rows, cols)
            at += rows*cols
            planes.append(Image.fromarray(np.uint8(np.clip(
                (values+1)*127.5+.5, 0, 255))).resize(size, Image.LANCZOS))
        image = Image.merge('YCbCr', planes).convert('RGB')
        like = known@_small(image)/known.shape[1]
        best = int(np.argmax(like))
        if like[best] > .5 and (best not in seen or like[best] > seen[best][0]):
            seen[best] = like[best], np.asarray(image)
    return {i: picture for i, (_, picture) in seen.items()}


# --- comparing -------------------------------------------------------------

class Sharpness:
    """Equivalent lines: how many lines the source, merely shrunk and enlarged,
    may have to score the same (SSIMULACRA2)."""
    LINES = (16, 24, 32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 160, 200, 240)

    def __init__(self, program):
        self.program, self.folder = program, tempfile.TemporaryDirectory()
        self.number = itertools.count()

    def _score(self, a, b):
        paths = []
        for picture in (a, b):
            paths.append(f'{self.folder.name}/{next(self.number)}.png')
            Image.fromarray(picture).save(paths[-1], compress_level=0)
        text = subprocess.run([self.program, *paths], capture_output=True,
                              text=True, check=True).stdout
        for path in paths:
            os.unlink(path)
        return float(text.split()[0])

    def ladder(self, source):
        height, width = source.shape[:2]
        out = []
        for lines in self.LINES:
            k = lines/min(height, width)
            small = Image.fromarray(source).resize(
                (max(2, round(width*k)), max(2, round(height*k))), Image.BOX)
            out.append(self._score(source, np.asarray(
                small.resize((width, height), Image.BICUBIC))))
        return np.maximum.accumulate(out)+1e-6*np.arange(len(out))

    def lines(self, source, picture, ladder):
        return float(np.exp(np.interp(self._score(source, picture), ladder,
                                      np.log(self.LINES))))


def errors(source, picture):
    """Root mean square error of brightness and of colour, on 0..255."""
    a, b = (np.asarray(Image.fromarray(p).convert('YCbCr'), float)
            for p in (source, picture))
    square = np.mean((a-b)**2, (0, 1))
    return np.sqrt(square[0]), np.sqrt(square[1:].mean())


def compare(args):
    named = [item.split('=', 1) for item in args.results]
    data = []
    for _, folder in named:
        parts = {}
        for path in sorted(Path(folder).glob('part*.npz')):
            parts.update(np.load(path))
        data.append(parts)
    source = np.load(Path(named[0][1])/'source.npy')
    for _, folder in named[1:]:
        if not np.array_equal(source, np.load(Path(folder)/'source.npy')):
            raise SystemExit(f'{folder} was made with other pictures')
    program = args.ssimulacra2 or shutil.which('ssimulacra2')
    sharp = Sharpness(program) if program else None
    pool = ThreadPoolExecutor(args.jobs)
    ladders = (dict(zip(LOOK, pool.map(lambda i: sharp.ladder(source[i]), LOOK)))
               if sharp else {})
    unit = ('sharpness in lines (higher is better)' if sharp else
            'error of brightness / colour (lower is better)')
    print(f'Pictures received of {COUNT}, then {unit}, over the pictures all have\n')
    print('| | '+' | '.join(name for name, _ in named)+' |')
    print('|---'*(len(named)+1)+'|')
    for case, (name, _) in enumerate(CASES):
        counts = [int(d.get(f'count{case}', -1)) for d in data]
        if max(counts) < 0:
            continue
        common = [i for i in LOOK if all(
            f'{case}|{i}' in d for d, n in zip(data, counts) if n >= COUNT//4)]
        cells = []
        for d, count in zip(data, counts):
            cell = 'nothing' if count == 0 else str(count) if count > 0 else '?'
            if count >= COUNT//4 and common:
                if sharp:
                    lines = list(pool.map(lambda i: sharp.lines(
                        source[i], d[f'{case}|{i}'], ladders[i]), common))
                    cell += f': {np.exp(np.mean(np.log(lines))):.0f}'
                else:
                    e = np.mean([errors(source[i], d[f'{case}|{i}'])
                                 for i in common], 0)
                    cell += f': {e[0]:.1f} / {e[1]:.1f}'
            cells.append(cell)
        print(f'| {name} | '+' | '.join(cells)+' |', flush=True)
    if args.sheets:
        _sheets(Path(args.sheets), named, data, source)


def _sheets(folder, named, data, source, rows=4):
    """One labelled sheet for each kind of damage: the source, then each version."""
    folder.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', 18)
    except OSError:
        font = ImageFont.load_default()
    height, width = source.shape[1:3]
    for case, (name, _) in enumerate(CASES):
        if not any(int(d.get(f'count{case}', 0)) > 0 for d in data):
            continue
        sheet = Image.new('RGB', ((len(named)+1)*(width+8)+8,
                                  64+rows*(height+8)), (16, 16, 16))
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 6), name, font=font, fill='white')
        for x, label in enumerate(['Source', *(n for n, _ in named)]):
            draw.text((8+x*(width+8), 36), label, font=font, fill='white')
        for y, i in enumerate(range(0, COUNT, COUNT//rows)):
            for x, picture in enumerate(
                    [source[i], *(d.get(f'{case}|{i}') for d in data)]):
                at = 8+x*(width+8), 64+y*(height+8)
                if picture is None:
                    draw.text((at[0]+20, at[1]+height//2), 'no picture',
                              font=font, fill='gray')
                else:
                    sheet.paste(Image.fromarray(picture), at)
        safe = ''.join(c if c.isalnum() else '_' for c in name)
        sheet.save(folder/f'{case:02d}_{safe}.png')
    print(f'\npictures: {folder}')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('fetch').set_defaults(function=fetch)
    p = commands.add_parser('run')
    p.set_defaults(function=run)
    p.add_argument('--profile', default='v8-mono',
                   help='as for the sender of an older --tree')
    p.add_argument('--out', required=True)
    p.add_argument('--tree', help='another checkout to test')
    p.add_argument('--resolution', metavar='NAME',
                   help='V8 picture size: weighted-320, weighted-480, weighted-640 or '
                        'fast-30 (320 x 240 at 30 a second)')
    p.add_argument('--only', default='', help='only damage with this in its name')
    p.add_argument('--video', action='append',
                   help='take the pictures from this video (repeat for more)')
    p.add_argument('--pictures', help='or from this .npy: pictures x rows x columns x 3')
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--part', type=int, help=argparse.SUPPRESS)
    p = commands.add_parser('compare')
    p.set_defaults(function=compare)
    p.add_argument('results', nargs='+', metavar='NAME=FOLDER')
    p.add_argument('--sheets', help='write labelled picture sheets here')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--ssimulacra2', help='its program, for sharpness in lines')
    args = parser.parse_args(argv)
    args.function(args)


if __name__ == '__main__':
    main()
