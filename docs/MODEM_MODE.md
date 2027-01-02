# The modem: pictures sent as sound

The modem turns pictures into sound, 12.2 a second, on one audio channel; the other
channel carries a soundtrack. The sound itself, called V8, is described in
[V8.md](V8.md). There are three ways to send and one receiver:

| | |
| --- | --- |
| `./vi.modem-send-gui` | the sender window: camera, screen, video file, stream |
| `./vi.modem-send` | the same from the command line |
| `main.py --mode modem` | the application's picture folders, on its own image clock |
| `./vi.modem-receive-gui`, `./vi.modem-receive` | the receiver, with and without a window for its settings |

All three senders use the same encoder (`tools/v8_sender.py`), so all send the same.

Up to December 2026 there was another sound, V7, with a stereo form. It was removed; the
last version that has it is tagged `v7-final`. Recordings of V7 cannot be read any more:
the receiver says so when it hears one, and plays none of it.

## Install

`./scripts/setup_modem.sh` installs everything for the modem alone;
`./scripts/setup_app.sh` for the whole application. The V8 library is built once on each
computer by `./scripts/build_v8.sh`, or by itself at the first start. To check without
opening an audio device:

```bash
.venv/bin/python utilities/check_modem_setup.py
```

## Sending

```bash
./vi.modem-send --device "Your audio output" --source screen
./vi.modem-send --device "Your audio output" --source video --video-source clip.mp4
./vi.modem-send --device "Your audio output" --source camera
```

**Sources.** Video file: browse, type a path, or drop a file on the window. Video stream:
paste the address of the video itself (http(s), HLS, rtsp, rtmp, srt, udp), not of a web
page that shows it; turn **Live broadcast** on for an http(s) address that never ends, or
it repeats like a clip. A stream that does not open, or gives no picture for 20 seconds, is
reported. **VideoInterleaving local output** starts its own `main.py --mode local` and
sends that window's pictures directly, not the screen.

**Cameras** are listed when the picker opens; with none chosen the first is taken. On a Mac
the sender asks the camera for its modes and opens one of them, and tries others by itself
before it reports what FFmpeg said. The chosen camera is looked up again at every start. One
that sends nothing for 20 seconds, as one macOS has not allowed does, is reported with where
to allow it.

**The sound** beside the picture is the video's own, an input device's, or none
(`--source-audio source|device|off`). `--mono-video-side` says which channel holds the
picture (right by default). A stream without sound is sent without.

**The picture's shape** (`--aspect-layout`) is each picture's own by default; a fixed shape
boxes every picture into it. `--rotation 0|90|180|270` turns the source clockwise, `--mirror`
mirrors it after that. **Brightness** and **gamma** can be changed while sending.

**Picture size** (`--picture-size 240x180|320x240|480x360|640x480|320x240-30fps`): the first
four take the same sound and time, 12 pictures a second. **320 × 240 · 30 fps** moves smoothly and is
about half as sharp, very soft after tape or MP3. A larger one shows finer regular lines and patterns over clean sound (letters gain
nothing); after tape or MP3 they look alike, so 240 × 180 is the standard. The receiver finds the size by itself.
Run `./scripts/build_v8.sh --no-pull` on the receiving computer first: it builds them all.
To check every pixel, use the receiver's **View: Exact pixels**; the line below the picture
says when the window is too small for that. The TV view smooths a little. At 640 × 480 it
needs a fast computer; Exact pixels hardly costs anything.

**Preview**: off, in the window, or in a separate window. It shows the source, the
"Encoder input" (the picture at the size it is coded) or the "Sent pixels" (what the packet
holds). For a video file the Live page has pause, restart and a seek bar; while paused the
picture held is sent on.

The message at the bottom of either window can be copied whole: click it, or press Ctrl+C
(Cmd+C on a Mac).

### Limits, WAV files and recordings

- `--source-passes N` stops after N passes of a video (0 repeats for ever); `--no-loop` is
  one pass. A pass begun in the middle counts when it reaches the end.
- `--frames N` is an exact number of packets, `--seconds S` a time. The first limit reached
  ends the run.
- `--write out.wav` makes a sound file from a video or the test picture without an audio
  device, 48 kHz unless `--rate` says otherwise. A video without a limit gives one pass; the
  test picture needs a limit.
- `--record capture.wav` keeps the sound as it is sent, not as it comes out of the device. It
  goes on in the same file after a reconnection at the same rate.
- Both write 32-bit float and replace a file of that name.
- `--channels 3,5` picks the outputs, counted from 1, in the order left, right.
- `--rate` asks for an output rate; without it the device's own is used. `--speed` plays from
  0.25 to 4 times as fast; an output at `rate` Hz keeps the whole band up to about
  `rate / 40000`.

## Receiving

```bash
./vi.modem-receive --device "Your audio input"
./vi.modem-receive --read recording.wav --headless --save-dir decoded
```

The receiver finds packets, speed, playing direction and the picture's channel by itself. With
`--read` it reads a recording, at any rate, without an audio device; `--channels 5,3` picks the
inputs. A damaged picture is shown as it is; when none can be read the last good one stays.

**View** is "TV (smooth, no halos)" or "Exact pixels (testing)": what was received, every
pixel the same whole number of screen pixels. Keys: `P` shows only the picture, `F` full
screen, `I` details, `Esc` goes back.

**Picture and sound together.** The sound is held (about 0.12 s with the noise guard on) and
buffered before it is heard, so each picture waits for its own sound, less 80 ms, which
centres the two on each other. Without sound pictures appear at once; when reading a picture
takes longer, the sound is held for it. Measured with a flash and a beep through sender and
receiver: within about 55 ms, either way.

**When an audio device is lost**, sender and receiver wait and name it. They go on only when
the same device, by name and audio system, has been there at the same rate for five looks at
30 a second, and never change to another one by themselves. The receiver keeps its last
picture. A lost sound input at the sender or sound output at the receiver does not stop the
pictures.

**The load log.** While the sender or receiver window runs, a line every five seconds goes to
the terminal it was started from: processor time by part (in % of one core), milliseconds for
reading, enlarging and drawing or for encoding, pictures received and how many of their parts,
sound quality, gaps and memory. **Copy** at the bottom right of either window copies the last two
minutes of it along with the message there. Without a window, `--log` prints it
(`tools/modem_load.py`).

**For diagnosis**, `MODEM_AUDIO_OUTPUT_MODE=callback` plays through a Python callback instead
of PortAudio's own thread, and `MODEM_AUDIO_OUTPUT_LATENCY` / `MODEM_AUDIO_OUTPUT_BLOCKSIZE`
replace the receiver's output buffering. `MODEM_BLAS_THREADS` sets the matrix library's
threads (1 by default).

### The noise guard

`tools/modem_sound_guard.py` keeps picture signal out of the speakers, or out of whatever
records them, when channels swap, drop out or start. It chooses the channel to play from the
sound itself: every block of a packet begins with the samples it ends with, and `listen`
(compiled) measures that on both channels as the sound comes in, before any packet is read.

One rule: a channel is played only while it is open. Picture signal recognised in the sound,
or a packet found by the decoder, closes it from where that evidence starts. It opens after
0.5 s without any (0.15 s after a brief false alarm). A channel 10 dB or more below the other
one's picture signal is taken as leakage from it, as on a worn cassette, and keeps playing.

So that a cut can be made before it is heard, sound is held back at least 150 ms, more if
packets the sound did not give away are reported later than that, at most 600 ms. The guard is
on unless `--no-noise-guard` or "Modem noise guard" in the window turns it off; then sound is
about 60 ms behind its picture, and 200 ms or more of picture signal is heard at a switch.

It also knows V7's sound, so an old tape is not played as noise.

`modem_tests/test_sound_guard.py` holds the table of situations it must handle; add a row
there before changing the rule. Known gaps, listed there as `KNOWN_LEAKS`: when the channels
swap and the decoder reads nothing, V8 can be heard for up to about 140 ms on a tape with
heavy flutter and 20 ms on an ordinary cassette (seven sets of pictures). Measured with V7's sound, December 2026, on the development
machine: one false alarm in 318 minutes of recorded speech, 17 in 376 minutes of generated
music, each a gap of about a quarter second; about 0.5% of one core.

## From the picture folders: `main.py --mode modem`

```bash
.venv/bin/python main.py --mode modem --dir images --device "Your audio output"
```

It puts the face and float pictures of the folders together at their full size, follows the
application's image clock and folder selector, and sends the result. No bake is needed;
`--bake-dir` and the old `*_modem` folders do not go with this mode.

- `--modem-pair 0,0` sends one fixed pair of folders. The largest number of pictures both
  have is used.
- `--modem-wav out.wav` writes a file (one pass, or `--modem-frames N` packets, or
  `--modem-cycles N` whole turns of the clock) instead of playing.
- `--modem-channels 1,2` picks the outputs. `--modem-speed` is the playing speed.
- `--modem-send-arg=OPTION`, repeatable, passes one of the sender's options, such as
  `--modem-send-arg=--mono-video-side=left`.
- `--modem-log-frames` prints a line per packet.

**On the clock.** The picture is the one the clock will show when the packet can be on the
receiver's screen: the send time that is still free, plus the packet (82 ms), plus an allowance
for the receiver (`--modem-receive-margin-ms`, 15). `--modem-prepare-ms` (25) is the time kept
for encoding and grows when that takes longer. A packet that misses its time is thrown away and
a fresh one made. Audio time is compared with the clock at every packet, so the two do not drift
apart. `--modem-index-offset-ms` shifts only which picture the clock gives.

MIDI clocks send at once, since what comes next is not known, and need a MIDI input. WAV files
need the free clock. `CLIENT_MODE` is not supported.

Pictures from a looping folder carry the loop's length and phase, from which a receiver can tell
which picture the loop shows now ([V8.md](V8.md)).

## Tests

```bash
.venv/bin/python -m unittest discover -s modem_tests -v
.venv/bin/python -m unittest tests.test_modem_integration tests.test_lazy_imports -v
```

`tools/audio_damage.py` compares versions through damaged sound; its docstring says how.
`animation_modem/` is the transport alone and imports nothing of the application.
