# Standalone V7 playback and WAV workflows

These controls use the current standalone sender and receiver
(`tools/v7_live.py`, `vi.modem-send`, `vi.modem-receive`, and their GUIs).

## Playback and finite runs

- `--source-passes N`: stop after N local-video passes; zero loops.
- `--no-loop`: alias for one source pass, then stop the sender.
- A resumed or sought partial pass counts as a pass when it reaches EOF.
  Restart resets the pass count. Pause, seek and restart retain their existing
  behavior; picture and soundtrack readers reopen together.
- `--frames N`: exact packet limit, including a partial final encoding batch.
  Packets accepted by the output stream count toward the limit across reconnects.
- `--seconds S`: duration limit; zero means unlimited. Live timing starts after
  encoder warmup. Offline timing uses emitted packet duration.
- With several limits, the first reached ends the run. A normal stop drains
  queued output and finalizes the WAV header.

## Audio channels and source geometry

`send --channels 3,5` routes logical left/right to physical outputs 3 and 5.
`receive --channels 5,3` reads physical inputs 5 and 3 as logical left/right.
Pairs are 1-based, ordered, positive and distinct. The receiver validates the
pair against the input device or WAV before acquisition. Omitted receiver
channels retain automatic first-pair/mono-input behavior.

Selection precedes level detection, profile probing, channel alignment and
decoding. Mono picture-side and soundtrack-side choices are relative to the
logical pair. Stereo M/S remains stereo M/S. WAV output stores the logical
modem channels, without unused physical channels.

`send --rate HZ` requests an output rate. The sender GUI provides the same
setting as a text field; blank follows the host's device clock. Host APIs may
resample a requested rate. Actual stream rate controls the emitted samples.

`--rotation 0|90|180|270` (`--rotate` is an alias) rotates the source clockwise.
`--mirror` mirrors the rotated source horizontally. Geometry metadata follows
the transform. Source and encoder previews use the transformed picture.

The sender GUI separately exposes **Luma target · linear light**
(`--luma-adjust-linear`) and **Pre-shrink · linear light**. These are independent
stages; the former is enabled only with Direct DCT luma adjustment.

## WAV export and live recording

`send --write out.wav` exports a local video or synthetic test source without
opening an audio device. A test source requires a packet or duration limit.
A video without explicit limits exports one pass. An explicitly limited video
export repeats as needed unless `--source-passes` supplies an earlier stop.
Default export rate is 48 kHz; `--rate` overrides it.

Offline video is sampled at modem cadence by FFmpeg, without `-re` or a
wall-clock latest-frame mailbox. The synthetic source uses an injected sample
clock. Embedded sound is read on the same emitted-sample timeline for mono
profiles, retaining the sender's one-packet soundtrack delay and optional trim.
The selected packet/pass limit ends the file; it does not append extra packets
to flush that intentional soundtrack delay. Live audio-device input is not an
offline export source.

`send --record capture.wav` records the logical samples submitted while
sending live camera, screen, video, local-app or test sources. It records the
application waveform, not device-loopback audio or downstream dropouts. The
recording appends across same-rate reconnects. A rate/channel change requires a
new recording rather than mixing clocks in one WAV.

Both operations write streaming 32-bit float WAV through `soundfile`, preserving
the application samples without PCM16 clipping or requantization. Existing
output filenames are replaced on a new run. `--write` and `--record` are
mutually exclusive. Stop/cancel closes the writer and finalizes its header.

## Decode a recorded WAV

```bash
./vi.modem-receive --read recording.wav --headless --save-dir decoded
./vi.modem-receive --read multichannel.wav --channels 3,4 --headless
```

The receiver GUI has **Decode WAV file · blank = live input**, input-pair and
decoded-image-folder controls. WAV decode runs in its background receiver
thread; no input audio device is required and no soundtrack output is opened.
Clear the file field to return to live reception.

PCM and float files are streamed at their recorded sample rate. A lookahead pass
uses the existing multi-packet profile confirmation to establish a startup hint,
then rewinds for normal decoding, including the acquisition pictures. Every
packet still validates its status/profile/signature. An unconfirmed short or
damaged recording can yield no pictures. Profile changes inside a recording
follow the normal receiver confirmation policy.

Decoded PNGs use the existing receiver image-export path. Damaged displayable
pictures remain partial; undecodable packets retain the last good display.
When logging is enabled, completion reports decoded, verified and lost counts.

## Implementation and checks

- `tools/v7_capture.py`: file transport and mouse-follow compatibility.
- `tools/v7_source_audio.py`: matched finite soundtrack readers.
- `tools/v7_live.py`: device sessions, limits, channel selection and file feed.
- `tools/v7_file.py`: sample-clock export, source transforms and file lookahead.
- `tools/v7_wav_io.py`: streaming WAV I/O.
- Sender/receiver GUI modules: controls, preferences and command construction.

Focused device-free checks:

```bash
.venv/bin/python -m unittest modem_tests.test_v7_file_controls \
  modem_tests.test_v7_send_transport modem_tests.test_v7_send_gui \
  modem_tests.test_v7_receiver_gui modem_tests.test_v7_source_audio -v
```

These cover fake-device routing/recording, finite passes, batch-boundary limits,
deterministic exports at 48/96 kHz, WAV decode without device enumeration,
embedded soundtrack export, GUI arguments, and independent source transforms.

### Validation evidence (2026-10-15)

- Focused playback/file/GUI/capture/source-audio checks passed: 311 tests.
- The application integration, lazy-import and ASCII suites passed: 26 tests.
- Full package-aware modem discovery ran 1,061 tests. It reported 118
  analog-frame subtest errors from missing `matched_viewer` profile defaults,
  plus two stereo-slices failures (validation-message expectation and a
  reconstruction-error threshold). Both failure signatures reproduce from
  untouched HEAD in a separate baseline tree with the same local face corpus.
- A two-second local video with embedded sound played once and exited normally
  through PortAudio `pulse` into the existing PulseAudio `loop` null sink,
  recording a logical-channel float WAV at 48 kHz. Routing was refreshed first:
  defaults were `loop` / `loop.monitor`, both exposing a stereo 48-kHz route.
- A three-packet offline WAV decoded as three verified pictures, zero lost,
  and exported the recovered PNGs through `--save-dir`.
- Sender and receiver setup canvases were rendered and visually inspected.
  Logs, recordings and canvas images are local artifacts under `tmp/`.

### Mono soundtrack integration and live check (2026-10-19)

The supplied `4439e28c` patch was absent at the local branch point
`3038ab5d0`: receiver picture-delay tracking and packet-start picture selection
are now integrated locally. Follow-up fixes keep capture coordinates and hold
adjustment active when the dynamic hold reaches zero; an explicitly disabled
gate remains disabled. Receiver playback falls back to callback mode if a
PortAudio host returns `paCanNotWriteToACallbackStream` for the blocking writer's
required `write_available` query. Output startup no longer clears a writer's
error after its thread has started.

Live evidence: actual CLI sender, receiver and native viewer under Xvfb;
`aspect-mono-500`, robot/count video, 1x, source soundtrack enabled, automatic
sender blocks, 96-kHz stereo virtual routes. The native PulseAudio PortAudio
backend was built locally from upstream revision
`7c45fed9322bd86b5dd0da4547b15d9ac3b9b0ac` and selected with
`LD_LIBRARY_PATH`; the installed PortAudio library was not replaced. Both the
modem streams and recovered-audio stream opened at the system-advertised
96-kHz rate, without application rate overrides. This is software-loopback
evidence, not physical audio or tape validation, nor manual configuration-GUI
validation.

The 65-second shared-clock recording contains two complete 30-second loops:
797 packets sent, 794 saved pictures, zero reported audio drops or output
underflows. Hold diagnostics changed from the initial 600 ms to measured values
of 23.6 and 7.7 ms. At source second 8 in each complete loop, speech waveform
matching and the actual viewer's large-number transition measured
video-minus-audio offsets of approximately -76 ms and +2 ms. Waveform
correlations were 0.92 and 0.95; screen sampling resolution is 67 ms. These are
limited spot checks consistent with approximately packet-scale alignment,
not a frame-exact guarantee or an exhaustive drift test.

Evidence: `tmp/live_mono_sync_shared_clock_20261019/` (logs, live A/V recording,
screenshots and `sync_measurement.json`); analysis tool
`tmp/measure_live_robot_sync.py`. Capture preserves the two inputs' wall-clock
timestamps against a common origin; audio extraction preserves timestamp gaps.
Earlier recordings/analyses that independently rebased inputs or concatenated
audio across timestamp gaps are not accepted as sync-offset measurements.
Supporting device-free regression checks passed 99 tests in the receiver-audio,
source-audio and mono-video modules; these do not substitute for the live run.

Remaining: manually review the recording; validate other active profiles and
normal-launch backend setup. The native backend remains an isolated test build.

Follow-up presentation-boundary check: the original patch's `picture_shown`
call ran at decoder publication, not at viewer presentation. `DisplayFrame` now
carries its packet-end capture coordinate, and the GL viewer reports each new
generation once after `swap_buffers`. Windowed sound-delay feedback uses that
boundary; headless reception retains publication as its boundary. This keeps
the mailbox latest-only and does not add a fixed A/V offset.

The 95-second live run in `tmp/live_mono_presented_sync_20261019/` sent 1,165
packets and saved 1,162 pictures. Receiver audio reported zero drops and zero
underflows; both input and output were 96 kHz. The hold settled to 11.2 ms from
its initial 600 ms. Shared-clock, timestamp-preserving measurement at source
second 8 over three loops gave video-minus-audio -48, +113 and +43 ms (screen
sampling 67 ms; wire picture period about 82 ms). There is no monotonic drift
in these spot checks, but they do not establish frame-exact sync or a tighter
offset bound. The waveform correlation on the first loop was 0.79, versus
0.98/0.96 thereafter. Display/viewer/audio supporting checks passed 79 tests.
Modem changes remain local pending review; only ASCII changes were pushed as
`d833570d6`.

#### Which channel is played, and the modem-noise guard (2026-12-27)

`tools/v7_sound_guard.py` chooses the channel to play from the audio itself.
Every V7 symbol repeats its first 16 samples 128 samples later;
`listen` (compiled, one fixed step per symbol, no allocation) scores that
repeat on both channels in the capture callback, so it does not wait for the
decoder. One rule: a channel is played only while it is open. Modem signal
recognised in the audio, or a packet found by the decoder, closes it from
where that evidence starts. It opens after 0.5 s without any (0.15 s after a
brief false alarm), and in a mono format the channel beside the picture is
played. The packets supply the format and the tape speed.

On tape the picture channel leaks into the sound channel, and in every pause
of the sound both the audio check and the decoder find modem signal there. A
channel 10 dB or more below the other one's modem signal is therefore taken
as leakage and keeps playing. Without this the sound stops on any worn
cassette, as it did before this change too.

`ReceiverChannelRouter` only reports what the packets say. Its rule that kept
`dual-mono` and stereo after one side was lost is gone: it guarded the
speakers, and it silenced the sound for good when channels swapped.

Sound is held back so that a cut can be made before it is heard: at least
150 ms, more if packets that the audio did not give away are reported later
than that, at most `GATE_DELAY_SECONDS` (600 ms); beyond the minimum the hold
follows the picture. This is on by default. `--no-noise-guard`, or "Modem
noise guard" in the receiver window (also while receiving), drops the minimum:
sound is then about 60 ms behind its picture instead of about 200 ms, and
200 ms or more of modem noise is heard at a switch.

Measured on the development machine, not on the target hardware, with
recorded sender signal, a stand-in sound device, and no tape:

- Recorded speech (interviews, 206 clips, 318 minutes, none of them used to
  choose the settings): one false alarm, a gap of about a quarter second. At
  0.7x speed none, at 1.4x four. The first version, which only looked at the
  repeat after 128 samples, gave one every two minutes: a voice whose pitch
  lines up with the symbols passes that. The score is therefore limited to
  how much 128 beats 4, 7 and 10 samples to either side, and three of eight
  symbols must pass.
- Generated music (songs in ten styles, sampled instruments, 376 minutes, a
  third of it each at 1x, 0.7x and 1.4x): 17 false alarms, one every 22
  minutes. It was 35 before a sound that is much the same from symbol to
  symbol was ruled out (likeness over 0.4; modem signal stays under 0.34 in
  every profile, on plain pictures and through every simulation). Raising the
  score threshold instead helped less and made damaged signal harder to
  catch. Recordings of real music have not been tried.
- Modem signal, clean or with 20 dB noise, muffled, or reversed: recognised
  within 84 ms at 44.1, 48 and 96 kHz.
- Real receiver: drops, a channel swap, mono to stereo at any point in a
  packet and stereo to mono, also on one core shared with a busy program:
  no modem signal heard, sound kept or resumed.
- `tools/v7_torture_matrix.py`, all 27 situations with two channels, MP3 and
  Opus, speeds 0.5x to 2x and reverse, with no help from the decoder: no modem
  signal heard at a swap or a switch to stereo, sound kept, except a 4 kHz
  low-pass (31 ms). Two kinds need the decoder: hiss 4 dB under the signal
  and MP3 at 64 kbit/s. In the real receiver, 0 ms and 37 ms were heard there.
- The `hostile` preset (8 kHz, clipped, right channel 12 dB down): no picture
  and, after the swap, no sound. The real receiver plays no modem signal.
- Noise as strong as the signal: up to 130 ms heard before it is cut.
- Added cost: about 0.5% of one core in the live receiver at 48 kHz (its
  arithmetic alone is 0.2%). None without a sound output.

`modem_tests/test_v7_sound_guard.py` holds the table of situations; add a row
there before changing the rule.
