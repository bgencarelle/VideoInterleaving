# V7 fixes

A working list of faults found in V7 and how each one is being dealt with.
`docs/transport_v7_spec.md` is considered dirty while this list is open.

## How this list works

1. **One item per iteration.** Take the top open item, work on it alone,
   report back, then stop.
2. **Every item carries a status:** `open`, `solved`, `not fixed yet` or
   `unsolvable`. A report says which, and how it was checked.
3. **New findings are added** at the bottom as they turn up, with the file
   and, where known, the lines.
4. **Anything that is breaking other work moves to the top.**
5. **When the list has been worked through, go round again** and test every
   `solved` item on the live path. If the fault is really gone, delete the
   item and any code left behind for it (switches, work-arounds, dead
   branches, tests that only pinned the fault).
6. **Nothing is changed without a go** from the owner.

## How anything on this list is tested

1. A test counts only if it runs the live sender into the live receiver and
   judges what the live viewer draws.
2. Audio always goes through PortAudio and the picture through the live
   viewer, on a virtual device and a virtual screen if need be. If either is
   missing, install it or ask. Never substitute a stand-in silently.
3. Before a test tool is trusted, show it is bit-identical to the live path
   on one picture, at the input to the modem and at its output.
4. The first run of a session is the current build on a clean signal. Every
   other result is shown beside it.
5. Judge by the repo's own charts: Siemens star, zone plate, wedges, line
   widths, the video test frames and the reference face. Pictures first,
   numbers second.
6. Same for same: same picture, same settings, same packet position, one
   change at a time.
7. Both ends use the GUI defaults unless the test says otherwise, and the
   settings used are stated.
8. Clean signal first. Noise and damaged-line tests come after the clean
   result is agreed, and use only cases from the torture list
   (`tools/v7_torture_matrix.py`).
9. Every result says how it was obtained: live run, read in the code, or
   tool only.
10. Sender and receiver both run at 96 kHz unless the test is about a rate
    difference. Confirm it from the receiver's own start-up line before
    trusting a result. (MP3 cases go through the encoder at 48 kHz, since
    MP3 has no 96 kHz mode.)
11. Nothing may lie above half the sample rate when samples are written. A
    filter used for that must have finished cutting by that frequency, not
    merely have its corner there.
12. Use test pictures that pass cleanly at normal speed: the reference face,
     the slanted edge and the video test frame. Charts finer than the wire can
     carry are for judging resolution only.
13. **Owner reaffirmation: use the live modem for all testing in this
    investigation.** This includes noise, RGB conversion, grid identity and
    resizing checks: actual source image -> actual sender conversion -> modem
    audio through PortAudio -> actual receiver -> RGB in the actual live viewer.
    Use 96 kHz on Pulse channels 24/25 and retain the source, received pixels,
    viewer capture and verified routing/rates. Standalone arithmetic checks,
    in-memory waveform replays and coefficient reconstructions are not a
    substitute and must not be presented as validation of this path. The
    earlier grayscale noise identity pictures did not pass through the modem;
    they do not satisfy this requirement. This rule supersedes treating
    tool-only checks as sufficient evidence for any result in this investigation.

## How to add an item

Copy this and fill it in. Leave out what is not known; do not guess lines.

```
### N. Short name
- Status: open
- What is wrong: one or two plain sentences.
- Where: path/to/file.py, lines A-B (or "not located yet").
- How it was found: live run | read in code | tool only.
- What "fixed" looks like: the check that will show it is gone.
- Notes: decisions, dependencies, things tried.
```

## The list

### 14. Source of the grain in the nested modes is not known
- Status: open — top priority; live evidence retained, unsupported attribution withdrawn (owner)
- What is wrong: the nested modes show a fine grain over flat areas. Modem
  stair dither, held-picture averaging and decoder smoothing are off by
  default. Display dither is a separate setting; see the origin audit below.
- Where: full attribution remains unresolved. Live host substitutions and the
  body-emission-filter causal switch below show contributions on their tested
  pictures. Standalone source/selection/memory/resizing tests do not establish
  causes or clear components of the complete live conversion path.
- How it was found: live run on the sharpness charts.
- What "fixed" looks like: the cause is named and shown by switching it off.
- Report (stereo nested and adaptive stereo; not reviewed by owner): one
  cause found. In the two-channel tables each host is base plus or minus a
  0.35 share of a detail coefficient; on the 420 folded hosts both channels
  are rounded to stairs about one host spread wide, and the receiver reads
  the detail as the difference of the two rounded hosts over 0.35. The stair
  error of both channels comes back about three times larger in the detail:
  with no channel noise at all the detail on folded slots came back with
  error 0.16 on a signal of 0.26 (adaptive), 0.11 on 0.21 (stock). That is
  the mid-frequency mesh and the beaded lines. Fix: on folded slots the first
  channel's guest now carries the detail itself (its old guest is no longer
  sent); the receiver blends the guest reading, the difference reading and
  the prior by their variances (`sk.blend_detail`), and the level trial does
  not score those guests (the difference reading backs them). Detail error
  on folded slots drops to 0.01 with no noise. Luma PSNR of the fold alone
  (face): stock stereo nested 30.8/30.3/28.0/23.8 -> 31.2/30.8/29.1/25.9 dB
  at noise 0/.03/.1/.3, adaptive stereo 29.4/29.1/27.5/25.5 ->
  29.7/29.3/27.8/25.7. Live clean loopback: beads and horizontal stripes
  gone from the line chart, face mesh much reduced. `NESTED_FOLD_DETAIL_GUESTS=0`
  restores the old guests (both ends). Mono nested is not affected (no
  riding detail). Also found: the adaptive tables send the same 2,880 luma
  coefficients at nearly the same picture frequencies as the stock tables,
  so their larger grid cannot be sharper as built.
- Second cause named (not fixed): on flat areas the grain is mostly the
  coefficients that are not sent. On the flattest patch of the face, the
  decoded luma varies 0.021 against 0.007 in the source, and 0.020 of that is
  the cut-off high frequencies of edges elsewhere spreading as ripple; stair
  error, details, guests and noise add about 0.006 each. The receiver's
  smoothing within the room (NESTED_FOLD_SMOOTH=20) flattens it (0.009, luma
  +1.3 to +1.5 dB) but the owner judged the pictures worse by eye: it stays
  off.
- Found on other pictures (adaptive tables only): a hard cross through a
  Siemens star and vertical streaks in a flat sky, made by the fold alone.
  The chroma50 table's luma guests ran out in thin strips (two columns to
  the last row, ten rows almost to the last column): fine detail in one
  direction only, drawn as full-width and full-height lines. Reshaped
  (`tools/v7_reshape_guests.py`, guests fill outward from the hosts by
  radius): live at 96 kHz the cross is gone; face +0.2/+0.4 dB, coins
  +0.2/+0.5, star +0.3/0 (stereo/mono), rocket -0.3/-0.4 (thin towers a
  little fainter). Some streaking in the rocket's sky remains (chroma,
  not reshaped).
- **Evidence correction / owner challenge (2026-10-10): this paragraph
  supersedes stronger claims in the chronological notes below.** The owner
  required actual live modem testing throughout; the rule already existed.
  The agent nevertheless used standalone exact-symbol codec sweeps, in-memory
  waveform replays, coefficient stage pictures and independent arithmetic
  identity checks, and overextended them into explanations of live blur.
  The grayscale noise pictures labelled "source -> converted -> displayed"
  were especially misleading: they never traversed the modem, and conversion
  and display were tested independently, not as a chained RGB roundtrip.
  Withdraw as established live conclusions: complete conversion is pixel-
  perfect; conversion/resizing is cleared of error; memory is excluded;
  sparse coefficient omission sufficiently explains the observed text smear.
  Codec-only frequency/edge thresholds likewise are not validated live limits.
  These non-live artifacts are retained for traceability, not accepted as
  validation. Actual live resolution/colour/text/aspect captures, host
  substitution observations, format comparisons and body-filter switches
  remain evidence only for their recorded sources/settings; they do not
  inherit the standalone tests' broader attribution. The complete conversion,
  ownership/history and resizing paths remain open to live investigation.
- Investigation (2026-10-09, live): host staircase quantisation is an
  established contributor, not just a suspected audio recovery fault.
  On the repo's `slant-edge-5deg` chart, replacing the recovered hosts with
  the sender's exact stair-centroid values leaves the texture essentially
  unchanged. Replacing only those hosts with their original, unrounded
  coefficients visibly reduces it. The latter also reduces the texture in
  stereo-nested (base and riding-detail coefficients restored together).
  These are receiver-only diagnostic substitutions using the sender's
  coefficients, not fixes that the wire can currently supply.
- Guests checked (live, mono nested): omitting their decoded contribution
  does not remove the texture and loses detail; nearest-stair/direct-inverse
  guest decoding instead of the soft guest estimate looks much like the
  current build. The 49-point soft grid is therefore not established as the
  main cause. Reference-face comparisons show the same loss of detail when
  guests are omitted; direct guest decoding does not show a clear benefit.
- Supporting measurements (received float luma, chart, source packet 30;
  standard deviation in fixed flat patches, 8-bit luma units, including
  ringing rather than a pure noise measure): mono nested dark/light,
  current 3.87/3.89, exact stair hosts 3.88/3.87, original hosts 2.15/2.90;
  stereo nested current 2.47/3.04, original hosts 1.38/1.98. Restoring all
  source luma in mono gives 0.66/1.11 and retains a smaller ringing pattern.
  Host rounding is not the whole remaining texture; other coefficient
  errors and the source/viewer contribution still need separating. Open.
- Method: actual live sender and receiver, PortAudio `pulse`, native GL
  viewer on Xvfb, clean signal, 96 kHz sender, capture, temporary Pulse sink
  and monitor, channels 24/25. The existing stereo `loop.monitor` did not
  carry 24/25; the owner authorised a temporary 25-channel 96 kHz route.
  Sender/receiver defaults except source audio off, receiver audio muted,
  explicit rates/routing and the named diagnostic. Dither, hold and nested
  smoothing explicitly off. Hooks call the actual codec/viewer handoff;
  routing and published-value identity are asserted. Matched chart runs
  have no lost-packet reports, input gaps or decoder exceptions. The first
  cold baseline had a compilation-time input gap and was retained separately;
  a warmed current-build baseline precedes the matched comparisons.
- Evidence: local `tmp/v7-grain-investigation/` (viewer screenshots,
  `edge-viewer-comparison.png`, `face-viewer-comparison.png`, packet-30
  float frames, sender coefficients, logs, `measurements.json`, `checks.json`);
  diagnostic runners `tmp/v7_grain_live.py`, `tmp/v7_grain_runs.py`.
- Resolution precheck (owner request, 2026-10-09): the source, frozen
  nested tables, decoder and published luma still use 96 rows x 80 columns;
  there is no 120 x 100 coefficient/source grid. The extra coefficients are
  within that grid. All seven layouts were audited. At 3:4, mono nested
  carries 2,008 distinct luma positions versus stock mono's 1,552 (508 added,
  52 omitted); stereo nested carries 2,880 versus aspect-fold-500's 2,420
  (compare also its underlying stereo-slices' 2,040). The extra support is
  irregular, not a uniform 1.25x enlargement of both frequency axes. A
  supported coefficient's presence is not proof that it resolves cleanly.
- Resolution checked live: current stock and nested modes, unchanged stairs,
  clean, GUI defaults with source audio off and receiver audio muted,
  96 kHz throughout on channels 24/25, native GL viewer. Repo horizontal and
  vertical bar charts and sine sweeps at 3:4 show finer detail in both nested
  modes, within the existing grid. Supporting received-luma measurements:
  last tested bar band with >=50% correctly phased source fundamental,
  horizontal lines / vertical lines, cycles per picture height:
  aspect-fold-500 24/24, stereo-nested 32/36, aspect-mono-500 20/20,
  aspect-mono-nested 28/28. This contrast check is not a general resolution
  rating: it does not by itself reject every alias, ringing or other error.
  Compare packet 30, except the stock/stereo-nested vertical bars, compared
  at packet 31 because stock did not display packet 30. No input gaps or
  decoder exceptions on these chart runs.
- Grid limit (read in code/tables): maximum vertical DCT frequency is 47.5
  cycles per picture height; horizontal is 39.5 divided by width/height.
  At 3:4 the horizontal limit is 52.67, so it does not prevent a 1.25x
  increase over stock's 31.33 horizontal-axis table extent. At 16:9 it is
  22.22: 1.25x stock's 20.53 extent would require 25.66 and cannot fit.
  At 3:2, 1.25x stock's 22.33 would likewise exceed the grid's 26.33 limit.
  The 16:9 vertical-bars chart showed in stereo-nested but produced no stock
  pictures in two live runs; no live stock/nested resolution ratio is claimed
  for that case. The old verdict's 1.25x was a particular fine-band result
  (32 to 40 cycles), not an implemented 120 x 100 grid or a general promise.
- Resolution evidence: local `tmp/v7-resolution-audit/`
  (`table-coverage.json`, support maps, `bars-viewer-comparison.png`,
  `sweep-viewer-comparison.png`, live float frames and logs,
  `live-chart-measurements.json`); runners `tmp/v7_resolution_audit.py`,
  `tmp/v7_resolution_runs.py`, `tmp/v7_resolution_measure.py`. No stair
  spacing or production codec settings changed during this precheck.

- Grid/stairs experiment (2026-10-09, live run): built separate experimental
  tables with 100 x 120 luma, retaining 40 x 48 chroma and legacy coefficient
  units (luma scale 0.8). `tools/v7_nested_experiment.py --tables PATH`
  explicitly selects a matched table at both ends. Grid size is not signalled
  on the wire. Production tables/defaults are not promoted by this experiment.
  The new 16:9 stereo table has 109 guests beyond the old horizontal grid and
  32 beyond its vertical grid; this is an actual enlarged transform, not a
  larger viewer image.
- Fitting sources: the five repository fixture movies, their first three
  seconds (six sampled frames each), plus eight repository charts (rings,
  checkerboard, hyperbolic zone plate and slanted sine, at 3:4 and 16:9).
  There are 38 normalized training pictures. Kodak images were downloaded
  earlier but were never used. Held-out evaluation uses movie seconds 6–9,
  slanted edge, horizontal/vertical bars, saturated colour patches and seeded
  RGB image noise. Image noise is source content, not channel damage.
- Comparison: four arms fitted to that same corpus: current grid/current
  stairs; current grid/half stairs; new grid/current stairs; new grid/half
  stairs. Half spacing is mono kappa 20 -> 10 and slices 28 -> 14, with
  dependent scales/guards rebuilt. Guest/host positions, guest slots and
  levels are identical within each same-grid current/fine pair. The shipped
  table was also run first on the clean slanted edge, before these refitted
  controls; do not confuse the refitted current/current arm with production.
- Route/settings: actual live sender/receiver/native GLFW viewer under Xvfb,
  PortAudio `pulse`, temporary 25-channel 96 kHz PulseAudio sink/monitor,
  channels 24/25, sender and receiver startup confirming 96 kHz. Matrix uses
  the configured viewer_solve source kernel for mono and upscale_precomp for
  stereo, with the bicubic/Mitchell viewer;
  dither, temporal hold and coefficient smoothing explicitly off. All four
  arms use the same source and target source index 30. Eight additional live
  edge/video runs compare old/new grid with two smoothing passes enabled in
  both nested modes. Startup compilation failures were rerun warm and kept
  in the evidence. Native screenshots were visually inspected.
- Clean result: **half stair spacing is not a grain fix**. It increases the
  stippled texture on the slanted-edge flat regions in both modes. Supporting
  numbers, RMS spatial variation of interior dark/light patches after all
  decoded luma grids are brought to a common 80 x 96 grid with bilinear
  resampling (canonical luma units, not percent RGB): mono 0.0310 -> 0.0446
  on the old grid, 0.0267 -> 0.0364 on the new; stereo 0.0281 -> 0.0375
  on the old grid, 0.0225 -> 0.0313 on the new. These are texture checks,
  not a whole-picture quality or alias-free resolution rating.
- The new grid/current stairs is less textured on that plate and changes
  wide-picture detail, but the fine-line charts still show aliasing and the
  held-out movie screen is not uniformly improved. Two larger-grid mono
  saturated-colour cases failed to display matched packet 30, including warm
  retries; receiver logs show lost acquisition/wrong profile hints. No colour
  success or general resolution multiplier is claimed for these candidates.
  A save-dir error on an empty held frame was traced to exporting `None`;
  saving now waits for an actual frame. The failed acquisition remains.
- Arithmetic/checks (tool only): legacy FrozenFold encode/decode/clean are
  bit-identical to HEAD on captured edge and video source coefficients, both
  families, smoothing off/on. Four new normalization/remapping/grid tests
  pass; focused nested/kernel/modem-integration/lazy-import run: 58 tests
  pass. Full modem discovery: 968 tests, 126 errors, all missing profile
  settings in the untouched analog `matched_viewer`/`native_source` kernels.
  Experimental compiled grid transforms measured about 0.179 ms per direction
  versus 0.143–0.144 ms for the library reference: they are **not faster**.
  A compiled mixed-radix alternative was measured slower still and removed.
  Performance is another reason this remains experimental.
- Evidence: local `tmp/v7-grid-stairs/` contains four tables and manifests,
  training provenance, source videos/charts, receiver/sender logs, native
  viewer screenshots, matched float frames, `compare-*.png`,
  `measurements.json`, `default-parity.json` and transform timings. Runners:
  `tmp/v7_grid_stairs_{prepare,runs,smooth,measure,parity}.py` and the existing
  grain live hooks. Temporary Pulse module unloaded after validation.
  **Item 14 stays open; neither candidate is selected for production.**

- Sizing fairness audit (2026-10-09, code inspection and source-stage tool
  measurements): the owner requested frequency/alias, line-grid phase and
  larger-size checks, then identified non-kernel sizing/averaging as a
  prerequisite. Two preliminary live frequency matrices were stopped and
  preserved, not treated as a fair grid-only comparison. Additional tables
  (120 x 144 and 160 x 192 luma) use the same repository-derived corpus,
  current stairs and packet slot budget as the earlier refitted controls.
- Source pre-shrink in `v7_source_dct._direct_planes` chooses integer blocks
  from the luma grid, and conditionally decimates each axis. With a native
  1280 x 720 source and factor 4, these four luma grids have analysis planes
  160 x 180, 427 x 360, 427 x 360 and 320 x 360 respectively; blocks,
  remainder handling and decimation differ. Chroma's additional decimation
  also changes even though its output grid remains 40 x 48. This changes
  the source sampling path, not just the codec's available grid.
- Luma adjustment is another averaging step: `source_luminance` forms a
  linear-light target and area-averages it onto the current luma grid before
  `luma_adjust` refits the picture. A grayscale 20.25 c/ph cosine with the
  explicit reference kernel has canonical coefficient gains 1.0004, 0.9999,
  0.9999 and 1.0000 before that adjustment, versus 0.5287, 0.7662, 0.8250
  and 0.8571 after it in this source-stage probe. These are sampler checks,
  not live decoded-picture results or a condemnation of colour repair.
- A verified source control uses preshrink factors 7, 5.6, 4.6666667 and 3.5
  respectively. All four then use the same physical blocks (one source pixel
  vertically, two horizontally), the same 2:1 decimation and the same
  320 x 360 luma / 160 x 180 chroma analysis planes. With luma adjustment
  off, shared cosine coefficients agree across grids to floating-point
  precision in canonical units. At 20.25 c/ph the four gains are all
  1.00004457732912; the small difference from one is chart quantization.
  The tested input stays well inside the source clamp (maximum magnitude
  0.508). Grid normalization/remapping round trips were also checked for
  all four sizes (`grid-check.json`).
- Kernel geometry audit (read in code/setup enumeration): `KernelContext.nu`
  measures frequency against the stock 48 x 40 transmitted rectangle;
  `viewer_solve._model` models a reduction to it before enlargement. This
  differs from the full decoded luma grid handed to the live viewer. Mode
  72 is treated as 0.9 cycles per sent pixel for every candidate, versus
  0.45, 0.36, 0.30 and 0.225 cycles per actual decoded pixel. Size-generic
  arrays alone do not make this a matched reconstruction model. A corrected
  kernel is not yet built or live-validated.
- Viewer audit: the standalone native viewer's recommended path includes
  4x DCT enlargement, edge reconstruction and guided chroma before the final
  shader. Its enlargement factor and local reconstruction radii therefore
  also vary in picture units when the decoded grid changes. Merely naming
  the final bicubic shader does not describe the full display path.
  The controlled diagnostic uses the built-in exact-viewport DCT renderer,
  nearest final sampling, edge/chroma reconstruction off and a fixed window;
  this evaluates all four grids on the same physical display lattice.
- Evidence: `tmp/v7-sizing-audit/source-stage-audit.json` and
  `tmp/v7_sizing_stage_audit.py`; preliminary live matrices in
  `tmp/v7-frequency-phase/` and `tmp/v7-frequency-phase-reference/`, including
  `kernel-geometry-audit.json` and `table-audit.json`. Controlled live matrix
  artifacts belong in `tmp/v7-frequency-phase-controlled/`. Source-stage
  probes are labelled tool-only and do not substitute for live pictures.
- Ladder-level audit (tool only, captured live source inputs): nominal kappa
  spacing is not the physical spacing selected for a picture. On the stereo
  edge input, current/current chooses ladder level 0 while current/fine
  chooses level 2 (ratio 1.5 per level); the median coefficient stair-bound
  width is 0.7818 versus 0.8546. The nominally finer candidate therefore has
  about 9% wider effective bounds on that input. Mono chooses levels 1 and 2,
  with widths 0.3031 and 0.2252, a reduction of about 26%, not 50%. The earlier
  negative result rejects those automatically level-selected candidates; it
  does not isolate a halving of physical stair spacing. The independent
  spacing check must use matched source preparation and the same current-table
  level decision at both spacings, with that level signalled normally on the
  real wire. Evidence: `tmp/v7-sizing-audit/stair-level-audit.json` and
  `tmp/v7_stair_level_audit.py`.
- Stereo shared-level fault (2026-10-09, controlled live run and code):
  the source/decoded frequency matrix exposed losses aligned with guest leg,
  not merely with grid size. `FrozenFold.choose_level` passed only
  `guest_position[0]`, `guest_sd[0]` and `guest_sector[0]` to the trial search,
  even for a two-leg table. A grating assigned only to the right guest leg
  was therefore treated as absent when selecting the shared ladder level.
  Both channels were received cleanly, their markers/signatures were valid,
  and both were chosen for display. The preliminary stock-unfold hypothesis
  was ruled out (this slices path has no stock ring guests); its trial patch
  was removed.
- Correction: `v7_sk_fold.choose_paired_level` scores both actual guest legs
  and both signs of the riding-detail hosts, then selects one shared level.
  This is compiled arithmetic; mono keeps its original search. No wire fields
  or frozen tables change. A leg-swap regression test checks that right-only
  detail is protected and the decision is symmetric on the corresponding
  swapped table. Focused nested/kernel/grid checks: 48 tests pass.
- First confirmation (live, same source/filter/grid/table/channel route and
  source index 30): the 20.25 c/ph cosine on the refitted 80 x 96 stereo table
  was carried by right guest 44. Before the correction, both received
  signatures reported level -3 and the decoded fundamental gain was about
  0.02. After it, level 7 was selected/signalled and gain is 0.9346. Evidence:
  `tmp/v7-frequency-phase-controlled/m072-p0-stereo-nested-baseline-`
  `current-current-{half-trace-warm,paired-level-warm}/`, including native
  screenshots, matched float frames, source coefficients and `halves.json`.
  The cold first reruns were retained separately. Full size/phase and matched
  physical-spacing/grain checks follow this correction; no general sharpness
  or grain verdict is inferred from that one grating.
- Controlled size/phase result, after the stereo correction: 48/48 stereo
  chart captures succeeded across 80 x 96, 100 x 120, 120 x 144 and 160 x 192
  luma grids (width x height), with fixed chroma and unchanged packet budget.
  The corrected right-leg checks now retain their intended frequency/phase.
  The native viewer gain tracks the decoded-grid gain closely: this controlled
  reconstruction is not the stage losing those coefficients. The independent
  mono matrix remains applicable because its level search did not change.

  | Luma grid | Selected stereo screen gains: 20.25 / 21.94 / 25.31 / 27.56 / 31.50 / 39.38 c/ph, zero phase |
  |---|---|
  | 80 x 96 | 0.934 / 0.888 / absent / absent / absent / absent |
  | 100 x 120 | 0.880 / 0.817 / 0.993 / unassigned / absent / absent |
  | 120 x 144 | 0.919 / 0.823 / 0.867 / 0.936 / 0.716 / absent |
  | 160 x 192 | 0.826 / 0.821 / 0.587 / 0.632 / 0.709 / 0.586 |

  "Absent" here means outside the source coefficient grid; "unassigned"
  means source gain is approximately 1 but the table allocates no packet slot
  to that exact coefficient. In particular, the 100-wide grid can encode the
  mode-98 source but cannot transmit its zero-phase coefficient. The 160-wide
  mono candidate likewise leaves modes 98/112/140 unassigned. Enlarging the
  decoded grid cannot repair that allocation limit. Mono zero-phase screen
  gains at 25.31/27.56/31.50 c/ph on 120 x 144 are 0.79/0.58/0.68;
  at 160 x 192 they are 0.66/0/0. The largest grid is not uniformly best.
- Alignment is frequency- and allocation-dependent. At 25.31 c/ph, stereo
  100 x 120 gives screen gains 0.993/0.900/1.003 for phase 0/pi/4/pi/2:
  pi/2 is the strongest tested alignment, but all three pass the conservative
  phase/residual criterion. Stereo 120 x 144 gives 0.867/0.824/0.892;
  160 x 192 gives 0.587/0.743/0.894, with pi/4 failing the quadrature criterion
  despite its higher contrast. At 27.56 c/ph, 120 x 144 instead favours zero
  phase (0.936/0.875/0.844). On 100 x 120, shifting an unassigned mode produces
  nearby transmitted coefficients, visible bars and gains 0/0.163/0.343, but
  residuals rise to 0.256/0.375 and every tested phase fails. That is not clean
  recovery of the missing detail. There is no universal best line alignment.
- Scope of the resolution claim: these are isolated horizontal frequencies
  (vertical bars), not a dense two-axis resolution sweep. The 120 x 144 table
  has the strongest balanced result among these sampled higher-frequency
  cases; 160 x 192 adds the tested 39.38 c/ph stereo detail at reduced contrast.
  Neither establishes continuous alias-free bandwidth, a uniformly sharper
  video picture, or a production replacement. Source averaging/decimation was
  physically matched, luma adjustment/sharpening disabled, and an explicit
  reference source kernel used. The shipped geometry-dependent source kernels
  still need decoded-grid-aware modelling before comparisons under those
  kernels can be attributed to grid size alone.
- Controlled physical-spacing result: repeated old/new grid x current/fine
  stairs with the current table's level decision used for both candidates,
  actual signalled levels, matched source preparation and native viewport
  reconstruction. All 56 requested edge/static-video/moving-video/colour/noise
  captures (including edge/static-video smoothing off/on) succeeded at 96 kHz;
  zero input-gap events or decoder exceptions. On the static edge, current/fine
  levels match exactly: mono 1/1, stereo 0/0. Native flat-patch texture
  (combined RMS standard deviation, 8-bit units, including ringing) is:

  | Mode / smoothing | 80 x 96 current / fine | 100 x 120 current / fine |
  |---|---:|---:|
  | mono / off | 4.049 / 3.989 | 4.089 / 4.218 |
  | stereo / off | 4.323 / 4.630 | 4.235 / 4.174 |
  | mono / two passes | 3.760 / 3.820 | 3.857 / 4.099 |
  | stereo / two passes | 3.834 / 4.355 | 3.833 / 3.942 |

  This cleaner comparison still rejects finer spacing as a consistent grain
  fix. Native contact sheets show redistribution into finer/speckled texture,
  not removal, and no uniform video improvement. Larger-grid/current-spacing
  edge texture is also not consistently lower once source/display sizing is
  matched. Host quantisation remains a demonstrated contributor; changing
  its nominal spacing alone has not supplied a successful remedy. Item 14
  stays open.
- Evidence and validation: corrected size results and inspected native contact
  sheets are in `tmp/v7-frequency-phase-paired/{REPORT.md,measurements.json}`;
  the unaffected mono results are in `tmp/v7-frequency-phase-controlled/`.
  Matched-spacing frames, logs, source provenance, measurements and inspected
  contact sheets are in `tmp/v7-spacing-paired-controlled/`. Static inputs are
  constant FFV1 videos; three early moving-video cases lack a packet-matched
  source capture and are not used for source-error comparison. No Kodak images
  were used. One gap occurred in the selected corrected frequency runs; all
  selected captures succeeded and no decoder exceptions occurred.
- Cost: on the captured grating, the left-only search takes 0.596 ms and the
  corrected two-leg search 1.248 ms. The extra scoring is necessary for the
  correction. A value/layout-aware cache avoids repeating the search for an
  unchanged picture and shares the result across legs even when callers copy
  the arrays. Measured corrected pair preparation is 1.126 ms with a fresh
  search versus 0.212 ms for an unchanged picture, with bit-identical symbols.
  Regression checks cover copied inputs and mutation of reused arrays.
  Evidence: `tmp/v7-sizing-audit/paired-level-timing.json`.
- Final checks: 90 focused nested/grid/live-input/app-integration/lazy-import/
  ASCII tests pass; `git diff --check` passes. Full modem discovery runs 970
  tests with 126 errors, the same existing missing-profile-settings failures
  in the untouched analog `matched_viewer`/`native_source` kernels. The test
  logs are in `tmp/v7-sizing-audit/`. Temporary Pulse module 178 was unloaded;
  refreshed routing shows only stereo `loop` / `loop.monitor` at 48 kHz, with
  those still the default sink/source. The 96-kHz, channels-24/25 evidence is
  the explicitly created software route, not a physical tape/device test.
- Origin audit, owner-directed reconsideration (2026-10-09): distinguish
  random uncertainty from a deterministic pattern. Exact-symbol tool replay
  uses captured constant-chart source coefficients and the recorded live
  level, directly calls the actual nested encoder/decoder, supplies zero
  channel noise and uses inverse DCT for inspection. No audio samples,
  audio bit-depth conversion, display shader noise or stair dither occur.
  The edge cross-hatching is already visible in that replay. Keeping the
  transmitted coefficients exact but zeroing untransmitted positions also
  produces structured ripples. Thus coefficient omission and codec error
  both contribute, before the audio path. In the same dark patch, standard
  deviation in 8-bit luma units is:

  | Stage | mono | stereo |
  |---|---:|---:|
  | Prepared source | 1.096 | 1.096 |
  | Exact coefficients at transmitted positions; omitted positions zero | 2.471 | 1.600 |
  | Actual nested codec, exact symbols and zero channel noise | 3.497 | 3.689 |
  | Captured live decode | 3.996 | 4.074 |

  These totals are not additive contributions: the underlying waves can
  cancel or reinforce. Live-minus-exact-codec patch standard deviations are
  2.017 mono / 1.527 stereo; that difference includes real recovery and
  noise-dependent decoder behaviour, not specifically audio quantisation.
  Live and exact-codec error maps correlate 0.871 mono / 0.931 stereo.
  Exact-symbol checks also cover the held-out static video chart.
- A truly uniform source in the same exact-symbol codec has whole-frame
  texture of just 0.025 mono / 0.006 stereo luma codes. The large chart
  pattern is therefore associated with reconstructing edge/detail content,
  not an unavoidable general random-noise floor. Every omitted or altered
  DCT coefficient contributes a spatial cosine wave; their fixed sum can
  look like grain or cross-hatching. Deterministic rounding can cause such
  a pattern too: the failure of finer stairs to fix it does not disprove
  the earlier original-host substitution evidence.
- Hidden-noise/precision audit: nested `_draw` is a seeded noise simulation
  used only to score candidate levels; it is not added to transmitted
  symbols. Seeded stair offsets apply only when modem dither is enabled.
  The receiver GUI has optional artificial display grain (default off) and
  separate output dither (default on, up to one 8-bit colour code). The
  standalone `v7_gl_viewer.run` used by these live experiments does not set
  the shader's grain/dither amplitudes, leaving their GL initial values zero;
  GUI defaults must not be inferred from that test path. Sender and receiver
  PortAudio streams use float32; the temporary Pulse sink was explicitly
  observed as s16le, 25 channels, 96 kHz. There is a real float-to-16-bit-to-
  float conversion, not a discovered format reinterpretation. Its effect on
  weak nested detail remains unmeasured by a matched bit-depth comparison;
  it cannot explain the pattern already reproduced without audio.
  Evidence: `tmp/v7-grain-origin/{measurements.json,uniform-input.json,`
  `stereo-nested-edge.png,aspect-mono-nested-edge.png}` and
  `tmp/v7_grain_origin_audit.py`. Tool-only evidence is labelled accordingly.
- Source-first check after the owner identified fine lines in the prepared
  source: compute the DCT directly on the original 1024 x 768 grayscale edge
  PNG, take its first 96 x 80 coefficients with canonical normalization, and
  inverse-transform those. This bypasses source block averaging, decimation,
  modem and audio. It reproduces the source's fine lines: dark-patch texture
  is 1.09590 luma codes versus 1.09613 for the captured prepared source; their
  difference has standard deviation just 0.00688 codes. The visible source
  ripples therefore do not require a sampling alias; rectangular spectral
  truncation alone reproduces them. Subsequent exact coefficient selection
  introduces holes in that spectrum without relocating any frequency. It
  destroys cancellations around the edge and strengthens the pattern; this
  stage cannot introduce literal frequency-folding aliasing in its continuous
  inverse-DCT interpretation. The owner's observed progression is real, but
  distinguishing spectral-truncation ringing from sampling aliases matters
  for the remedy. Inspect actual supported spectrum/source band shaping next,
  rather than assuming audio precision is the cause. Evidence:
  `tmp/v7-grain-origin/source-truncation.json`.
- Owner-directed systematic limits experiment: replace isolated comparisons
  with increasing-detail sweeps, stage-by-stage error curves and refinement
  of observed transitions. Six real 3:4 luma grids: 60 x 72, 70 x 84, 80 x 96,
  100 x 120, 120 x 144, 160 x 192 (width x height). Smaller tables are fitted
  from the same 38 repository pictures and retain the layout's required
  hosts/riding detail, with unchanged packet budget. Out-of-grid legacy
  coefficients are explicitly discarded/zero-filled, never wrapped into
  narrower rows; compiled mapping and its regression check cover this.
  Other layouts need their own required-position checks.
- Protocol is fixed before results: analytic fine-line sweeps over frequency,
  orientation, three phases and two contrasts; clean-edge sweeps with
  progressively higher hard/Gaussian LPF cutoffs. Measure prepared source,
  exact transmitted coefficient selection and actual nested-codec output
  separately, on one common reconstruction lattice. Fine-line acceptance:
  >=80% signed gain, <=10% quadrature and <=10% unwanted RMS. Edge acceptance:
  <=1 luma code flat-error RMS, <=2 code overshoot, <=20% edge-width growth
  (at least one common-lattice pixel allowance). These are declared engineering
  criteria, not universal perceptual limits; keep raw curves and tradeoffs.
  Refine transitions without assuming monotonic performance, then verify
  selected boundary cases on the actual 96-kHz live channels-24/25 route.
  Exact-symbol screening is explicitly not audio/bit-depth validation.
  Scripts: `tmp/v7_detail_limits.py`, `tmp/v7_detail_limits_report.py`;
  protocol/artifacts: `tmp/v7-detail-limits/`.
- Initial systematic screening completed: 17,568 fine-line trials and 432
  edge cases, followed by two frequency-transition refinement rounds and
  168 additional Gaussian edge cases at quarter-step cutoff increments.
  Edge trials are repeated three times and are bit-identical; this checks
  determinism, not statistical uncertainty. Off-axis diagonal midpoint
  artifacts are retained but excluded from the fixed-45-degree curve.
- Exact-symbol edge result: all six grids have the same first acceptance
  boundary within the refined intervals. Mono passes Gaussian half-gain
  cutoffs through 5.25 c/ph and first fails at 5.50; stereo passes through
  11.50 and first fails at 11.75. At those first failures, the prepared source
  and ideal carried coefficients pass; the nested codec fails the <=2-code
  overshoot criterion. On 80 x 96 mono, cutoff 5.50 gives source/carried
  overshoot approximately 0/0.00013 codes, decoded 2.503 codes. On stereo,
  cutoff 11.75 gives approximately 0.000001/0.00171/2.016 codes. Flat-error
  RMS is 0.821 mono / 0.458 stereo, below the separate 1-code threshold.
  These specific boundaries are NOT general grain-free bandwidth claims.
  Their passing edges are quite soft: roughly 40 reference pixels wide for
  mono and 19 for stereo on the common 320 x 384 lattice. Plain Gaussian
  filtering has a quantified sharpness cost; it is not a proposed fix.
- Fine-line curves also contain holes and later recoveries. Under the fixed
  all-phase/all-contrast acceptance criteria, horizontal-detail prefixes end
  at 17 c/ph mono and 28 c/ph stereo for every grid. At the first mono failure
  the ideal coefficient selection already loses enough of a shifted grating
  to fail, while some stereo first failures arise only after nested coding.
  Vertical/diagonal curves differ and are retained in REPORT.md, rather than
  summarized as an isotropic resolution number. Frequency fits use the whole
  picture and are stricter than the earlier central-80% isolated checks.
- Live confirmation is in progress at the selected edge and horizontal-line
  boundaries. The first smaller-grid launch exposed the sender's square
  startup warm-up: a table containing only 3:4 entries cannot handle that
  warm-up. The failed launch and routing cleanup are preserved in
  `tmp/v7-detail-live/`. Smaller live tables include additional 1:1 warm-up
  entries; all 48 3:4 arrays per size were verified bit-identical to the
  screening tables. Actual live artifacts are in `tmp/v7-detail-live-ready/`.
  Fifty focused nested/grid/kernel checks pass after the smaller-grid work;
  no production table/default changes or new kernel corrections are promoted.
- First live boundary round completed: 36/36 matched captures, one input-gap
  event, zero decoder exceptions. The live float recovery does not simply
  match exact-symbol delivery. For 80 x 96 mono at Gaussian cutoff 5.25,
  flat-error RMS against the actual prepared source is 0.640 codes in the
  exact-symbol codec versus 2.455 live; whole-picture live-minus-exact-codec
  RMS is 2.367 codes. Stereo at cutoff 11.5 gives 0.429 versus 1.192 flat RMS,
  with live-minus-exact RMS 1.096. These differences are spatial variation,
  not chiefly a brightness/gain offset: source-to-live fitted gains are
  1.00029 mono / 1.00017 stereo, with mean live-minus-exact offsets below
  0.006 codes. Thus codec-only edge boundaries must not be presented as live
  grain-free limits or as a complete cause of the live texture.
- Interpretation correction (owner challenged the earlier summary): "nested
  encoding/decoding causes the first failure" refers only to the declared
  <=2-code edge overshoot criterion for that exact-symbol sweep. At the first
  mono/stereo edge failures, flat error still passes its separate <=1-code
  rule. It does not locate a particular codec operation or prove that the
  entire grain originates there. Source truncation, sparse coefficient
  selection, codec error and waveform/recovery effects remain distinct
  measured stages.
- Boundary representatives are selected by largest criterion violation,
  rather than lowest gain (a lowest-gain case can still pass while another
  phase fails). Additional representative checks and a matched audio-format
  comparison are in progress: identical sources/levels, 96 kHz, channels
  24/25, s16le versus float32le temporary Pulse sink format. Three independent
  live repeats of the 80 x 96 mono cutoff-5.25 case accompany old/new-grid
  edge cases. Stream/server formats are recorded while streams are open.
  This directly tests the owner's bit-depth hypothesis; no outcome is
  assumed from the audio-free screening. Initial 36-case measurements are
  preserved as `tmp/v7-detail-live-ready/measurements-initial-36.json`.
- Audio-format result: all 13 additional matched-format captures succeeded
  (three independent s16le repeats and ten float32le cases/repeats), with zero
  input gaps or decoder exceptions. Source coefficient arrays are bit-identical
  and signalled levels match. Mono 80 x 96 cutoff 5.25 flat-error RMS is
  2.45530 codes on s16le versus 2.45535 on float32le; the three repeats of each
  give the same reported error on this deterministic software route. Other
  old/new-grid edge cases likewise differ only slightly (up to about 0.003
  codes). Server inspection while streams are open verifies float32le clients,
  25 channels, 96 kHz, and the requested actual sink/monitor formats. The
  floating-point route has no 16-bit sink conversion. Changing that conversion
  does not remove the texture. Evidence: `tmp/v7-detail-limits/BITDEPTH.md`,
  `bitdepth-comparison.json`, and `tmp/v7-detail-bitdepth-{s16,float}/`.
- Waveform stage isolation (tool only, inputs already live-validated): encode
  32 actual modem packets from the captured prepared sources, run the actual
  emission/rate conversion to float32 at 96 kHz, and decode in memory through
  the live profile dispatcher. No sound device/server is opened. Mono 80 x 96
  produces 2.45598-code flat error versus 2.45535 live; stereo produces 1.19279
  versus 1.19176. Whole-picture live-versus-memory differences are only 0.0184
  and 0.0112 codes. Old/new mono/stereo cases all reproduce the extra recovery
  error. Keeping exact encoded numbers but supplying measured decoder noise
  nearly matches the zero-noise codec; supplying recovered numbers with zero
  noise does not cure it. Thus incorrect recovered numbers, rather than just
  the final decoder's noise estimate, cause the additional error. A diagnostic
  direct inverse of the eight-coefficient groups does not cure it either.
  A separate native-48-kHz memory replay retains the error, excluding the 2x
  output-rate conversion as its principal cause. All actual live validation
  remains at 96 kHz. Evidence: `tmp/v7-waveform-stage*/`.
- Concrete waveform contributor: `v7.encode_pulse_frame_coeffs` calls
  `shape_emission` on the entire image body before framing is added.
  `v7_core.shape_emission` applies a 63-tap 14-kHz FIR forward/backward: its
  interior effective response spans 125 samples, reaching 62 samples each
  side. The wire's cyclic prefix is only 16 samples, and the early FFT window
  has 12 samples of left margin and 4 of right margin. Filtering across
  symbols therefore breaks the independent-carrier approximation: neighbouring
  waveform blocks mix and recovered coefficient numbers acquire deterministic
  errors. This is not an injected random noise source. `bound_emission` already
  documents the orthogonality tradeoff for long filters; nested decoding
  magnifies the resulting small symbol errors into visible texture.
- Causal body-filter bypass, memory: retain shaped preamble/EOF, codec, source,
  levels and receiver; bypass only the sender's body filter. On the same old
  mono case, encoded-symbol RMS error falls from 0.013253 to 0.000251 and flat
  error falls from 2.456 to 0.643. Stereo symbol errors fall from about 0.013
  to 0.000198, flat error from 1.193 to 0.430. Restoring ordinary receiver
  filtering/warm-up while applying the bypass only during encoding gives the
  same results, ruling out receiver-side hook effects. Evidence:
  `tmp/v7-waveform-stage-sender-filter-bypass/`.
- Live causal confirmation: 8/8 matched filtered-edge captures plus 16/16
  repository sharp-edge/static-video filter-on/off captures succeed at 96 kHz
  on channels 24/25, with zero input gaps or decoder exceptions. Prepared
  source arrays and levels match exactly. On filtered edges, the live recovery
  approaches the exact-symbol codec when the body filter is bypassed:

  | Mode / grid | Flat error, filter on / off | Live minus exact-codec RMS, on / off |
  |---|---:|---:|
  | mono / 80 x 96, cutoff 5.25 | 2.455 / 0.643 | 2.367 / 0.039 |
  | mono / 100 x 120, cutoff 5.25 | 1.814 / 0.644 | 1.702 / 0.037 |
  | stereo / 80 x 96, cutoff 11.50 | 1.192 / 0.430 | 1.096 / 0.020 |
  | stereo / 100 x 120, cutoff 11.50 | 1.423 / 0.430 | 1.382 / 0.022 |

  Units are 8-bit image brightness codes. These are not percentages of total
  grain: spatial error components can cancel/reinforce.
- Original sharp chart result: the body filter is a contributor, not the sole
  cause. Combined dark/light flat-patch texture (including ringing), measured
  at one common reconstruction size, changes mono 80 x 96 from 4.035 to 3.427
  codes, mono 100 x 120 from 4.087 to 3.502, stereo 80 x 96 from 4.312 to 3.932,
  stereo 100 x 120 from 4.263 to 4.007. Native contact sheets show residual
  cross-hatching after bypass. Static held-out video source-error RMS improves
  in all four mode/grid comparisons but detail losses remain. Therefore
  neither "the audio filter explains all grain" nor "source LPF fixes the
  codec" is established. Remaining source/selection/quantisation errors need
  separate corrective design, and the waveform filter needs a bandwidth-
  preserving remedy rather than an unqualified production bypass.
  Evidence: `tmp/v7-body-filter-live/{REPORT.md,measurements.json,`
  `filtered-edge-comparison.json,compare-*.png}` and
  `tmp/v7-detail-body-filter-off/`. Native edge/video contact sheets were
  inspected. These diagnostics do not change production emission settings.
- Latest routing check after causal/format tests: temporary modules unloaded;
  only stereo `loop` / `loop.monitor` remain (48 kHz sink/monitor), still the
  default sink/source. `git diff --check` passes. Item 14 remains open for a
  corrective design and validation against the measured sharpness/error curves.

- Owner-requested simple side-by-side resolution/colour round: 12/12 live
  captures of horizontal bars, vertical bars and six saturated colour patches,
  mono/stereo nested, 80 x 96 versus 100 x 120. Actual native viewer at 96 kHz,
  Pulse channels 24/25, float32 route; ordinary body emission filter ON,
  current stairs, smoothing OFF, matched physical source averaging/reference
  kernel, fixed 40 x 48 chroma. No input gaps or decoder exceptions. Native
  contact sheets include the original chart alongside both received grids;
  all six sheets inspected. These charts show no clear general sharpness
  improvement from the larger grid: fine-line contrast losses and false
  patterns remain. Colour patch interiors stay close to the originals at
  both grids, while edge spread/ringing remains visible. Mean central-patch
  RGB error (native screenshot against original, 8-bit codes) is mono
  1.78 / 1.75 and stereo 0.32 / 0.36 for old/new respectively; this is not
  calibrated colourimetry and excludes edge damage. Whole-picture luma RMS
  against the prepared source is higher on the larger grid for every chart,
  but that metric alone is not a resolution rating. Evidence:
  `tmp/v7-resolution-color/{REPORT.md,measurements.json,*nested-*.png}`.
  Route cleanup verified: only `loop` / `loop.monitor` remain and retain
  default assignments. No production settings were changed.

- Text round: 8/8 live captures, zero gaps/exceptions, same old/new grids and
  settings as the simple resolution/colour round. Regular DejaVu Sans/Serif,
  seven descending em sizes, both black-on-white and white-on-black. All four
  relative-size sheets inspected; small strokes merge and backgrounds retain
  structured texture. Larger text remains recognisable, but no blinded reading
  threshold is claimed. Source charts are 768 x 1024, not grid-sized inputs:
  source reduction, sparse carried coefficients, nested encoding and waveform
  recovery all precede the displayed result. Evidence: `tmp/v7-text/`, including
  equal/relative sheets, `chart.json`, `REPORT.md`, raw packets and sources.
- Owner's next requested isolation is aspect ratio. Experimental tables keep
  sampled luma dimensions fixed per size across layouts: 96 x 80 or 120 x 100
  (rows x columns). Layout-dependent coefficient allocation/display mapping
  changes, so this must not be described as varying the sampled rectangle's
  dimensions. Live text comparisons are running at 3:4, 1:1 and 4:3, both grid
  sizes and both nested modes. Glyph shapes and physical heights are unchanged;
  larger aspect canvases add white side margins, and capture width follows
  each original to keep source height constant. This measures the complete
  aspect-dependent pipeline, with source/packet artifacts retained for stage
  attribution. Protocol: `tmp/v7-aspect-text/METHOD.md`.
- Aspect round completed: 12/12 captures, zero input gaps/exceptions, all at
  96 kHz on channels 24/25. Packet geometry verified as the selected fixed
  grid with unchanged chroma, finite values. Native full-canvas and matched
  central-text-area comparisons inspected for both modes. All three aspects
  retain substantial smear; landscape shows stronger horizontal stroke
  merging in this test. This is the complete aspect-dependent pipeline, not
  an isolated allocation-only comparison: at fixed columns, adding side
  margins reduces samples across the unchanged text area. The 768-pixel-wide
  text area receives about 80/60/45 columns (portrait/square/landscape) on the
  old grid, or 100/75/56 on the new. Thus a source-sampling cost accompanies
  aspect-dependent allocation; these captures alone cannot assign a fraction
  of damage to each. Equal-height central crops avoid presentation-size
  confounds. Evidence: `tmp/v7-aspect-text/{measurements.json,*matched-text-area.png}`
  and captured sources/packets. Temporary route removed; fresh routing checks
  show only default `loop` / `loop.monitor`. Production settings unchanged.

- Owner requested conversion/memory audit of text smear. Tool-only stage
  reconstructions use actual captured live source/packet 30, both sizes and
  nested modes, at one 288 x 384 DCT reconstruction size. Prepared source is
  substantially sharper than exact sparse carried-coefficient reconstruction;
  substantial stroke merging/structured background texture appears already
  when unsupported coefficients are zeroed, with no nested rounding, waveform,
  injected noise or frame-history blend. The source reduction does add some
  ringing/detail loss, but does not account for the full displayed smear.
- Actual `_values` conversion with matched settings reproduces captured luma
  coefficients within 4.1e-13. Text/bars/text gives bit-identical text values;
  same input-buffer reuse, different input strides, preservation of earlier
  returned arrays and blank-after-text versus blank-after-bars checks all
  pass at both sizes. Blank output stays white within 6e-14 normalized units.
  Exact nested encode/decode text/bars/text and preserved previous decoded
  arrays likewise pass for both modes/sizes. No source or exact-codec stale
  memory/history error reproduced. This does not exhaustively exclude live
  threading/ownership races: `LatestFrame.publish` retains references, not
  copies. Viewer inspection shows full per-plane texture uploads on frame
  changes, not a temporal blend. Diagnostic runs disable nested hold/dither/
  smoothing; `Held.update` resets/returns the current luma with hold disabled.
  Evidence: `tmp/v7-conversion-audit/{REPORT.md,measurements.json,*stages.png,`
  `*conversion.png}`. All stage panels are coefficient reconstructions, not
  new live viewer captures. No production code changed for this audit.

- Owner's full-support math challenge: deterministic grid-sized grayscale
  white-noise, impulse and separate x/y ramps on (rows, columns) (96,80),
  (120,100) and transposed (100,120). All full-support scipy/SourceCoder/
  compiled FoldGrid roundtrips, matched-grid actual direct source conversion
  and same-grid display reconstruction return zero changed rounded 8-bit
  pixels. Maximum source identity error across stimuli is 9.4e-12 image codes;
  compiled grid roundtrip 7.1e-12; float32 display identity 0.000122 codes.
  Display 2x enlargement agrees with independent zero-padded DCT reference
  within 0.000146 codes; returning the full band to the original grid gives
  zero changed 8-bit pixels. The source projection matrix, isolated from
  averaging/decimation, agrees with independent 2x-source DCT truncation
  within 2.2e-12 codes. No transform, scale or row/column swap error reproduced.
  Enlargement creates new samples, so near-half-code new-sample rounding
  counts are not an identity criterion. Coefficient arrays are not pixels.
- Noise loss at the sparse boundary is separately quantified without audio:
  80 x 96 mono/stereo exact-selection RMS errors 62.233/57.100 codes;
  100 x 120 mono/stereo 67.350/64.350. Full grids have 7,680/12,000 positions;
  carried distinct luma positions remain 2,008 mono or 2,880 stereo.
  Spatial residual norm equals omitted-coefficient norm (Parseval) within
  7.2e-15 normalized units. Nested encode/decode adds further coefficient
  errors, with RMS against exact-selection pictures 7.17–10.35 codes on these
  noise blocks. Thus full-support conversion is pixel-perfect at 8-bit output;
  the current nested packet is not a full-support pixel transport. Evidence:
  `tmp/v7-math-identity/{measurements.json,support-loss.json,*native.png,`
  `*support.png}` and raw npz arrays. This is arithmetic/stage isolation,
  not a new live audio/noise-floor or colour validation. Production unchanged.

- Replacement owner-required actual live noise test (2026-10-10): 8/8
  captures, zero input gaps/exceptions, both nested modes and 80 x 96 /
  100 x 120 grids, independent RGB noise plus grayscale noise. Actual PNG ->
  lossless RGB video -> live sender conversion -> modem audio over PortAudio
  -> live receiver -> RGB export/native GL viewer. Captured RGB input is
  byte-identical to each original PNG and has matching grid dimensions;
  receiver packet geometry and 96-kHz capture are verified. Pulse channels
  24/25 on the float32 software route, normal body emission filter ON,
  reference source kernel, no luma adjustment/sharpening/smoothing/hold/dither.
  Native viewer images inspected. Both RGB and gray outputs are substantially
  altered. Stereo RGB export RMS error is 70.669 / 71.468 codes (old/new),
  gray 58.929 / 65.144; mono RGB 71.386 / 72.087, gray 63.399 / 67.742.
  Export uses the application's `values_image` on actual recovered packet
  pixels, including its chroma enlargement/colour conversion; these are not
  measurements of a standalone source kernel. Viewer screenshots are shown
  separately and retain actual viewer aspect. This establishes end-to-end
  damage, not its location or cause, and does not rehabilitate the withdrawn
  standalone conclusions. Evidence: `tmp/v7-rgb-noise-live/{REPORT.md,`
  `measurements.json,*nested-*.png}` plus raw originals, input captures,
  recovered packets, receiver RGB exports and full viewer screenshots.
  Fresh route checks verify temporary module removed and defaults remain
  `loop` / `loop.monitor`. No production changes.

- Owner identified another missing control: matching input to the 80 x 96 /
  100 x 120 sampling grid is not matching the source to a fully carried pixel
  grid. Actual full-support pixel controls are running using existing
  aspect-fold-500 `--pixel-encode` robust/large modes and the actual Pixel
  viewer. Square source/carried luma grids are 42 x 42 and 48 x 48; portrait
  38 x 50 and 42 x 56. Gray noise varies per pixel; RGB block noise varies per
  2 x 2 block to match half-size chroma, rather than demanding independent RGB
  pixel recovery from subsampled colour. Input RGB and receiver pixel_shapes
  are checked, and the scored RGB will be sampled from actual viewer screenshot
  cell centres, with no standalone reconstruction. 96 kHz, channels 24/25,
  normal audio filter ON. These are a distinct full-support pixel-mode control,
  not a claimed correction of nested encoding. Evidence root:
  `tmp/v7-exact-pixel-live/`.
- Exact carried-grid round completed: 8/8 actual live captures, zero gaps or
  decoder exceptions, verified 96-kHz capture, unchanged sender input RGB and
  receiver pixel_shapes. Actual Pixel-viewer screenshots inspected; errors
  below are screenshot cell-centre RGB against original RGB, without a
  standalone reconstruction. Robust gray RMS is 1.540 codes at 42 x 42 and
  1.723 at 38 x 50, maximum channel errors 6/8; the original noise pattern is
  retained closely, but not pixel-exact. Large gray RMS is 30.212 at 48 x 48
  and 32.883 at 42 x 56, maxima 107/122. Full luma support does not by itself
  deliver pixel-exact recovery on this live path. RGB-block controls show
  substantial errors: robust 49.016/49.667 RMS; large 52.288/52.073. Important
  qualification: robust chroma rectangles have 441/475 coefficients per plane
  and fit 480 carried chroma positions; large chroma rectangles have 576/588,
  so matching 2 x 2 source colour blocks alone does not make the large colour
  test a full-support RGB identity control. The large gray test remains a
  full-support luma control. This round uses aspect-fold-500 pixel mode,
  not nested-mode tables; no inference of a specific math/memory/filter cause
  is established. Normal body audio filter remains ON. Raw input, receiver
  packets and native screenshots retained; temporary route removed and fresh
  checks show only default `loop` / `loop.monitor`. Evidence:
  `tmp/v7-exact-pixel-live/{REPORT.md,measurements.json,compare-*.png}`.

- Pixel-colour support correction during failure investigation: the preceding
  statement that robust chroma rectangles fit "480 carried" coefficients per
  plane used the nominal base-table size, not the actual wire ranks. Code
  inspection shows `_rank_tables` keeps head/body plus only 96 fixed tail slots,
  and `_pixel_tables` puts 1,920 luma entries first in that allocation. Runtime
  transmitted chroma counts must be read from the actual live packet model
  before claiming a full-support RGB control. The previous colour-block test
  is not established as full-support RGB. Live baseline/filter-off/guest-
  threshold comparisons with actual packet traces are running for the square
  large gray and robust colour cases, plus a robust tinted-noise control with
  varying luma and constant chroma. No individual cause inferred yet.
  Evidence root: `tmp/v7-pixel-failure-live/`.

- Live failure isolation: six actual sender/PortAudio/receiver/Pixel-viewer
  cases complete with zero input gaps/exceptions, verified 96 kHz / channels
  24/25 and identical input RGB. Runtime packet trace at source index 30
  shows square large gray's measured fold-signature residual 0.112839 exceeds
  `guest_noise_max` 0.1 in `FoldCodec._decode_companded`; all 400 picture guest
  coefficients are set to zero, despite the host/confidence path accepting
  the packet. Baseline viewer RMS is 30.212. Sender-body-filter bypass alone
  lowers measured residual to 0.001911, retains all 400 guests and reduces
  viewer RMS to 10.212. Raising only the receiver guest threshold keeps all
  guests but yields 24.883 RMS, so forcing them through a distorted waveform
  is not equivalent to removing the distortion. This is a measured live
  filter -> threshold -> lost-detail contribution in this pixel-mode case.
- Runtime transmitted allocation is 1,920 base luma entries, 142 Cb and 258
  Cr, not the nominal 480 chroma entries per plane. The 96 fixed-tail policy
  drops much of the full base model's chroma. Robust RGB-block RMS remains
  49.015 baseline versus 49.003 with body filtering bypassed. A robust source
  with varying luma and constant chroma (RGB channel offsets on bounded gray
  noise, no clipping) returns 0.994 RMS. These live results support separating
  missing fine colour support from the luma fold-threshold failure; they do
  not establish a colour transform arithmetic fault. Correct the earlier
  "robust chroma fits the carried budget" statement: it fit the nominal
  rectangle, not the actual transmitted ranks. Pixel-grid full luma support
  must not be labelled full RGB support.
- Sender runtime companding trace also records 118/400 square-large-gray
  picture guests beyond the normalized ±12 clipping limit (maximum absolute
  input 34.164). A paired sender/receiver limit-change control is running with
  body filtering bypassed to isolate the remaining 10.212-code error. Do not
  claim its outcome before live confirmation. These checks are pixel-mode
  controls, not a complete attribution of nested text smear. Evidence:
  `tmp/v7-pixel-failure-live/{DIAGNOSIS.md,diagnosis.json,compare-*.png}`;
  raw actual sender guest inputs/receiver trace packets are retained.

- Paired live companding-limit control completed: two further cases, zero
  gaps/exceptions, same actual 48 x 48 gray input, Pixel viewer and 96-kHz
  channels 24/25 route. With sender body filtering bypassed in both cases,
  increasing the matched sender/receiver companding limit from ±12 to ±48
  reduces actual viewer RMS from 10.212 to 1.420 codes. No source guest exceeds
  ±48; all 400 picture guests are retained. Thus sender clipping contributes
  to the remaining large-grid noise error, separately from the filter-driven
  receiver guest-drop decision. Together the two diagnostic changes reduce
  normal live error 30.212 -> 1.420, close to robust gray's 1.540 but not
  pixel-perfect. Source/normal/diagnostic actual viewer cell comparison
  inspected: `tmp/v7-pixel-limit-live/original-normal-diagnostic.png`;
  runtime traces and decisions in `diagnosis.json` / `DIAGNOSIS.md`.
  This confirms mechanisms in the pixel-mode controls, not a complete cause
  of nested text smear. Production filter/table/limit defaults unchanged.
  Temporary modules removed; fresh route checks show only default `loop` /
  `loop.monitor`. `git diff --check` passes.

- Owner requested waveform-generation/mixing and tail audit before choosing
  a fix. Actual sender stages captured: generated OFDM body, pulse packet
  before coded status overlay, final packet after overlay, and live rank maps;
  receiver/Pixel or native viewport viewer outputs remain the judge. Twelve
  baseline/13-tap-causal/filter-bypass captures complete with zero gaps or
  exceptions at 96 kHz / channels 24/25. The causal 13-tap candidate respects
  the early FFT's 12-sample left margin and removes measured steady-symbol
  mixing, but worsens live recovery: large gray RMS 31.104, robust tinted
  10.563; it is rejected. This shows that finite filter memory alone is not
  enough; receiver timing/phase/channel-estimation assumptions also matter.
- Eight further matched live captures compare ordinary body shaping with a
  centred 9-tap zero-delay FIR (4 samples each side, within the FFT window's
  left/right margins of 12/4). Zero gaps/exceptions. With paired ±48 guest
  range fixed in both pixel variants, large gray RMS drops 30.200 -> 4.017,
  fold residual 0.005242 is below the 0.1 guest cutoff and all detail is kept;
  robust tinted 0.994 -> 0.937. Actual nested mono/stereo text captures still
  show stroke merging/texture despite eliminating the captured steady-symbol
  mixing. Thus this is a promising waveform candidate, not a full text fix.
  Single-packet energy above 14 kHz increases (large gray 0.000204 -> 0.000471
  fraction; other cases also increase); emission tradeoffs remain unresolved
  and no production filter changes are promoted.
- Mixing audit: data coefficients are gain-scaled, Hadamard-spread, assigned
  to I/Q M/S cells, mixed L/R, inverse-FFT synthesized and given cyclic prefixes.
  The body is shaped; separately shaped preamble/EOF and metadata are added;
  body/metadata levels are fitted. Folded live senders then overlay coded
  status tones afterward. Actual captured margins before/after status show
  violations of the intended 1.5-dB final body/framing margin: robust tinted
  1.500 -> 1.147 dB, stereo nested text 1.500 -> 0.959 dB, mono nested text
  1.500 -> 1.135 dB. No captured samples exceed full scale. Measured carrier
  mixing residual barely changes with the overlay on these stimuli; this
  establishes a final-mix margin defect, not status tones as the primary
  picture-blur cause. The existing packet `extra_tone_mixer` hook can include
  these tones in the actual final level fit. Eight paired live integrated-tone
  captures complete, zero gaps/exceptions: final margins restored to at least
  1.500 dB in all four cases. Large-gray RMS 4.017 -> 4.009 and robust tinted
  0.937 -> 0.943: fixing the margin does not materially fix picture error.
- Tail audit from actual live rank maps: aspect-fold pixel mode activates all
  96 tail slots with Y/Cb/Cr counts 0/34/62, and the same maps repeat for all
  seven metadata phases. There is no rotating coverage of the remaining base
  table entries. Nested mono-based text paths have zero active slots in the
  canonical stereo tail group region, but use 1,264 fixed fresh slots per mono
  leg; canonical tail coordinates are not equivalent to a picture's final
  symbols or proof of 96 wasted slots on a different mono wire. Code explicitly
  supplies fresh model means instead of a temporal tail prior for these paths.
  Tail allocation must be evaluated per profile, using actual active rank
  maps, rather than nominal base-table dimensions or phase count. Rotating
  old colour into moving frames is not assumed to be a correction.
  Evidence: `tmp/v7-wave-mix-live/` and `tmp/v7-wave-guard-live/`, including
  `REPORT.md`, actual input/output pictures, waveform stage arrays and rank maps.
- Eight final paired live captures hold the centred short filter and integrated
  tone fit fixed, then compensate its known occupied-carrier response during
  waveform generation. Large-gray actual Pixel viewer RMS 4.009 -> 1.787;
  robust tinted 0.943 -> 0.958. Zero gaps/exceptions, no captured full-scale
  exceedances, final body/framing margins at least 1.500 dB. Original and
  actual-viewer screenshots inspected: nested text still has substantial smear
  and background texture in both variants. This narrows the waveform defect
  without claiming full nested recovery. The diagnostic uses a set-up-time
  circular inverse and a compiled per-symbol matrix loop; its CPU cost has
  not been benchmarked and this is not a production implementation proposal.
  Compensation also increases single-packet energy above 14 kHz (large gray
  0.000472 -> 0.000554 fraction); a sharper emission design remains open.
  All 36 captures across these four rounds use actual live sender -> 96-kHz
  Pulse channels 24/25 -> receiver -> viewer. Temporary routes removed and
  defaults preserved as `loop` / `loop.monitor`. Evidence:
  `tmp/v7-wave-integrated-live/`, `tmp/v7-wave-compensated-live/`.

- Owner clarified the tape-band requirement: unwanted energy above 14 kHz
  is not itself a fault if the receiver does not need it and it does not
  damage wanted-band recovery. Do not interpret this as a mandatory brick-wall
  transmitter cutoff. Owner proposed gentle final-waveform low-pass treatment
  plus a separate stronger anti-alias stage near 16 kHz for lower sample rates.
  A linear filter is not automatically short-memory; the ordinary shaper is
  already linear/zero-phase, and its temporal reach remains the relevant issue.
  New diagnostics bypass body-only shaping, retain existing preamble/EOF
  shaping, integrate status in packet level fitting, and apply a stateful
  9-tap gentle FIR to the complete 96-kHz stream at the actual PortAudio write.
  A paired variant adds a 257-tap anti-alias FIR, samples at 32 kHz and
  reconstructs to 96 kHz before actual output. This tests lower-rate conversion
  inside the live sender, not a native 32-kHz audio-device stream. Initial
  attempt received frames but stopped at source index 19 before target 30
  (first-use compilation/startup consumed the short run); no target picture
  result is claimed for it. Preserved in `tmp/v7-final-filter-live/`.
  Longer paired rerun complete in `tmp/v7-final-filter-live-v2/`: eight actual
  live captures, zero input gaps/decoder exceptions, actual input RGB identical
  to each original, actual output/capture streams verified 96 kHz with 25
  channels and routed picture channels 24/25. Gentle final-stream filtering:
  large-gray Pixel viewer RMS 2.481, robust tinted 0.962. Adding sharp filtering,
  32-kHz sampling and reconstruction: large-gray 10.248, robust tinted 0.894.
  Large-gray fold residual is 0.062071 (below the 0.1 cutoff), with all detail
  retained, so this error is not the earlier wholesale guest-rejection case.
  This pair changes the rate-conversion stage as a whole; it does not isolate
  long-filter response from sampling/reconstruction and does not invalidate
  the owner's two-stage architecture. The present lower-rate implementation
  needs correction/isolation before promotion. Native nested text screenshots
  inspected: substantial smear/background texture remains with both variants.
  Final emitted stream energy above 16 kHz falls from 0.00015144 to
  5.7567e-9 fraction in large gray; other stimuli similarly suppress upper-band
  energy. This spectral success does not substitute for picture recovery.
  No final emitted samples exceed full scale (peaks about 0.81-0.82).
  Stream-state continuity across all writes and 32-kHz intermediate conversion
  are recorded in sender `final-filter.json`; `final-stream-*.npz` retain raw,
  gentle-filtered and emitted complete-stream blocks. Existing framing filters
  are retained, so this does not test wholly unshaped pulse framing. The report's
  per-packet body residual/margin columns precede final-stream filtering; the
  separate stream columns measure the actual emitted signal. Timing remained
  recoverable but no post-stream 1.5-dB margin claim is made from those columns.
  CPU-only timing on a captured live 81.667-ms block: compiled gentle FIR median
  0.227 ms; whole sharp 32-kHz stage plus gentle FIR 8.110 ms, five repetitions,
  excluding capture-file I/O and compilation. This is diagnostic cost evidence,
  not a standalone decode test (`tmp/v7-final-filter-cpu.json`). Temporary route
  removed; defaults remain `loop` / `loop.monitor`. Production unchanged.

- Owner clarified that 32-kHz compatibility need not match the high-rate
  control: its 10.248-code large-gray RMS is still substantially better than
  the ordinary-filter baseline near 30.20. Do not label that tradeoff alone
  a failure of the proposed architecture. Owner subsequently narrowed the
  active rate focus to 48/96 kHz and requested direct inspection of frequencies
  left when emission filters are bypassed. New live round compares body-only
  shaping bypass, body-plus-framing shaping bypass, and gentle final-stream
  treatment. It retains normal sample-rate reconstruction (48-kHz synthesis
  -> 96-kHz audio route), captures actual receiver audio and emitted writes,
  and checks actual received pictures alongside full-stream spectra. Energy
  above 14 kHz is recorded, not automatically declared a fault or assumed
  dispensable for edge-counted acquisition. No new 32-kHz tests in this round.
  Twelve paired actual live captures complete, zero input gaps/exceptions.
  Sender 96-kHz/25-channel stream verified; picture legs 24/25; actual receiver
  audio recorded from its selected PortAudio input callback, not reconstructed
  from coefficients. In large-gray emitted full-stream Welch spectra, energy
  above 14 kHz is 0.20394% with body shaping bypassed and framing shaping
  retained, 2.47342% with both bypassed, and 0.04047% with gentle final treatment.
  Corresponding actual Pixel viewer errors are 1.819, 1.910, 3.137 codes RMS;
  robust tinted 0.996, 0.951, 0.958. Received spectra closely follow emitted
  spectra. Framing-shaper bypass adds prominent periodic upper-band bursts in
  the actual received spectrogram; toggling framing accounts for much of the
  additional upper-band remainder, although normalized band-energy fractions
  are not an exact source decomposition. Received images inspected: bypass
  cases do not show a consequential grayscale/RGB control degradation from
  this additional upper-band energy on the software route. All nested text
  variants still show stroke merging and background texture. Full stream
  spectra do not establish whether upper-band energy is dispensable after a
  real tape response, nor prove acquisition through a 14-kHz receive filter.
  This round supports assessing upper-band remainder by live recovery instead
  of automatically treating it as a transmitter fault. Gentle-filter gray
  error differs from the prior 2.481-code capture; report the recorded case,
  not a claim of identical repeated outcomes. Normal 48-to-96-kHz sample-rate
  reconstruction is retained even in the fully emission-unshaped control.
  Evidence: `tmp/v7-unfiltered-spectrum-live/FREQUENCIES.md`,
  `frequency-measurements.json`, emitted/received spectrum plots, received
  spectrogram, actual original/viewer comparison sheets and raw stream audio.
  Temporary route removed; defaults remain `loop` / `loop.monitor`.

- Owner asked whether other filtering is discarding useful information.
  Code audit (not a new end-to-end attribution): nested decoder
  `tools/v7_sk_fold.py::slot_noise` imposes `max(relative, .5)` times the
  design-noise profile, even with lower measured signature noise. Its posterior
  decoder then shrinks plain hosts (`value/(1+noise^2)`) and averages/fades
  folded guests. These steps remain active with `NESTED_FOLD_SMOOTH=0`.
  This is the highest-priority additional clean-link attenuation candidate.
  Initial stereo live baseline trace: floor .5 dominates all 232,560 observed
  slot decisions over 228 calls; measured relative noise ranges 0..0.041682.
  Thus this is active on the actual clean live route, not merely dormant code.
  The floor-zero run received packets but missed target source index 30, so
  its matched screenshot was not captured; no visual benefit is claimed from
  that incomplete pair. Evidence preserved in `tmp/v7-nested-noise-floor-live/`.
  Receiver-only matched live text comparisons at floor .5/0 complete in
  `tmp/v7-nested-noise-floor-live-v2/`: four captures, zero input gaps or decoder
  exceptions, actual input RGB identical, 96-kHz Pulse channels 24/25. Floor
  .5 dominates 234,600/234,600 stereo slot observations and 117,068/117,068
  mono observations. Removing only that floor retains measured signature noise
  and equalizer uncertainty. Actual viewer pictures inspected: only small
  changes, with substantial text smear/texture still present. Matched viewport
  difference RMS is 0.559 RGB codes stereo and 1.318 mono; these measure change
  between screenshots, not error against the original or proof of improvement.
  Therefore the floor is demonstrably active but is not established as a major
  cause of the recorded smear, and a production removal is not justified by
  this round. Source pre-shrink/projection/clipping and posterior reconstruction
  beyond this floor remain open. Temporary routes removed, defaults preserved.
  Other audited loss points: RGB block pre-shrink and 2:1 spatial decimation
  (`v7_source_dct._direct_planes`), intended DCT rank omission, clipping the
  source grid to [-1,1] (`_store_values`), compander range clipping and
  signature-noise guest rejection (`folding._decode_companded`), ordinary
  confidence gating (`v7.decode_frame`) and optional display reconstruction.
  Spatial decimation's passband droop is explicitly compensated by the source
  projection, so do not call it unnecessary or already cleared without live
  controls. Folded decode hooks capture equalizer outputs before the ordinary
  confidence gate, while plain/fallback coefficients can still use gated
  values: a blind global gate bypass is not a justified nested fix. Current
  source sharpen/clarity/aggregation/band-profile defaults are off; spatial
  nested smoothing defaults to zero. Recent live controls also explicitly
  disable edge/chroma display reconstruction. Those inactive options do not
  explain the recorded controlled-case smear. No production edits in this
  audit round.

- Owner corrected presentation: original vs received is incomplete without a
  compressed-image reference. New equal-size mono/stereo sheets show original
  RGB, actual retained sender source-grid values (rendered with the same DCT
  viewport reconstruction), noiseless codec reference, and the two actual live
  outputs. The codec reference decodes the actual retained sender packet-30
  packed channel coefficient vectors using matching model/table layouts,
  unity confidence and zero observed noise, with artificial design-noise floor
  removed. It includes codec rank omission/folding, not just a resized original.
  It is explicitly a LOCAL REFERENCE requested for presentation, not an actual
  live capture, validation run, or proof excluding conversion/memory/audio.
  Saved model means/gains/rank maps are checked against the reference model.
  Spatial rendering is shared by the source/codec reference panels; therefore
  any visible ringing cannot be assigned solely to the sender from these panels.
  Evidence: `tmp/v7_text_stage_reference.py` and
  `tmp/v7-nested-noise-floor-live-v2/fair-stages-{stereo-nested,aspect-mono-nested}.png`.
- Owner observed texture far into blank white regions and suggested HPF-like
  ringing. Appearance alone does not distinguish high-pass loss of broad
  structure from sharp low-pass/rank-truncation ringing or coefficient errors.
  Initial active V7 code search has not found an explicitly named HPF stage;
  this does not clear implicit low-mode attenuation, centering/scaling, or
  reconstruction. Next trace should account for DC and low spatial modes at
  source-grid, packed codec and actual live receiver stages. Audio carrier
  frequency is not picture spatial frequency: Hadamard spreading/rank mapping
  prevents interpreting an audio low-frequency cutoff as a simple image HPF.
  No HPF cause or complete attribution promoted from these observations.

- Owner narrowed the correction target to the pre-fold source. Direct views
  of actual retained sender grid samples (nearest-neighbour presentation,
  no DCT enlargement) confirm faint white-space ripples already in the source
  grid; DCT viewport reconstruction makes them more visible. Source-only live
  candidate replaces direct spectral source projection with compiled exact
  positive-weight local area integration from the actual RGB frame to the
  same Y/Cb/Cr grids. No folding/table/waveform/viewer changes in that pair.
  Four actual live captures complete (mono/stereo text), zero gaps/exceptions,
  identical source RGB, 100x120 luma and 40x48 chroma grids, 96-kHz Pulse
  channels 24/25. In the known-white source region starting four grid rows
  below the final glyph, normal-source luma RMS 0.446501 codes and maximum
  darkening 4.701012; area source zero within numerical precision in both
  profiles. This is a measurement of the ACTUAL source grid, not a standalone
  transform identity claim. Actual live viewer outputs inspected: broad
  folding/reconstruction texture and text merging remain; removal of this
  pre-fold bleed is not a complete nested-picture correction. Area integration
  also changes the fine-stroke rendering; no claim of equal resolved detail
  across source classes from this one chart.
  CPU-only warmed timing on the actual 768x1024 RGB source, seven repetitions:
  normal direct projection (preshrink 4.48) 3.587 ms median; compiled area
  prototype 8.441 ms. The prototype is slower, not a production performance
  improvement; optimization and other-source/color checks are still required
  before promotion. Diagnostic source override computes the ordinary source
  values before replacing them, so these isolated conversion timings are not
  the diagnostic sender's total cost. Evidence: `tmp/v7-prefold-area-live/`
  `SOURCE_STAGE.md`, `source-stage-measurements.json`, `source-cpu.json`,
  native sender-grid PNGs, source/DCT-display comparison sheets and actual
  live viewer outputs. Temporary route removed, defaults preserved, production
  source conversion unchanged.

- Owner requested actual live display comparison after observing that DCT
  reconstruction itself filters. Six matched mono/stereo runs complete
  with the same local-area source and codec/waveform, comparing native-grid
  nearest display, local bilinear interpolation, and DCT viewport enlargement.
  Edge/chroma reconstruction remains off. Native nearest uses the existing
  8-bit RGB path (local bilinear chroma upsampling); bilinear/DCT use float
  planes. Report actual decoded-array variation across runs and visible blank
  regions rather than assigning every display difference to spectral ringing.
  Original, actual sender grid and clearly labeled local noiseless codec
  reference accompany actual live screenshots. Target source-index-30 decoded
  arrays are BIT-IDENTICAL across all three viewer cases within each profile;
  source grids are identical across all six. Chosen folding level is fixed
  within each profile (stereo 2, mono 3). Thus the target image differences are
  display-path differences, not differing decoded data. Six target captures,
  zero decoder exceptions; one startup input-gap reacquisition (six dropped
  input blocks) in stereo bilinear, before the captured target. Do not report
  this as a globally gap-free round.
  Known-white distant region: actual received luma-sample RMS deviation from
  white 10.8269 codes stereo, 11.0345 mono, identical across display modes.
  Actual viewer RGB white-deviation RMS nearest/bilinear/DCT: stereo
  8.1536/7.1130/7.9239; mono 8.1406/7.3331/7.8988. Maximum visible darkening:
  stereo 38/37/44 codes, mono 39/37/39. Bilinear reduces visible contrast;
  DCT redistributes/interpolates it. Nearest with DCT enlargement OFF still
  displays extensive blank-field disturbance, so viewport DCT enlargement is
  not its sole or necessary source in this case. Underlying received-grid
  reconstruction already has errors; disabling display enlargement does not
  remove codec rank/fold reconstruction. Do not treat lower blank RMS from
  interpolation as recovered information or an automatic sharpness win.
  Actual full-picture and blank-region screenshots inspected. Evidence:
  `tmp/v7-live-reconstruction-compare/DISPLAY_COMPARISON.md`,
  `display-measurements.json`, `comparison-{stereo-nested,aspect-mono-nested}.png`
  and actual blank-region crops. Temporary route removed; defaults preserved.
  Production defaults unchanged.

- Owner accepted the next matched live luma rank-selection-only control.
  Diagnostic retains the local-area source, grid, actual host ranks and
  normalization/level/signature/waveform; sends host values linearly instead
  of staircase/guest packing, and places them linearly at the receiver without
  posterior shrink. Stereo preserves its existing base +/- detail mixing.
  Added folded guests are omitted, so the control carries fewer luma
  coefficients; chroma allocation is unchanged. This is an isolation control,
  not an equal-detail replacement or a promoted default.
  First four-capture round preserved in `tmp/v7-luma-rank-control-live/` but
  not accepted as rank-only: code inspection found stock
  `slice_wire.SliceWire.half -> _unfold` still processes some luma observations
  before nested decoding. Corrected rank-only receiver bypasses that stock
  luma unfolding too. The baseline retains its complete existing pipeline;
  the relative contribution of stock versus nested unfolding is not separately
  established by this combined folding-stack control. Corrected four-case
  round complete in `tmp/v7-luma-rank-control-live-v2/`, zero gaps/exceptions.
  Actual received distant-white luma RMS folded -> rank-only: stereo
  10.8269 -> 2.0675, mono 11.0345 -> 1.8935; actual viewer RGB blank RMS
  stereo 7.9239 -> 1.6915, mono 7.8854 -> 1.6970. All originals/sender grids,
  local packed-codec references and actual live pictures inspected. Rank-only
  pictures are substantially blurrier because added guests are omitted;
  cleaner white alone does not make this an acceptable final fix. Chosen
  levels remain stereo 2 / mono 3. This establishes a large bleed contribution
  from the folding/reconstruction stack in this live text case, without
  separating its constituent operations or validating other source classes.
  All arithmetic in the
  experimental encode/place routines is compiled; local compression references
  remain explicitly distinct from actual live viewer evidence.
- Owner set today's task: solve the bleed and report every step. Next staged
  live round retains folded payload/detail, traces and separately bypasses
  stereo stock unfolding, then lowers the source-unit staircase amplitude
  through existing signalled ladder level 0. Source area conversion, allocation,
  tables, viewer and waveform remain fixed. Six captures complete, zero
  gaps/exceptions, in `tmp/v7-bleed-fold-correction-live/`. Stock-unfold trace
  was never invoked in these experimental profiles: the apparent extra stage
  is inactive here. Bypass changes neither stereo nor mono output. This rules
  out that stage for this case; the initial code-level suspicion was not a
  demonstrated active defect. Lower ladder level 0 retains the folded layout
  and improves actual received blank luma RMS: stereo 10.8269 -> 7.0527,
  mono 11.0345 -> 6.6202. Actual viewer blank RGB RMS stereo 7.9239 -> 5.2031,
  mono 7.8854 -> 4.9358. Full original/source/codec-reference/live sheets
  inspected: bleed remains visible. These are partial improvements, not a
  completed fix or proof that all guest detail remains accurate. Next actual
  live round tests levels -1/-3 and records actual sender compander inputs
  to detect range clipping (`tmp/v7-bleed-fine-level-live/`). Four captures
  complete: stereo blank luma RMS 5.4085/-1 and 4.3802/-3; mono
  6.2436/-1 and 6.6531/-3. No guest input exceeds the actual +/-16 limit.
  A lower level alone does not solve this case.
- Step 7, `tmp/v7-bleed-bounded-solve-live/`: six actual live captures,
  same level -1/source/guests/waveform, comparing existing compiled bounded
  coefficient reconstruction at 0/16/64 iterations. Zero gaps/exceptions.
  Received blank luma RMS stereo 5.4085/1.2131/0.8668, mono
  6.2436/2.9422/1.8321. Viewer RGB blank RMS stereo
  4.0635/1.4674/1.0750, mono 4.9005/2.3757/2.7971. Solver fills omitted
  coefficients, holds guests fixed, and moves hosts within estimated room.
  Actual pictures inspected: substantial distant-white cleanup with retained
  folded payload, but visible residual texture near text and worse mono
  display darkening at 64 despite cleaner received samples. No promotion.
  Step 8 tests 256 iterations and nearest versus DCT display on the same
  actual live path (`tmp/v7-bleed-solve-display-live/`). First two stereo
  nearest captures succeeded, but stereo 256/DCT skipped target packet 30
  (receiver source indices jump 29 -> 31) and the round stopped. Preserve
  this failed matched round; no claim of a completed six-case comparison.
  Receiver decoded about 8 packets/s against incoming 12.245/s in that run;
  256 iterations with DCT display is not accepted as a realtime correction.
  Step 9 returns to 64, adds actual receiver clean-step timing and checks
  every finite coefficient bound and every fixed guest, and compares nearest
  versus DCT (`tmp/v7-bleed-solve64-verified-live/`). Six captures complete,
  zero gaps/exceptions. Fixed guests change exactly zero; maximum finite
  bound excess <4e-16. Actual receiver clean-step median cost stereo
  25.60/25.61 ms, mono 26.08/26.56 ms. Received target-30 blank luma RMS
  matches step 7: stereo 0.8668, mono 1.8321 at 64 iterations.
  Screenshot audit found the two-swap capture can occur after publication
  of a later decoded frame. Prior screenshots are actual live viewer output,
  but exact target-30 correspondence is not guaranteed; packet-array metrics
  remain valid. In particular the differing mono DCT screenshot blank RMS
  between runs must not establish a target-30 display effect. Next captures
  pin the actual received target in the live viewer while decoding continues.
  Step 10: actual coloured-text source, baseline vs 64, stereo/mono, pinned
  viewer target (`tmp/v7-bleed-colour-verified-live/`). Four captures complete,
  zero gaps/exceptions. Received blank luma RMS stereo 4.6518 -> 0.7901,
  mono 4.5931 -> 1.3543. Exact-target viewer RGB blank RMS stereo
  3.7687 -> 1.7418, mono 3.4897 -> 1.4379; maximum darkening stereo
  22 -> 10, mono 20 -> 8. Actual source coloured RGB, captured sender RGB
  grids, labelled local codec references and actual viewer outputs retained.
  Actual pictures show remaining near-stroke colour halos and washed-out
  saturation; luma-only cleanup does not establish a colour-bleed fix.
  Step 11 fills omitted chroma coefficients with the same compiled bounded
  solver, holding every received chroma rank exact (no movement or RGB
  display smoothing). Stereo uses actual ready.base chroma maps; mono uses
  stock.kept chroma indices with the enlarged luma offset accounted for.
  Live colour baseline vs luma+chroma candidate in
  `tmp/v7-bleed-chroma-verified-live/`: four targets captured, zero decoder
  exceptions, one startup stereo-candidate input gap. Every received chroma
  rank remains exact, no finite bound violations; median chroma solver cost
  2.58/2.66 ms per plane. Stereo viewer blank RGB RMS 1.7418 -> 1.3642,
  mono 1.4379 -> 1.4440. Whole-grid Cb/Cr errors stereo
  5.9195/9.9998 -> 5.9578/9.8233, mono 6.1583/9.3692 -> 6.1572/9.3682.
  Actual pictures inspected: no material colour/stroke restoration; do not
  promote this candidate on blank RGB alone. Luma unchanged as expected.
  Step 12 tests matched staircase widths x0.5/x0.25 against x1 while
  retaining level -1, source, ranks, guest range, luma reconstruction and
  waveform. Only one-time step arrays change, at both ends; per-frame code
  remains compiled. `tmp/v7-bleed-stair-step-live/`: six targets,
  zero gaps/exceptions, no guest clipping. Step x1/x0.5/x0.25 blank luma
  RMS stereo 0.7901/0.9113/1.0588, mono 1.3543/1.6261/1.5354. Mono
  full luma error 18.2696/18.4350/20.2675; smaller steps do not fix this
  case and x0.25 harms stroke fidelity. Retain original width.
  Attribution from actual held-source sender coefficients vs last live
  receiver clean-step traces (`tmp/v7-bleed-colour-verified-live/COEFFICIENT_ATTRIBUTION.md`):
  omitted-rank contribution dominates remaining whole-picture luma error,
  stereo 17.3344 -> 15.1292, mono 20.2828 -> 18.0494 equivalent codes RMS.
  Folded-guest contribution stereo 0.7895, mono 1.9950, unchanged by the
  solver; these contributions combine in quadrature. Host error can increase
  under the bounded TV solution even when total/source-grid error decreases.
  This does not retrospectively clear any stage universally, or turn local
  coefficient evaluation into another live validation run.
  Step 13 noise acceptance: actual RGB noise patch on white, four target
  captures in `tmp/v7-bleed-noise-verified-live/`. Rejected as acceptance
  because diagnostic `constraints` received `room=None` on stereo single-leg
  packets, raising 21/18 probe exceptions in baseline/candidate. Fixed probe
  preserves the codec's existing no-room return, and does not run checks on
  absent bounds. Repeat in `tmp/v7-bleed-noise-verified-live-v2/`: four
  targets, zero gaps/exceptions, pinned viewer. Blank luma RMS stereo
  1.9639 -> 0.3557, mono 1.5711 -> 0.6277; full luma RMS stereo
  3.1886 -> 1.8056, mono 3.3700 -> 2.4233. However actual noise-patch
  source-matched detail gain drops stereo 0.1488 -> 0.0856 and mono
  0.0981 -> 0.0555; received std stereo 2.2322 -> 0.6243 and mono
  1.9834 -> 1.0767 (source 2.3789). Lower error/cleaner blank alone is
  insufficient: this loses appreciable source-matched texture. Do not
  accept the full-room solver as a general fidelity-preserving bleed fix.
  Step 14 holds every finite-room received rank exactly and fills only
  omitted coefficients; compiled room construction, no change to wire
  payload/source/viewer. Actual noise control in
  `tmp/v7-bleed-noise-fillonly-live/`: four targets, zero gaps/exceptions.
  Blank luma RMS stereo 1.9639 -> 1.7000, mono 1.5711 -> 1.3360.
  Noise-patch source-matched gain stereo 0.1488 -> 0.1455, mono
  0.0981 -> 0.0846; thus preserves substantially more matched texture than
  full-room cleanup but removes less bleed. Every finite-room rank is fixed.
  This is a useful control, not a completed fix. Step 15 freezes only plain
  (continuous, not staircase) hosts and their stereo riding detail, retains
  guest fixation, and allows the quantized hosts to move within existing room.
  Actual noise case in `tmp/v7-bleed-noise-plainfixed-live/`: four targets,
  zero gaps/exceptions. Blank luma RMS stereo 1.9639 -> 0.3589, mono
  1.5711 -> 0.6296; source-matched noise gain stereo 0.1488 -> 0.1362
  (about 8% reduction), mono 0.0981 -> 0.0561 (about 43%). Plain fixation
  improves the stereo texture tradeoff but does not fix mono texture loss.
  Step 16 broadens to the repository face photograph (actual left panel of
  `images_sbs/face/00_C_BG_faceSource_960/benFaceSource0000.jpg`, cropped
  720x960 without resizing, full repository source retained for audit).
  First run `tmp/v7-bleed-repository-verified-live/` failed before target 30:
  repeated sender ALSA underruns; receiver timing reacquisition and SVD
  fitting exceptions. No usable target comparison. Diagnostic source hook
  was rewriting the high-entropy RGB PNG every frame; changed it to retain
  artifacts only when actual pixels or converted values change, with lower
  PNG compression and normal-conversion/area/total-hook timing. This is a
  harness-overhead hypothesis, not an established cause of the failed run.
  Repeat `tmp/v7-bleed-repository-verified-live-v2/`: six targets, zero
  gaps/exceptions. Typical source-hook total 13.5-14.8 ms, normal projection
  4.4-4.9 ms, area+normal conversion 11.6-12.7 ms; actual image I/O is now
  skipped for unchanged input. This successful repeat supports the overhead
  hypothesis but does not independently isolate every startup scheduling cost.
  Full luma error baseline/full-room/plain-fixed TV: stereo
  8.9919/9.1780/9.1475, mono 10.4007/9.0699/9.0702. Actual pictures show
  unacceptable piecewise-flat skin/hair even where RMS improves. Reject these
  TV candidates as general natural-image fidelity corrections. Equal-size
  compact inline sheets include original RGB, actual pre-fold RGB grid,
  explicitly local baseline compression reference and actual target-30 outputs.
  Owner requested results inline as each test finishes; subsequent reports
  include compact images, measurements and capture failures directly.
  Step 17: experimental compiled Hessian-variation reconstruction in
  `tools/v7_sk_fold.py` (`curvature_gradient`, `curvature_within_room`),
  preserving affine gradients, with conservative edge/64 step and exact plain
  hosts/guests. This targets TV's piecewise-constant patching without modifying
  the wire/source/display. Three new mathematical checks verify boundary
  directional derivatives, affine nullspace and fixed/finite bounds; combined
  focused nested/grid/curvature suite 34/34 passes. These checks are not live
  picture acceptance. First live baseline missed target after an input-gap
  reacquisition dropped 468 blocks. New shared-kernel source invalidated Numba
  caches; startup compilation is a plausible contributor. Warmed the kernels
  before retry. `tmp/v7-bleed-curvature-repository-live-v2/`: four target
  captures, zero gaps/exceptions, exact-target viewer pin. Luma source-grid
  RMS baseline -> curvature stereo 8.9919 -> 9.8599, mono
  10.4007 -> 9.9450. Actual inline source/reference/live sheets inspected:
  less patching than TV but visibly softer detail; no acceptance from mono
  RMS alone, and stereo RMS worsens. Chroma unchanged. This is not yet a
  demonstrated bleed correction. Next live coloured-text white-space and
  stroke check (step 18): `tmp/v7-bleed-curvature-colour-live/`, four
  successful target captures, zero gaps/exceptions, originals/source RGB/
  local compressed references/actual target-30 viewer sheets shown inline.
  Blank received luma RMS stereo 4.6518 -> 1.5303, mono 4.5931 -> 2.0724;
  actual viewer RGB blank RMS stereo 3.7687 -> 1.9833, mono
  3.4897 -> 1.8104. Full luma source-grid error stereo 17.9766 -> 16.6226,
  mono 20.4420 -> 18.9047. Residual near-stroke disturbance and weak small
  text remain. This is partial cleanup, not acceptance as a general fix.
  Step 19 actual RGB noise comparison in `tmp/v7-bleed-curvature-noise-live/`,
  four targets, zero gaps/exceptions, full equal-size inline sheets. Blank
  luma RMS stereo 1.9639 -> 0.7286, mono 1.5711 -> 0.8152. Source-matched
  patch gain stereo 0.1488 -> 0.1401 (about 6% reduction), mono
  0.0981 -> 0.0794 (about 19%). Full luma RMS stereo 3.1886 -> 2.1518,
  mono 3.3700 -> 2.8402. Improvement over TV's texture tradeoff does not
  establish a general preservation/bleed fix. Step 20 revisits floor 0.5 vs
  measured-noise-only at the finer level -1 and on actual RGB noise: first
  with solve off, then with plain-fixed curvature. Earlier floor-zero text
  evidence at coarse levels did not solve smear and is not withdrawn; this
  checks a new setting/source interaction. Actual live round in
  `tmp/v7-bleed-fine-noisefloor-live/`: six targets, zero gaps/exceptions,
  no guest clipping, equal-size inline results shown. Removing the floor
  alone barely changes blank luma RMS stereo 1.9639 -> 1.9667, mono
  1.5711 -> 1.5823. Floor-zero + curvature gives blank RMS stereo 0.6278,
  mono 0.7306, but source-matched noise gain still falls relative to floor-zero
  no-solve: stereo 0.1532 -> 0.1448 (about 5%), mono 0.1033 -> 0.0840
  (about 19%). Artificial floor is not the principal cause of this bleed.
  Owner requested GPT-6 Luna agents for coding, with active supervision and
  bounded tasks to avoid wasted token use. Next experiment delegates only
  a localized 10x10 block-luma prototype; main agent reviews it and owns
  live audio validation. This changes basis, allocation and normalization,
  requires both ends to match, and is not a one-variable causality control.
  All tile DCs must be continuous hosts; mono allocation cost must be reported.
  No source-image-dependent fitting or production-default promotion.
- Step 21, supervised Luna coding: initial prototype rejected for unreliable
  DC-to-plain-slot mapping, scale=1 instead of .8, stale sent mask and checks
  against stock rather than active enlarged tables. Corrected prototype
  `tmp/v7_block_luma_probe.py` reviewed; active-table setup checks confirm all
  120 tile DCs continuous, disjoint/in-range allocations, exact masks,
  orthonormal block transforms and compiled roundtrip. Mono guests 972 -> 916,
  cost 56; stereo guest count unchanged. Generic normalization and inherited
  activity priors are experimental, not fitted to these pictures. These
  mathematical checks are not live validation. Actual matched global vs block
  luma, no reconstruction smoothing, in `tmp/v7-bleed-block-luma-live/`:
  global baseline target succeeded; block sender failed in warm-up because
  `NestedSliceWire.fold` requires the old global host-position map. No block
  picture comparison succeeded. Luna is implementing an experiment-scoped
  wire-slot identity adapter while keeping stock guards for ordinary tables;
  mathematical allocation checks alone did not establish codec startup.
  Scoped adapter corrected and reviewed, wire identity validation cached at
  setup. Repeat `tmp/v7-bleed-block-luma-live-v2/`: four exact-target captures,
  one input gap, zero decoder exceptions, zero guest clipping. Distant-white
  luma RMS global -> block stereo 5.4085 -> .0616, mono 6.2436 -> .0736;
  stroke RMS worsens stereo 52.1185 -> 59.1174, mono 61.6591 -> 67.4075.
  Whole-grid RMS worsens 25.5371 -> 28.3829 and 29.2576 -> 30.9284.
  Equal-size actual-source/grid/local-reference/live sheets shown inline.
  Strong spatial containment does not establish fidelity acceptance.
  Retained live coefficient attribution (last trace, not necessarily packet30)
  in BLOCK_ERROR_ATTRIBUTION.md: omitted-rank contribution global -> block
  stereo 24.9344 -> 26.7884, mono 29.1212 -> 30.5278; quantized-host error
  stereo 1.8103 -> 5.4092, mono 2.1324 -> 4.7504, riding-detail stereo
  5.1037 -> 7.6293. Supervisor corrected report's accidental scale1 fallback
  to actual grid scale.8 and required numerical quadrature assertion.
  These whole-plane contributions do not isolate stroke-region causality.
  Step 22 tests 20x20 blocks: 30 tile means fit stock mono plain-host budget,
  avoiding the 56-guest loss of 10x10. Luna coding remains bounded and reviewed;
  no image-dependent fitting. Reviewed 20x20 setup checks: all30 tileDCs
  continuous, mono972/stereo840 guests retained, allocation masks and compiled
  roundtrip checked. Actual live comparison running in
  `tmp/v7-bleed-block20-luma-live/`: four successful exact-target captures,
  zero gaps/exceptions/clipping. Blank luma global -> block20 stereo
  5.4085 -> 2.9450, mono 6.2436 -> 1.9619. Dark-stroke error worsens
  52.1185 -> 56.7580, 61.6591 -> 66.9638; whole-picture error
  25.5371 -> 27.6739, 29.2576 -> 30.7504. Actual inline sheets inspected;
  full guest payload does not rescue the letter distortion. Not accepted.
  Step 23: block10 no-solve vs64-pass omitted-only TV vs omitted-only
  curvature, every received coefficient fixed. Uses existing experimental
  hooks, no new solver coding. This tests filling missing local detail rather
  than smoothing transmitted detail. Actual live round in
  `tmp/v7-bleed-block10-fill-live/`: six targets, zero gaps/exceptions/guest
  clipping. Fixed-coefficient change and finite-bound excess exactly0 across
  recorded calls. Dark-stroke error no-fill/TV/curvature: stereo
  59.1174/57.9381/57.0130, mono67.4075/64.8019/65.1116, still worse than
  global baseline52.1185/61.6591. Blank luma stereo .0616/.1811/.1993,
  mono .0736/.1924/.2514. Median solver cost TV26.08/26.72ms,
  curvature31.25/31.94ms stereo/mono. Actual inline sheets retain distorted
  small letters. No acceptance. Step24 tests block10 level-3 vs block10-1
  and global-1, no filling, to isolate finer folding's effect on elevated
  block quantized-host error. Actual live round
  `tmp/v7-bleed-block10-level-live/`: six targets, zero gaps/exceptions/guest
  clipping. Dark-stroke global-1/block-1/block-3 stereo
  52.1185/59.1174/57.4839, mono61.6591/67.4075/67.3626. Block-3 blank
  luma .0361/.0583 stereo/mono. Last actual retained trace quantized-host
  error block-1 -> -3 stereo5.4092 -> 2.582, mono4.7504 -> 2.187;
  stereo riding-detail7.6293 -> 4.295, omitted-rank contributions unchanged.
  Finer folding improves coefficient recovery but fails to restore lettering.
  Actual equal-size inline sheets inspected, no acceptance.
  Step25 delegates a bounded generalized local Haar basis option, identical
  block10 allocation/normalization/payload. Edge-oriented multiresolution
  representation tests omission loss with a different localized basis.
  Reviewed setup checks pass for Haar10 and DCT10, including sender/receiver
  construction and orthonormal compiled roundtrip; no source-specific fitting.
  Actual live global-1 vs DCT10-3 vs Haar10-3 runs in
  `tmp/v7-bleed-haar10-live/`: six captures, zero gaps/exceptions/clipping.
  Dark-stroke global/DCT10/Haar10 stereo52.1185/57.4839/74.7981,
  mono61.6591/67.3626/80.5318. Haar blank luma .0372/.0542, but whole
  luma32.3422/34.1808 and severe block-shaped lettering damage. Rejected.
  Last trace omitted-rank Haar contribution32.065/34.090 vs DCT10
  26.788/30.528, dominates loss. Actual inline sheets inspected.
  Both local bases use finer level-3,
  no reconstruction filling/smoothing, matched settings at both ends.
  Step26 returns to global basis with a receiver-derived white-region
  equality objective on omitted ranks only, finite-room ranks fixed exactly.
  Neighborhood thresholds and coverage guard use received pixels only, no
  source information. This is explicitly a white-background prior; coefficient
  projection can still influence textured regions even when they are excluded
  from the objective. Bounded Luna coding/setup checks pending, then actual
  text/noise/photograph live controls required for acceptance.
  Owner steering: return to theory if experiments fail. No live white-region
  round has started. Corrected white-region numerical sanity is not picture
  acceptance; experiment selection now follows the analysis below.

#### Theory check after steps 21-25: omission, support and identifiability

Let x be normalized source-grid luma, T an orthonormal transform, S the
selection of carried coefficients, and c the decoded coefficients. Ignoring
fold/recovery error temporarily, zero-fill reconstruction is
`x_hat = T^T S^T S T x`. The omitted error is the complementary projection,
not evidence of an audio high-pass filter. A sparse global DCT selection has
a spatially global, oscillatory reconstruction kernel. The actual selection
has holes and need not equal an ordinary low-pass filter. Thus spatially
distant disturbance is possible even with perfectly recovered carried data.

For the active 120x100 luma grid, N=12000. Global stereo carries 2880 distinct
luma positions (600 plain +420 quantized +1020 riding detail +840 guests),
leaving9120 unobserved. Global mono carries2008 (64 plain +972 quantized
+972 guests), leaving9992 unobserved. These are coefficient-position counts,
not independent noiseless wire degrees of freedom: folding and stereo riding
still have recovery/precision costs. Enlarging the nominal grid does not add
observations when allocation/payload stays fixed.

In the step25 retained live global traces, omitted-rank energy contributes
24.9344 of25.5573 stereo total RMS, and29.1212 of29.378 mono: approximately
95%/98% of squared error. These traces are not necessarily packet30. Finer
folding can reduce the remaining carried-coefficient error but cannot recover
the absent ranks without new information or a source prior.

Block-diagonal transforms confine omission error to each block. With each
tile DC continuously carried, a truly uniform white tile can be reconstructed
without global leakage. This explains the near-zero distant luma error in
the block trials, while remaining display enlargement/chroma/recovery can
leave visible residuals. It does not imply edge fidelity: arbitrary tile
boundaries and uniform per-tile mode allocation can require more coefficients
for the same letter. Measured block/Haar omitted energy increases support
that loss, without proving a universal ranking for all sources.

TV and curvature choose a solution from an underdetermined coefficient set.
TV favours sparse gradients; curvature favours sparse changes of gradient.
Neither supplies missing random texture, and lower overall RMS can coexist
with worse source-matched texture. A reconstruction that fixes all received
coefficients still has many possible images; the prior determines the rest.

White-region filling adds an explicit, testable prior rather than smoothing
all pixels. With U the insertion of omitted coefficients, A=T^T, W a
receiver-derived white mask, solve `min_z ||W(A(c+Uz)-1)||^2`, preserving c on
all carried positions. In coefficient-scaled code the white target is .8.
The subproblem is linear least squares for a frozen mask, so it admits a
clear residual and conditioning analysis. White-mask identification is the
nonlinear/uncertain step: bright texture and photographic highlights cannot
be assumed blank merely because their received values are high.

Exact DC preservation imposes zero mean on an omitted-rank correction.
Brightening a large white region must therefore be offset elsewhere. That
can restore dark strokes, but can also distort texture or exaggerate errors
if the mask/received DC is wrong. Excluding a region from the objective does
not exclude it from the global coefficient correction. A minimum-energy or
regularized omitted solution and its correction energy must be considered;
white residual alone cannot establish fidelity.

Theory-driven decision: keep local-basis candidates rejected, do not run
another smoothing sweep, and evaluate white filling only as a white-background
prior with held-coefficient, correction-energy, stroke, texture and natural-
image controls. If those fail, further general improvement must address
source coding/allocation or observation budget, rather than claiming a
  decoder can uniquely reconstruct arbitrary omitted detail. No information-
  theoretic impossibility at the complete modem's capacity is established by
  these position counts; adaptive coding could exploit structured sources,
  but requires explicit rate/metadata/robustness accounting.

#### Owner-directed folding rewrite: matched serpentine encoder and decoder

Owner corrected the diagnostic scope: no white filling was requested; identify
artifact causes. White-region candidate was not run live. Subsequent online
check of rectangular AJSCC (Zhao/Sadhu/Pompili, arXiv2001.00131 III-A and
Zhao et al., arXiv1907.01442 II-III) confirms line-coordinate quantization is
intentional and alternating line direction is part of rectangular traversal.
Our old guarded same-direction mapping is not identical to that traversal.
The old scalar decoder estimates host coefficients from a Laplacian prior;
this can bias estimates when the source distribution differs, but no complete
arithmetic mismatch or sole cause of bleed was proven by the literature check.
Owner explicitly requested rewriting both encoder AND decoder.

Compiled new kernels appended to tools/v7_sk_fold.py: serpentine_encode_frame,
serpentine_decode_frame, serpentine_stair_values, serpentine_place_pair.
For host a, guest b and offset o: q=round((a-o)/step), parity=(-1)^q,
symbol=scale*(o+step*(q+.5*parity*C(b))). Decode q from the scaled symbol,
host=o+q*step, guest=C^-1(parity*2*(symbol/scale-o-q*step)/step).
Both ends clamp only the compander endpoints as specified; the encoder uses
1e-12 inward clearance to disambiguate finite-precision endpoints. No legacy
alpha guard, Laplacian host centroid or posterior guest-density averaging.
Plain slots decode their scaled reading directly. Full stereo uses algebraic
base/detail recovery, not the old covariance/quantization shrink. One leg
retains stereo interpretation; a mono sum does not invent folded guests.
Host within-cell precision is still lost; this is not lossless dimension
compression or a proof of better noisy-channel behaviour.

Luna implemented bounded kernels and adapter; supervisor rejected an adapter
that treated the output path as a module, required correction and actual-table
codec construction checks. Matched adapter tmp/v7_serpentine_probe.py now
initializes both active mono/slices sender+receiver codecs with metadata.
It retains frozen step/scale/normalization/allocation for first comparisons;
unit design power for the changed mapping is not newly established. Old
automatic level scoring is disabled; explicit matched level is required.
No new mapping wire identifier exists yet, so legacy receivers cannot be
claimed compatible. Production defaults have not been promoted.

Six new mathematical checks plus existing nested/grid/curvature checks pass
40/40. These are not live acceptance. First actual source ->96kHz Pulse24/25
->receiver->viewer old/new matched text round in tmp/v7-serpentine-text-live/,
four targets captured, one input gap, zero decoder exceptions/guest clipping;
no smoothing/block/white objective. Exact-target dark-stroke old->new RMS
stereo52.1185->50.1346, mono61.6591->60.2510; distant-white luma worsens
5.4085->6.6796 and6.2436->6.6026. Whole luma25.5371->25.5096,
29.2576->29.2110. Actual original/grid/local-reference/live sheets inspected
and shown inline. Slight stroke improvement is not bleed-fix acceptance.
Last retained live trace (not necessarily target30) guest-error contribution
stereo1.023->.189, mono3.615->2.532; omitted energy unchanged24.934/29.121.
Timing instrumentation reviewed for subsequent cases (whole encode/_soft/
_decode_paired method latency, source-capture hook excluded). Actual matched
coloured-text live round tmp/v7-serpentine-colour-live/: four targets,
zero gaps/exceptions/guest clipping. Dark-stroke old->new stereo39.3519->
37.7280, mono47.0770->45.7852; blank luma4.6518->5.9536 and4.5931->4.8254.
Chroma essentially unchanged. Actual labelled inline sheets inspected.
Live method medians old/new: stereo encode .1524/.1529ms, per-leg decode
.0950/.0225ms, paired placement .0668/.0569ms; mono encode .2077/.2076ms,
decode .2455/.0388ms. No receiver-total speedup claim from method timings.
Repository photograph round tmp/v7-serpentine-repository-live/: four targets,
zero gaps/exceptions/guest clipping. Whole luma RMS old/new stereo8.9919/
9.3526, mono10.4007/10.3853. Chroma unchanged. Actual inline sheets inspected;
no clear overall fidelity improvement. ActualRGB noise round in
tmp/v7-serpentine-noise-live/: eight targets, zero gaps/exceptions/guest clipping,
old/new and existing64-pass reconstruction on/off controls. On controls are
interaction checks, not proposals to hide bleed. Solve-off matched-detail gain
old/new stereo .1488/.1678, mono .0981/.1167. Stereo correlation .1586/.1537,
mono .1177/.1289; received texture std2.2322/2.5964 and1.9834/2.1532 vs
source2.3789. Larger matched gain is accompanied by greater unmatched variation
in stereo, not evidence of unqualified fidelity. Blank luma1.9639/2.4005,
1.5711/1.6146. Solve64 old/new matched gain .0856/.0975 and .0555/.0703,
still substantially less than solve-off; blank .3557/.3199 and .6277/.5204.
Actual source/grid/local-reference/live sheets shown inline. TV is not accepted
as a detail-preserving correction for either mapping.
Luna is persisting the matched codec adapter into tools/v7_serpentine_codec.py
and exposing it through the existing explicit tools/v7_nested_experiment.py
launcher. This delivers an executable rewrite rather than leaving the adapter
only in gitignored diagnostics. Inherited table normalization and pinned sender
level remain explicit experiment limitations; no public-default promotion.
Reviewed launcher requires --mapping serpentine at both ends and --fold-level
on sending; optional --codec-report records mapping metadata. Diagnostics now
call the public fixed_level API directly rather than overriding choose_level
after installation. Final actual matched route check through this public
implementation in tmp/v7-serpentine-public-live/ completed: four target captures,
zero gaps/exceptions/guest clipping. All four saved packet-030 values and shapes
are exactly equal to their corresponding previous solve-off noise captures.
Public codec metadata records fixed_level=-1 and the correct mono/slices family.
Actual sender streams report 96000Hz, 25 channels, float32; routing hooks place
the two modem legs on channels24/25. Pulse defaults remain loop/loop.monitor;
the null sink and monitor report stereo48000Hz after the round. This is a
96kHz PortAudio software-route test, not proof of a physical25-channel path
or a96kHz downstream sink. Actual RGB viewer sheets inspected and shown inline.
Application integration/lazy-import/ASCII focused checks pass26/26;
git diff --check passes. All work remains uncommitted/unpushed.

Rewrite-pass conclusion: the matched encoder/decoder is executable through
tools/v7_nested_experiment.py with --mapping serpentine at both ends and a
pinned --fold-level on sending. It removes prior-dependent folding estimates
and improves guest recovery in the tested text traces, but does not remove
global bleed. Text strokes modestly improve while distant-white errors worsen;
photograph stereo worsens slightly and mono is nearly unchanged; noise gains
are mixed. These jointly changed mapping/estimation/stereo-recovery mechanisms
do not isolate serpentine parity as the cause of any particular improvement.
The rewrite is not accepted as a general fidelity or bleed correction.

#### Follow-up: owner requests fixing remaining bleed/fidelity loss

Current status after the requested fine-line and repository-image comparisons:
**not fixed yet**. The results below supersede the planned controls in the
initial follow-up. No candidate has been promoted.

Owner directed further corrective work after the mixed rewrite results ("so
fix it"). The new test separates finer serpentine host stairs from a
range-consistent reconstruction: optimize only omitted coefficients against
the physical signed-luma range, keeping every carried coefficient exactly
fixed. This introduces no white mask, supplied source pixels, learned source
prior or TV/curvature smoothness objective. A within-range decoded plane is
unchanged. It is a candidate pending actual RGB live comparison, not an
established correction. Legal sampled-grid range alone does not guarantee
all interpolated viewer samples are within range, nor unique recovery of
arbitrary omitted detail. The candidate is compiled in tools/v7_sk_fold.py;
diagnostic installation and labels reside in tmp/v7_range_probe.py and the
existing live harness. Planned matched controls: old level-1, serpentine
level-1, serpentine level-3, and serpentine level-3 plus range reconstruction.
No defaults are promoted on numerical sanity checks alone.
Broad modem discovery first timed out at120s; preserved its partial log.
Repeat completed980 tests in203.484s, errors126, all reporting absent
matched_viewer/native_source profile defaults in colour-resolution tests;
no complete-suite pass claimed. Focused40 checks pass. Logs in
tmp/v7-serpentine-modem-regression{,-full}.log.
  Production unchanged.
  Full captured-source luma error for the completed step-7 run improves at
  64: stereo 25.537 -> 22.334 codes, mono 29.258 -> 25.914; ink-region
  error improves stereo 52.118 -> 50.206, mono 61.659 -> 58.399. Mean
  ink remains much lighter than the source, so full stroke fidelity is
  unresolved. These are comparisons of actual captured live grids, not
  standalone-transform validation. Labelled local compression references
  at 0/16/64 are now retained beside originals/source grids/live outputs.
  Focused nested/grid regression checks: 31 tests passed; these do not
  substitute for live-path acceptance or physical tape testing.

#### Completed range, fine-line and image follow-up (2026-10-10)

All picture evidence here starts with actual RGB, traverses live sender ->
PortAudio/Pulse channels 24/25 at 96 kHz -> live receiver -> live viewer.
The harness retains stream/routing evidence and pins the viewer to packet 30.
This is a temporary multichannel software route, not physical tape evidence.
Each round compares stereo-nested and aspect-mono-nested with the same source,
100x120 luma / 40x48 chroma grid and fixed signalled level -1.

The compiled range solver now also supports base-host half-stair intervals;
plain ranks, guests and stereo riding detail stay exact. Omitted ranks are
free. Legal luma bounds are +/-0.8 for these tables. This uses no source pixels,
white masks, texture prior or smoothness objective. The 64-pass candidate was
rejected after false stereo-noise variation. The subsequent candidate uses
stair width x0.25 and 16 range passes with host intervals.

Completed live reports and inline pictures are retained in
`tmp/v7-range-fine-{colour,noise,line26,line42,repository,illustration}-live/`.
The line26 source is phase 1.57080, contrast 16; line42 is frequency 42.5,
phase 0, contrast 64. The portrait uses the existing repository-picture source;
the illustration is the left view of repository SBS
`images_sbs/face/09_A_BG_AnimePass_960/face_animePass_med_0000.jpg`.
All six captures in each requested line/image round completed with zero
input gaps and decoder exceptions. Captured-grid Y RMS in 8-bit codes:

| Source | Stereo old -> candidate | Mono old -> candidate |
|---|---:|---:|
| Weak fine lines | 0.5917 -> 0.2467 | 1.3056 -> 1.2710 |
| Tight fine lines | 7.5852 -> 7.3907 | 36.4328 -> 35.8349 |
| Portrait | 8.9919 -> 7.8758 | 10.4007 -> 10.13 (rounded) |
| Illustration | 24.2927 -> 22.9241 | 26.91 -> 26.00 (rounded) |
| RGB noise | 3.1886 -> 2.0054 | 3.3700 -> 2.5076 |

Range reconstruction is inactive and off/on captures are identical for both
line sources. Weak-line matched gain is 0.989 stereo / 0.988 mono. Tight-line
gain is 0.953 / 0.169: mono still fails visibly. Coloured-text dark-stroke RMS
improves 39.3519 -> 25.7644 stereo; blank RMS improves 4.6518 -> 2.1056 stereo
and 4.5931 -> 2.8538 mono, but isolated blank darkening worsens to 26/24 codes.
Chroma errors remain unchanged; illustration fine shapes and saturated colour
are still badly lost. These gains do not establish a complete correction.

The tight-line sender trace demonstrates a separate clipping failure:
13 mono guest inputs exceed the compander limit of 16, reaching 185.066
standard deviations. Added compiled exact forward-table inversion and tested
a matched guest normalization multiplier of 16. Arithmetic tests cover the
nonlinear table and signed frame round trips; they are not live validation.
`tools/v7_serpentine_codec.py` and the explicit experimental launcher expose
`--step-factor`, `--guest-factor`, and `--exact-inverse` for reproduction.
Both ends require matching settings; the mapping is still not autodetected.
Inherited wire scale is retained, not re-established as unit design power.

Actual live controls in `tmp/v7-exact-{line42,repository,noise}-live/` compare
old, x0.25 stairs with exact inversion, and that setting with guest range x16.
Each has six targets, zero gaps/exceptions. Exact inversion alone barely
changes these captures. Widening the guest range restores tight-line gain to
0.9997 stereo / 0.9946 mono and lowers RMS to 1.1230 / 2.0446. However it adds
visible horizontal bands in the mono portrait (RMS 10.4007 -> 16.0773) and
false noise variation (mono RMS 3.3700 -> 6.2883, texture correlation
0.1177 -> 0.0659). Stereo portrait/noise RMS becomes 8.1383 / 3.0765.
**Reject global guest x16 as a general correction.** It trades extreme-input
clipping for poor ordinary-detail precision. Picture sheets were inspected
inline; the requested fine-line and two-image tests are complete.

Focused range/serpentine/nested/grid/curvature checks passed in
`tmp/v7-range-exact-focused-tests.log`. Remaining work needs a matched method
that preserves extreme guest range and ordinary-detail precision together;
colour halos and incomplete texture recovery remain open.

### 28. Levels are too low: the picture data sits far under the ceiling
- Owner check-in (2026-10-10): revisit this alongside the recent body-emission
  filter findings. Matched live filter-on/off tests established symbol and
  picture errors caused by body shaping (item 14, causal body-filter section).
  This is a concrete lead, not yet proof that it explains the remaining hot-
  saturation failure. Investigate a bandwidth-preserving filter remedy before
  attributing the remaining failure solely to level or adding more gain.
- Status: not fixed yet (levels, EOF and leveler done; peak reduction built,
  left off; one regression open, item 30)
- What is wrong: the picture data's average level, which is what noise
  competes with, was held far under the ceiling: the EOF was 1.3 dB under
  the header, header and EOF peaked 3 dB under clipping, most packets' bodies
  were not raised to the ceiling, and each body's rare spikes set the level
  of the whole packet.
- Where: `animation_modem/v7.py`: `HEADER_PEAK_DB`, `emitted_pulse_level`,
  `body_auto_level`, `encode_pulse_frame_coeffs`, `PEAK_CLIP_DB` and
  `_reduce_peaks`.
- How it was found: measured on the sender's own output.
- What "fixed" looks like: header and EOF peak at the same level, 1 to 1.5 dB
  below clipping; the data's average several dB higher; live pictures clean
  and with hiss better than before, and no worse through the MP3 cases.
- Report: done: the EOF is sent at the header's peak; header and EOF now
  peak at -1.0 to -1.4 dBFS (were -2.7 and -4.0); every packet's body is
  levelled to 1.5 dB under its framing (was: only loud ones). The data's
  average went from -17.5 to -14.5 dBFS on the face, -18.2 to -15.1 on the
  test frame. Live, PortAudio loopback, 48 kHz both ends, the sender's own
  audio impaired then played into the live receiver, pictures scored against
  the source: clean and light hiss unchanged; heavy hiss clearly better
  (face, hiss 25 dB down: 25.6 to 27.2 dB PSNR; test frame, hiss 30 dB down:
  11.8 to 13.1; hiss 25 dB down: no pictures before, 32 of 57 now).
  Peak reduction (clip and filter) is built and switched off: clipping 9 dB
  over the average raised the data a further 2.1 dB and helped only under
  heavy hiss (+0.5 to +0.9 dB), cost 0.4 dB on a clean line, and on the test
  frame dropped two packets in every eight live, cause unknown; clipping
  7 dB over was worse everywhere.
- Report, second round (all at 96 kHz): the live leveler now sets its gain
  from each complete packet's own header and EOF, putting their peak at
  -1 dBFS (it used to put the loudest 0.5% of all samples at the old header
  level, so data and saturation steered it, and the two channels of one
  signal could sit at different gains). The header detector's switching
  level follows the level the leveler restores the header to. The EOF is now
  band-limited like the header: square, it rang 1.5 dB over at 96 kHz and
  the sender's resampler turned the whole packet down to hold it. Header and
  EOF now both peak at -1.2 to -1.3 dBFS at 96 kHz; the data's average is
  3.1 dB above the original build. Live, 96 kHz both ends, original build
  against this one, test frame: clean 57 to 66 pictures, hiss 30 dB down
  none to 58 (11.4 dB PSNR), type I tape 12.8 to 13.5 dB; face: hiss 25 dB
  down 22.2 to 24.8 dB, hiss 30 dB down 26.0 to 27.5 dB. Clean and MP3 192
  unchanged.
- Report, third round (realistic tape, 96 kHz): cheap decks go in too
  quiet, so the cassette cases now record 8 dB (type I) and 4 dB (type II)
  under the wire with the tape's own hiss; reel-to-reel is aligned. On those,
  this build is as good as the original or better: face, worn type I 28.3 to
  28.5 dB; test frame, worn type I 13.7 to 14.1 dB and 60 to 66 pictures.
  Only a cassette recorded 4 dB hot is worse (face 26.4 to 23.6 dB; test
  frame 22 pictures to none): the extra level drives the top carriers into
  the tape's saturation.
- Left over: a cassette recorded 4 dB hot is still worse than the original
  (test frame: no pictures; face 49 to 43 pictures since item 31). Peak
  reduction stays off.
- Second pass: header and EOF peak at -1.2 to -1.6 and -1.3 to -1.9 dBFS at 96 kHz (the sender's resampler holds back the inter-sample peaks, so some packets land a little under the 1 to 1.5 dB aim); data average -15.0 dBFS (face). Hiss 30 dB down and type I cassette: every packet shown. The hot cassette is still the one bad case (face 58 of 70 at 23.6 dB, test frame none).
- Third pass (not reviewed by owner): the hot case was not a hot recording.
  It recorded +4 dB against the wire, and with the deck's record boost (up to
  12 dB on our 1.5-12.75 kHz carriers) that put the tape 14 dB past its
  maximum, 57% of samples over the knee: a hard clip. That is why tilting the
  top carriers (3 and 6 dB) and peak clipping (9 dB) changed nothing or made
  it worse. `tools/v7_tape.py` now records it 4 dB hotter than 'cassette-i'
  (-4 dB against the wire: 18% over the knee, squash error 15 dB under the
  signal). Through it, live at 96 kHz with the default gates: face 66 of 66
  shown at 28.9 dB, test frame 56 of 56 at 14.3 dB (clean line 14.6).
  Peak clipping at 9 dB, retried on a clean line: no packets dropped now
  (69 of 69, 14.5 dB); it stays off.
- Next (owner, general transmission problems, not tape alone):
  1. The receiver learns and cancels the chain's own distortion. It fits the
     chain (bend, response, phase, timing) from what it knows exactly
     (headers, pilot tones, EOF, metadata), rebuilds the packet from the
     carriers it trusts most by their measured noise plus everything known,
     runs the rebuild through the fitted chain, subtracts the predicted
     distortion and decodes again, widening the trusted set each round.
     Scratch prototype (test frame, live 96 kHz, default gates; the chain
     assumed known, rebuild by the real sender from the receiver's raw
     equalised carriers, three rounds): 8 dB over a normal cassette 11.3 ->
     12.5 dB and visibly sharper (text readable, colour back); 12 dB over: 0
     -> 52 of 56 packets shown at 10.8 dB, shapes recognisable. Rebuilding
     from decoded picture values instead does nothing: the Hadamard spread
     carries the bad carriers into every value. Not for plain noise.
  2. A codec map for lossy codecs: noise pictures through the codec offline,
     compared with a clean channel, give per carrier and level what survives.
     The receiver weights carriers by it; the sender keeps important carriers
     above what the codec drops. The pilot tones already serve as the
     calibration signal; no new packet.
- Fourth pass (not reviewed by owner): next step 1 is in the receiver
  (`animation_modem/v7_cancel.py`, called from `v7.decode_frame`;
  `V7_CANCEL=0` turns it off). Per packet the chain's bend is fitted on the
  scattered pilots as a sum of odd piecewise-linear hinges of the signal
  after one of four pre-emphasis curves (flat, 50, 70, 120 us; best fit
  wins), the packet is rebuilt from its most trusted carriers plus the
  known pilots, the predicted distortion is subtracted in three widening
  tiers, and the channel is measured again. Kept only if it removes at least
  15% of the pilots' error, so clean packets are untouched. Compiled; about
  5 ms a packet; warmed up before audio starts. Live, 96 kHz, default gates,
  test frame through a cassette recorded over a normal level: clean 14.6 ->
  14.6 dB (no packet changed); +4 dB 14.3 -> 14.5; +8 dB 11.3 -> 12.1 (pilot
  noise 1.01 -> 0.75); +12 dB nothing shown -> 45 of 50 shown at 10.3 dB.
  A polynomial bend explained about half as much as the hinges. Codec map
  (step 2) not started.
  CPU: decode time per packet 2 ms without it; with it, packets whose pilot
  noise is under 0.03 are skipped (clean: 2.2 ms), and the pre-emphasis
  curve is chosen on the first 8 packets worked on and then reused
  (re-searched every 256): hot packets 8.6 to 10.4 ms (were 13 to 14), about
  10% of one core at 12 packets a second on the 2-core test machine. The
  first run after an update compiles the kernels (about 10 s) before audio
  starts.


### 13. The photo score marks a sharper picture as worse
- Owner check-in (2026-10-10): visual inspection of the actual received
  pictures is required alongside measurements. Judge lettering, shapes,
  colour edges and source-matched texture; a score alone cannot close this.
- Status: open
- What is wrong: the display score used to steer earlier work rewards smooth
  pictures. It rated the build that resolves more on the sharpness charts
  below a smoother, lower-resolution one.
- Where: `tools/v7_nested_display_eval.py`, line 171.
- How it was found: live run on the repo's sharpness charts.
- What "fixed" looks like: no decision rests on that score alone; the charts
  are the judge (see the testing rules above).
- Notes (owner): add a colour-bleed equivalent. Chart: six saturated blocks
  (red, cyan, green, magenta, blue, yellow) on mid grey with hard edges.
  Measured on the received pictures: how many pixels the colour takes to
  fall from 90% to 10% across an edge, and how much of it is found 2-4 pixels
  outside the block, on the grey; luma edge width alongside.
- Measured (live, 96 kHz, received pictures before the display): colour
  edge width 5.4-5.9 px in aspect-fold-500, 6.9-8.1 px in the other modes
  (the sent chart: 0.8-1.6 px); leak 4-8% and 12-17%. Brightness edges 0.5-
  1.9 px.
- Notes (owner): thinks the sharpening is the cause. Tested: the sender's
  Visibility sharpen off (plain kernel) changes nothing in any mode (same
  widths, same leak, same rims). The rims around blocks are there without it.
  The display's own sharpening (edge, guided chroma) is not in these numbers.
- Notes: the score lived in the test tool removed with item 11, so nothing uses it now. Open until the owner picks a replacement measure, if any.

### 19. The rotating tail modes are still in the codec
- Status: solved (not yet tested in a second pass)
- What is wrong: since item 9 the stereo profile always uses the fixed tail,
  but the codec still holds the rotating tails (chroma, split, luma), their
  tail memory and the seven per-slice tail layouts, unreachable from the
  sender and receiver.
- Where: `test_modem_v7/aspect_fold.py` (`TAIL_MODES`, `FROZEN_TAIL_MODES`
  and their pinned tables), the tail memory in `animation_modem/v7.py`, and
  the tests that exercise every tail.
- How it was found: item 9.
- What "fixed" looks like: only the fixed tail remains in the codec; nothing
  else changes on the wire.
- Notes: the slice number itself stays on the wire. It was listed here as
  dead, but it is in use on purpose: the nested fold's dither picks its
  offset set by it (commit "Dither: folded slots' stairs..."), and slices 5
  and 6 mark the packets that carry the loop fields (item 20).
- Notes (owner): rotating tails go (fixed tails work, rotating ones lowered
  quality in earlier profiles). Removing them frees no wire bits. The test
  becomes: is the fixed tail better spent on colour (today: 96 chroma
  coefficients in every packet) or on luma? Judged on the colour-bleed
  measure (item 13) and the sharpness charts.
- Measured (live, 96 kHz, aspect-fold-500, colour tail vs luma tail; the
  luma tail is the codec's existing `luma` tables, 96 luma coefficients in
  every packet): vertical lines chart 16.1 → 18.4 dB, visibly finer lines;
  horizontal lines 20.4 → 20.4; slant edge 32.2 → 32.4; face 29.4 → 29.3.
  Colour a little worse: edge width 5.4-5.9 → 5.8-6.4 px, leak 4-8% → 7-10%.
- No tail (owner's request; same captures as the colour tail, the 96 tail
  coefficients left out at the receiver): colour edge width 5.8-6.5 px, leak
  7-10%, the same as the luma tail; lines and face the same as the colour
  tail. So the colour tail buys about half a pixel of colour edge and 3
  points of leak; the luma tail buys about 2.3 dB on fine vertical lines.
- Before removing: aspect-mono-500 builds on the `chroma` tables (no tail of
  its own), so those stay whichever tail wins; the `luma` tables stay if the
  luma tail is chosen.
- Decision (owner): the colour tail is the one tail; delete the others. The
  luma tail also aliased on the vertical lines chart (missed in the
  measurement above).
- Done: `aspect_fold.py` has one tail (`TAIL = 'fixed'`, no `TAIL_MODES`,
  `TAIL_LUMA_SLOTS`, `FROZEN_TAIL_MODES`, `PIXEL_TAIL_MODES`); the wire
  takes no tail argument; the aspect wire's tail memory (`tail_prior`,
  `remember`) is gone, the receiver uses the model mean as the prior;
  `ASPECT_FOLD_TAIL` and the `aspect_tail` diagnostic are gone from
  `tools/v7_live.py`; aspect-mono-500 reads the base tables directly. The
  frozen `aspect_tables.npz` is unchanged byte for byte (its hash is part of
  every fold signature), so it still holds the unused `split` and `luma`
  tables; the build recipe writes base tables only.
- Not touched: the tail memory in `animation_modem/v7.py` (`TailStore`,
  `PulseState.tail`, `--no-tail-memory`). It is V7's own rotating tail,
  still used by the deprecated send profiles (`fold-500` and others).
- Checked: wire fingerprint identical before and after (pulse audio for all
  eight aspect codes, pixel grids' tables and signatures, aspect-mono
  models); live at 96 kHz, the sender's output is sample-identical to
  captures made before the change (aspect-fold-500 and aspect-mono-500,
  face), and the receiver's pictures differ from the old receiver's by no
  more than two runs of the same receiver differ from each other (3 levels
  in 255). Unit tests pass (two failures are missing packages in this
  sandbox: `cv2`, `turbojpeg`).

### 20. Packets on slices 5 and 6 pass a damaged metadata check
- Status: on hold by owner until the grid is optimized (2026-10-10)
- What is wrong: on those two slices the check value is sent mixed with a
  loop field, and the receiver accepts whatever difference it sees
  consistently. When the same metadata bits are damaged in every packet, the
  damage is taken for a loop field and the packet is reported as received.
- Where: `animation_modem/v7.py`, `_tail_slice_mask` (line 308),
  `metadata_word` (line 347), `LoopLock` (around lines 505-525) and the
  check around line 631.
- How it was found: live run at double speed (only slices 5 and 6 were
  accepted, and their pictures were as bad as the rejected ones); mechanism
  read in the code.
- What "fixed" looks like: a packet with damaged metadata is never reported
  as received, on any slice.
- Notes (checked for the owner, "are we mixing correctly"): the mixing
  itself round-trips (sender XORs p or N into the CRC; receiver XORs it back
  out). But the live sender never sends p or N: every live packet mixes in
  zero, and in every live run the receiver's loop length and lag stay empty.
  So slices 5 and 6 carry nothing, and until the receiver has seen the same
  value twice on a slice (about 14 packets) those packets are not checked.
- Notes (owner): the loop fields come from `main.py --mode modem`, not from
  `tools/v7_live.py`; they are a vital part of the project. Leave as is; the
  owner tests it.

### 22. The receiver cannot be told its capture rate
- Status: closed by owner decision (2026-10-10): the OS sets the sampling
  rate. Do not change rate selection or add a receiver rate override.
- What is wrong: the receiver opens the input at the rate the device reports
  as its default and has no option to choose another. In the test rig that
  gave a 44.1 kHz capture of a 48 kHz stream without any notice.
- Where: `tools/v7_live.py`, `capture_rate_for` (line 2195).
- How it was found: live run (the receiver's start-up line).
- What "fixed" looks like: the capture rate can be set, and the start-up
  line makes a mismatch with the device obvious.
- The above describes the original proposal, now declined. Validation still
  records actual OS-selected stream rates and routing.


### 27. Time-stretched audio: damaged pictures pass, and the bar is in the wrong place
- Status: on hold by owner until the grid is optimized (2026-10-10)
- What is wrong: the receiver has no measure of how much of a packet's
  picture is real, so it cannot hold a quality bar. A packet is shown if
  its metadata decodes, however damaged the picture. The design goal is to
  show as much as possible above a threshold, not to show only perfect
  packets.
- Where: not located yet. The time-stretcher search is
  `_spliced_eof_marker` and the splice mapping around it in
  `animation_modem/v7.py`.
- How it was found: live run. The sender's own audio for the reference
  face (58 packets, stock stereo) was time-stretched with ffmpeg `atempo`
  (pitch kept) and played through PortAudio into the live receiver at
  48 kHz, with the search on and off. Packets accepted, search on / off:
  10% slower 20 / 15, 5% slower 42 / 33, 5% faster 37 / 26, 10% faster
  15 / 6, 25% faster 11 / 0 (55 unstretched). Slowed, every extra packet the
  search finds is clean. Sped up, many accepted pictures are mostly noise:
  about half at 10% faster and all at 25% faster with the search on; some
  with it off too.
- What "fixed" looks like: time-stretched audio shows every packet whose
  picture is above an agreed quality bar and none below it.
- Notes: the search stays in: by the design goal it adds real pictures.
  The receiver may already compute a usable damage measure internally; not
  checked.

### 32. Lossy codecs: packets found whole but not shown
- Status: on hold; owner reaffirmed the hold on 2026-10-10
- What is wrong: through lossy codecs most packets are found and ended
  correctly, but are then not shown. Some fail the metadata check; many pass
  it and are dropped by the receiver's noise limit. Face: MP3 192 41 of 53
  shown, MP3 128 1, AAC 256 37, AAC 128 5, Opus 128 10, Opus 96 4. Test
  frame: only MP3 320 (65 of 69) and AAC 256 (30) show anything.
- Where: the noise limit and the decision to drop a packet are in the
  decoder (`animation_modem/v7.py`, the `noise` diagnostics and `lost`
  status); the metadata layout is item 21.
- How it was found: live run for item 10.
- What "fixed" looks like: to be agreed. By the design goal, a packet whose
  picture is mostly there should be shown; where the bar sits is item 27.
- Notes (owner): presumably how lossy codecs work; unless high-end codecs
  are affected, document that low-quality MP3 will not carry it. Measured
  (live, 96 kHz, item 10 runs): MP3 320 carries it (face 50 of 53, test frame
  65 of 69); MP3 192 partly (face 41 of 53, test frame 2 of 69); AAC 256
  partly (face 37 of 53, test frame 30 of 69); Opus 128 and lower, MP3 128
  and AAC 128 hardly at all. So AAC at 256 kbit/s, a high-end setting, is
  affected on busy pictures.
- AAC 256 by mode (live, 96 kHz, packets shown clean → AAC 256): face and
  test frame, aspect-fold-500 52→38 of 53 and 56→26 of 57; aspect-mono-500
  53→55 of 62 and 67→61 of 68; aspect-mono-nested 62→56 of 63 and 68→60 of
  69; stereo-nested (per channel) 138→119 of 140 and 140→120 of 142. The
  original build's aspect-fold-500 does the same (50→35, 57→29). So the
  heavy loss is the stereo fold's, not new; the other modes lose 10-15%.
- Decision (owner): document that low-quality MP3 will not carry it. Come
  back to AAC 256 on aspect-fold-500 after the new fold works well.

### 33. The first two packets of every run are not shown
- Status: solved (awaiting second pass)
- What is wrong: the receiver waits for three packets in a row to agree on
  the profile before it shows anything, so the first two packets of every
  start (about 160 ms) are never shown, even when the profile is the same as
  last time.
- Where: `tools/v7_live.py`, `_AdaptiveProfileDecoder._observe`
  (`REQUIRED_STREAK`).
- How it was found: second pass over this list; every run showed 68 of 70.
- What "fixed" looks like: with the same sender and mode as last time, the
  first packet is shown.
- Report: the receiver keeps the last profile it confirmed (and the mono
  video side) in `~/.config/modemTest/v7_receiver_profile.json`, one for the
  receiver, and starts on it; its first packet is shown at once. Another
  profile still needs three agreeing packets, and then replaces the saved
  one. Live, 96 kHz, reference face: first run 68 of 70 (nothing saved yet);
  second run 70 of 70 from the first packet; switching the sender to mono,
  the next run confirmed mono after three packets as before and saved it;
  the run after that showed every packet from the first.
- Second report: a later upstream change (`d676d3f`) turned the saved
  profile into a hint that nothing read, so every run waited for three
  packets again. Now the first packet heard is confirmed at once when its own
  status names the saved profile (the status still decides); any other
  profile needs three agreeing packets as before.

### 35. The body peaks about 2 dB under the header and EOF, not 1 to 1.5
- Status: open
- What is wrong: item 28 set every packet's body 1 to 1.5 dB under its
  framing. Measured on the sender's own output at 96 kHz (aspect-fold-500,
  median over 50-60 packets): header peak -1.4 dBFS, body peak -3.4 dBFS, a
  2.1 dB gap on both the face and the test frame. (On average level the gap
  is about 11 dB; that is the body's crest factor, not a level setting.)
- Where: `animation_modem/v7.py`, `body_auto_level` and the leveller; the
  sender's resampler may also hold back the body's inter-sample peaks.
- How it was found: measuring header against body on the waveform.
- What "fixed" looks like: body peak 1 to 1.5 dB under the header peak,
  measured the same way.

### 36. One channel behind the other breaks decoding
- Status: fixed (not reviewed by owner)
- What is wrong: dragging one channel of a recording in an editor (owner's
  test file: right 1,110 samples, 11.6 ms, behind at 96 kHz) gave smeared,
  noisy pictures or none: headers are found on the channels' sum and both
  channels are cut at one timing.
- Where: `tools/v7_live.py` (live input), new
  `animation_modem/v7_channel_align.py`.
- Report: the live receiver measures the offset between the channels by
  cross-correlation over the last 0.4 s, every 0.25 s, up to +-20 ms, takes
  it when two measurements agree, and delays the leading channel before
  anything else sees the audio. Plain correlation, not phase-only: on the
  owner's recording a quiet component common to both channels at zero lag
  outvoted the real offset under phase-only weighting. Owner's file: offset
  found as 1,110 in every window; 103 of about 110 packets shown, as clean
  as the unshifted file (none clean before). Synthetic offsets -200 to
  +1,500 samples on aspect-fold-500, stereo nested and adaptive stereo
  found exactly and held. `V7_ALIGN=0` turns it off. Still open: headers
  are searched on the channels' sum and both channels share one timing;
  timing each channel on its own headers would remove the need for this.

## Deleted items

Gone on the second pass and taken off the list. Each line says what fixed it
and how it was checked.

- **1. Live packet start is rounded to a whole sample** — gone (second pass, live, 96 kHz both ends): the fraction of the packet start is kept; clean timing error median 9-12 ppm. What remains (up to about 90 ppm at 96 kHz) is item 34.
- **2. A finished packet is not decoded until the next header arrives** — gone (second pass, live, 96 kHz both ends): a packet is decoded when its own EOF is in; one decode per picture, the last packet of a run is shown.
- **3. Each wake first tries a header that has no EOF yet** — gone (second pass, live, 96 kHz both ends): no wake on a packet that is not complete; decode calls equal pictures shown.
- **4. The next header is used as a packet's end when the EOF is missing** — gone (second pass, live, 96 kHz both ends): a packet with no EOF ends by its own timing tone; every packet shown with every mark blanked. The time-stretcher look-ahead stays for item 27.
- **5. Stock stereo shows no picture on one test chart** — gone (second pass, live, 96 kHz both ends): not reproduced at matched rates; the chart shows in all four modes.
- **6. Command-line defaults do not match the GUI defaults** — gone (second pass, live, 96 kHz both ends): one set of sender defaults; a bare sender and an untouched GUI send sample-identical audio.
- **7. Kernel strength depends on a profile's name** — gone (second pass, live, 96 kHz both ends; now merged): a kernel without settings for a mode is refused; stereo-nested's settings are written down; every mode sends exactly as before.
- **8. The default kernel corrects for a viewer that is not the one in use** — closed by the owner: the tuned default stays. The kernel is now labelled "Visibility sharpen" (it is the default); the unused matched-viewer option was removed.
- **9. The tail mode is set by hand at both ends** — gone (second pass, live, 96 kHz both ends; now merged): aspect-fold-500's tail is part of the profile; no tail setting anywhere; every picture decodes with nothing to match. The rotating tails left in the codec are item 19.
- **10. The end marker is too short to survive lossy audio codecs** — gone (second pass, live, 96 kHz both ends): no change needed; through MP3 and AAC every packet's end is found by its mark. Codec losses are picture, not end: item 32.
- **11. The test tool does not decode the way the live receiver does** — removed: the offline test tool (`tools/v7_nested_eval.py`) is gone, so every picture test goes through the live sender and receiver. The in-memory rig the nested-fold unit tests need moved to `modem_tests/nested_rig.py`.
- **12. The test tool's drawing step has not been checked against the live viewer** — removed with item 11 (`tools/v7_nested_display_eval.py`).
- **16. The end of a stream is reported as one lost packet** — moved here by the owner: the change (no packet taken from the audio after an end marker; a decoded packet's audio dropped) is in, and no run on the second pass reported a lost packet at the end of a stream. The original report was never reproduced at matched rates.
- **18. Code for a wire without an end marker is still there** — gone (second pass, live, 96 kHz both ends): the no-end-marker wire is removed; nothing left in the code.
- **23. Something else is taken for the EOF mark when the real one is gone** — gone (second pass, live, 96 kHz both ends): the mark's thresholds follow the header's level; no false marks with every mark blanked.
- **24. The diagnostic tone speed reading is wrong on coded-pilot wires** — removed: `pilot_tone_speed` had no job at run time (a hidden diagnostic option and a report column); the option, the function and its uses are gone. The tone reading the receiver does use (`_packet_tone_scale`) keeps a test from 0.5x to 1.5x.
- **26. The command-line receiver does not draw the way the receiver GUI does** — gone (second pass, live, 96 kHz both ends): the command-line viewer draws as the receiver GUI does (0.37 apart on a 0-255 scale).
- **29. The optional pulse-warp timing reads a filtered EOF mark's spacing as speed** — removed: the optional pulse-warp timing (`--pulse-timing pulse-warp`) and its code and tests are gone; the default timing was never affected.
- **30. Under soft saturation the left channel's header is read as the wrong profile** — gone (second pass, live, 96 kHz both ends): no wrong-profile reads on the realistic tape cases; the false headers were item 31.
- **31. Things in the picture data were taken for headers** — gone (second pass, live, 96 kHz both ends): a header counts only if its packet ends where its scale says; no packets lost to false headers.
- **34. Header speed and header-to-EOF length disagree by up to 90 ppm** — closed by the owner: under a hundredth of a percent (median about 10 ppm, worst about 90 ppm), not worth chasing.

## To be investigated

Probably the test rig, not the modem; to be looked at on real hardware.

### 15. The nested sender drops audio about five seconds in
- Status: to be investigated
- What is wrong: with `aspect-mono-nested`, the sender reports one output
  underrun about 65 packets after it starts, in every run. About 200 samples
  go missing from the stream there, one header is never found, and the
  receiver loses one or two pictures. Stock mono did not do it in six runs.
- Where: not located yet (sender side, `tools/v7_live.py`).
- How it was found: live run over PortAudio, ten runs, with both the
  untouched and the fixed receiver.
- What "fixed" looks like: a 12 second nested send with no underrun and no
  missing picture.
- Notes: seen in this test environment only; needs confirming on real
  hardware.
- Looked into: the sender on its own does not do it (four live runs, two of
  them nested: no underrun, no late frame, no late write). Choosing the
  step size for a new picture takes about 1 ms, so it is not that. It
  happens only with a receiver running beside the sender, on a two-core
  machine through a software sound device, and always at the same point.
  Cause not found. May belong to the test rig, not the modem.

### 17. Double speed at a 48 kHz output
- Status: to be investigated
- Owner's note: double speed works fine on real hardware. Treat everything
  below as a finding about the test rig until it is reproduced on hardware.
  Not to be worked on ahead of other items.
- What is wrong: three separate things, found on stock mono.
  1. A busy picture (the video test frame) is not shown at all at double
     speed: every packet is marked lost. The face and the slanted edge are
     shown, softer than at normal speed.
  2. The sender lets through a speed the output rate cannot carry whole. The
     packet is limited to about 14 kHz, so at double speed the part from 12
     to 14 kHz lands above 24 kHz. The speed conversion's filter cuts right
     at 24 kHz with a gentle slope (`animation_modem/v7_core.py`,
     `_speed_filter`, line 426), so some of that folds back.
  3. The receiver's status does not follow the picture: packets marked
     received, degraded and lost look alike.
- Where: `animation_modem/v7_core.py`, `speed_resample` and `_speed_filter`
  (lines 426-465); `animation_modem/v7.py`, `max_wire_speed` (line 1029).
  The lost video frame: not located yet.
- How it was found: live run over PortAudio, sender and receiver both at
  48 kHz, three pictures.
- What "fixed" looks like: at any allowed speed the sender writes nothing
  above half the output rate, by leaving out the picture frequencies that do
  not fit instead of filtering through them; and every test picture is shown.
- Notes: earlier runs of this item had the receiver capturing at 44.1 kHz
  while the sender wrote 48 kHz. The blob patterns seen then came from that
  mismatch in the test rig and are not a modem fault. A 16th-order
  Butterworth placed with its corner at the limit made things worse: it had
  not finished cutting when the samples were dropped, and it cut into wanted
  picture frequencies.

### 25. Receiver showed nothing more after an input gap
- Status: to be investigated
- What is wrong: twice the live receiver reported `input_gap_reacquire`
  (171 blocks dropped) right at the start of a stock mono run, showed one
  picture and then nothing for the rest of the run, although the sender
  kept sending.
- Where: not located. The message comes from the live receive loop in
  `tools/v7_live.py`.
- How it was found: live run, twice, both times the run straight after
  another one; three repeats of the same run on their own were clean.
- What "fixed" looks like: after an input gap the receiver shows pictures
  again within a few packets.
- Notes: may be the test rig (the loopback daemon is unreliable here), like
  items 15 and 17.

## Future enhancements

Closed for now; worth doing later.

### 21. The metadata sits where a band limit removes it
- Status: closed for now (future enhancement)
- What is wrong: the metadata symbol's 20 data cells and 11 reference tones
  are spread over the whole band, 1.5 to 12.75 kHz. Anything that cuts the
  top of the band (a speed-up, a codec, a band-limited line) damages it even
  when most of the picture arrives.
- Where: `animation_modem/v7.py`, lines 189-196 (`META_PILOTS`,
  `META_DATA_BINS`).
- How it was found: read in the code; double-speed runs.
- What "fixed" looks like: metadata still checks out on a line that keeps
  only the lower part of the band.

### Owner-directed chroma-grid comparison (2026-10-10)

Supervisor check: the initial captures below are excluded from the validated
chroma verdict. Their strong grid/banding artifacts differed substantially
from the earlier guest-factor-1 picture comparisons. Matching both arms did
not establish continuity with that baseline. The completed corrected result
is recorded below under "Chroma comparison harness reconciliation".
The follow-up found a concrete comparator mismatch: the earlier accepted
`final-...-integrated` runs installed `tmp/v7_wave_mix_probe.py`, which bypasses
body emission shaping and integrates status tones before final shaping. The
initial chroma runner did not install these hooks. Matching RGB conversion
alone did not match the audio pipeline. The rerun must include those explicit
controls; normal production-shaped output and this diagnostic path remain
distinct. Missing exact target captures also prevent a complete comparison.

The explicit experimental grid path now accepts independent luma/chroma
shapes. `tools/v7_nested_build.py --chroma-grid ROWS COLS` records the selected
Cb/Cr transform size in the experimental table; the matched-table launcher
reads it on both ends. `FoldGrid` maps legacy coefficient addresses into the
enlarged planes. The stereo-slices nested adapter contracts those planes back
to the fixed stock wire ranks and restores their legacy units, then places the
received ranks at the corresponding enlarged-grid coordinates and inverse
scales them. This remapping is a Numba kernel; per-frame code does not create
temporary NumPy concatenations. No packet fields, slot allocation or chroma
coefficient positions were added. The experiment remains opt-in and requires
matching tables at both ends.

Matched live comparison: luma 100 columns × 120 rows in every arm; baseline
chroma 40 × 48 versus candidate 50 × 60 (width × height). Both variants use
the same source, 16-second sender run, profile and target source index per
comparison. The fixed comparator is serpentine-geometric v1, step factor 0.25,
exact inverse, guest factor 1, fixed level −1, reconstruction/solver off,
nested smoothing/hold/dither off, brightness/gamma 1, reference source kernel,
normal body filter on. No adaptive guest/range variants were combined with this
first chroma change. The capture sheet uses the actual live viewer's RGB image
area, cropped from its screenshot; it is not a coefficient-rendered substitute.

All six matched pairs (stereo-nested and aspect-mono-nested on coloured text,
the repository portrait and repository illustration) produced target-pinned
viewer screenshots. Sender/receiver logs confirm 96 kHz, Pulse channels 24/25;
the temporary float32le 25-channel sink was removed afterward. Fresh route
inspection shows only the original stereo `loop` / `loop.monitor`, still the
defaults. Sender luma conversion is bit-identical between chroma sizes for all
six pairs. Receiver packet metadata confirms exactly 120 × 100 luma and either
48 × 40 or 60 × 50 for both chroma planes. The run manifest and per-capture
rate/routing logs are in `tmp/v7-chroma50-live-v9/` and
`tmp/v7-chroma50-live-v15/`; machine-readable comparisons and equal-size RGB
sheets are in `tmp/v7-chroma50-live-final/`.

Visual inspection finds no consistent colour-edge/halo improvement from
50 × 60; changes are source/profile-dependent and often subtle. Stereo viewer
RGB change RMS between grid sizes is 4.46 codes on coloured text, 3.78 on the
portrait and 6.13 on the illustration; mono is 0.44, 0.49 and 2.41. These are
differences between captured viewer images, not errors against the original or
a preference score. Received luma is exactly unchanged in mono for text and
portrait, and differs slightly in the other matched cases (largest RMS 0.0416
normalized luma units on stereo text), despite identical source luma
coefficients. Thus enlarging chroma is not perfectly isolated from actual
stereo audio recovery. Viewer-crop RGB RMS against the correspondingly resized
original shifts only slightly and inconsistently: stereo text 47.83→47.48,
portrait 24.00→24.12, illustration 55.28→55.83; mono text 64.83→64.82,
portrait 54.94→54.93, illustration 80.81→80.68 codes. This screenshot metric
includes the complete live decode/display path and is not calibrated colour
error. Fine chroma remains limited by the existing fixed set of transmitted
positions; the higher grid does not create more wire observations. Do not
promote 50 × 60 as a general colour or fidelity improvement. Further guest-range
plans remain a separate next experiment.

Verification: nine nested-grid tests and 26 nested-fold tests pass;
modem-integration/lazy-import checks pass 11/11; `git diff --check` passes.
Earlier live captures made before fixing the fixed-rank chroma address/scale
mapping were discarded from this result. No production table/default was
changed.

### Chroma comparison harness reconciliation

The earlier `tmp/v7-chroma50-live-v9/` viewer sheets are not valid evidence
against the accepted fine-area captures. Their runner selected the chroma table
and set `GRAIN_FINAL_FILTER=none`, but did not select
`GRAIN_WAVE_MIX=final-none-area-levelm1-serpentine-step025-exact-view-dct-integrated`.
That hook is not equivalent to the final waveform variant: it bypasses body
emission shaping and integrates status before shaping. The runner also omitted
the `GRAIN_SOURCE_AREA` area-plane conversion used by the accepted variant. The
grid-banded/mottled images therefore came from a mismatched pipeline and do not
show that the current 40 × 48 chroma baseline has regressed.

A corrected actual-live rerun used that exact waveform variant and area-source
conversion for both ends, fixed 100 × 120 luma, 48 × 40 row/column baseline
(40 × 48 width/height) and 60 × 50 candidate (50 × 60 width/height), step
0.25, exact inverse, guest factor 1, fixed level −1, no reconstruction or
smoothing, and the native integrated DCT viewer. Each capture was a 16-second
96-kHz Pulse send/receive on channels 24/25 from the original RGB image. Packet
30 was used when received; exact stereo retries use packet 31 when packet 30
was skipped. All six source/profile pairs have matching target indices between
the two chroma grids. Source PNG dimensions (width × height) were portrait
720 × 960, illustration 720 × 960, and coloured text 768 × 1024. The source
RGB saved by each sender is byte-identical to its original. All captures have
zero receiver input gaps and decoder exceptions; all send/receive logs confirm
96 kHz. Luma transform inputs are bit-identical between grid variants (maximum
difference 0); their source-to-sender DCT RMS is below 1.5 × 10⁻¹² in 8-bit
code units.

The corrected portrait 40 × 48 baseline gives Y RMS 7.966 stereo at packet 31
and 10.2179 mono at packet 30. The previously accepted packet-30 values were
7.9469 and 10.2179 respectively. Independently recomputing the old packet-30
arrays from the original RGB reproduces Y/Cb/Cr RMS exactly as 7.9469/3.1268/
4.7131 stereo and 10.2179/3.4692/4.4162 mono. The corrected illustration
baseline gives Y RMS 23.662 stereo and 26.814 mono, consistent with the earlier
step-0.25 captures. Candidate/source-grid and received coefficient errors by
plane, actual pinned viewer frames, routing, geometry and codec metadata are in
`tmp/v7-chroma-reconcile-live-xvfb-target30-final/report.json`; visual sheets
are under its `rgb-comparisons/` directory. The four stereo retry captures are
under `tmp/v7-chroma-reconcile-live-xvfb-target31-retries/`.

Visual review of these corrected RGB sheets shows no consistent colour-edge or
halo improvement from 50 × 60. Cb/Cr source-to-received RMS varies by source
and profile, while Y source coefficients are identical. Treat the earlier
banded sheets as invalid, not as a reason to promote 50 × 60. The larger grid
remains opt-in; this comparison does not change production defaults.

### Opt-in adaptive serpentine guest range: six-source live check completed

`tools/v7_nested_experiment.py --mapping serpentine --adaptive-guest-range`
installs a matched experimental interpretation of the existing Hadamard pilot
rows. Assigned rows signal factors 1, 2, 4, 8 or 16; the actual host ladder
remains -1, independently of the pilot row. Both endpoints must explicitly
select this interpretation and the same tables, step factor and inverse.
It is not autodetected or compatible with the ordinary nested row semantics.
The configured host stair width remains fixed across frames; adaptive operation
does not change it. The guest table is not mutated.

The compiled selector checks every actual guest on all stereo legs, using the
active table's activity scaling and actual `RATIO`. It chooses the smallest
factor with compander headroom; invalid input or a peak requiring more than
factor 16 is rejected rather than silently clipped. The receiver obtains its
factor from the received pilot, rejects reserved/unreadable rows without sticky
factor history, and holds the last good frame. Before any good frame it returns
no picture; it does not publish a black fallback. A valid single stereo leg
retains the M/S interpretation.

Supervisor caught an unbound `half` in the new stereo pilot dispatch and fixed
the iteration to pair each half with its signature. Tests now exercise the
actual stereo receiver dispatch, not just selector arithmetic and mono.
Compile/whitespace checks and focused tests pass. Ruff, pyflakes and pylint
are not installed; no linter is configured. These checks are implementation
evidence only. The six-source live suite is `tmp/v7_adaptive_live_suite.py`.

Completed live evidence is in `tmp/v7-adaptive-chroma50-live/`: weak lines,
tight lines, portrait, repository illustration, coloured text and RGB noise,
each with fixed guest factor 1 versus adaptive range in both stereo-nested and
aspect-mono-nested. All 24 captures succeeded at target packet 30, with zero
input gaps, decoder exceptions or output clipping. Actual input/output streams
are 96 kHz over Pulse channels 24/25 on the temporary software route; routing
artifacts are retained per round. Reconstruction and dither are off. Both arms
use 100x120 luma, 50x60 chroma, exact compander inversion, fixed host level -1
and stair factor 0.25. The explicit `final-...-integrated` waveform controls
match the accepted baseline; these are diagnostic software-route results, not
production-shaped-waveform or physical tape acceptance.

Sender and receiver traces agree on the signalled factor. Tight lines select
4 stereo / 16 mono; the other five sources select 1 on both profiles. Source
RGB and converted planes are retained, along with the actual live viewer RGB.
The supervisor inspected all twelve baseline/adaptive RGB comparison sheets.
Y RMS against the captured sender grid (8-bit codes):

| Source | Stereo fixed1 -> adaptive | Mono fixed1 -> adaptive |
|---|---:|---:|
| Weak lines | 0.2467 -> 0.2468 | 1.2710 -> 1.2709 |
| Tight lines | 7.3907 -> 1.1069 | 35.8348 -> 2.0527 |
| Portrait | 7.9470 -> 7.9472 | 10.2185 -> 10.2175 |
| Illustration | 23.6476 -> 23.6477 | 26.8135 -> 26.8134 |
| Coloured text | 17.3970 -> 17.3970 | 20.3928 -> 20.4014 |
| RGB noise | 2.5943 -> 2.5937 | 3.2863 -> 3.2687 |

Tight-line matched gain improves 0.953310 -> 0.999440 stereo and
0.169126 -> 0.994122 mono; over-limit guest counts fall 6/13 -> 0/0.
Weak-line gain remains about 0.989. Portrait bands and false texture from the
global factor-16 experiment do not recur: ordinary frames stay at factor 1.
Noise matched gain stays 0.21067 stereo / about 0.1485 mono, with correlation
0.28075 -> 0.28095 stereo and 0.15323 -> 0.15528 mono. Adaptive range restores
the clipped tight-line information without that global-range penalty in this
clean six-source suite. It does not repair the remaining colour halos, lost
illustration shapes or incomplete source-matched noise texture. Keep the
matched codec opt-in; no default/table promotion or complete bleed fix is
claimed. Factors above 16 remain unsupported and fail explicitly.
Final focused adaptive/serpentine/nested-fold/grid/range suite: 58 tests passed,
plus compile and `git diff --check`. The verified 24-capture summary is
`tmp/v7-adaptive-chroma50-live/verified-summary.json`. Fresh routing inspection
confirms the temporary multichannel sink is removed and defaults remain `loop`
and `loop.monitor` (the original stereo sink currently reports 48 kHz).
Selector kernel timing on retained stereo guest positions: compiled median
1.66 us versus 348.36 us for the same kernel's Python reference, with unit
activity scale. This is a kernel-only microbenchmark, not a whole-codec
speedup; evidence is `tmp/v7-adaptive-chroma50-live/selector-kernel-timing.json`.

### Stereo chroma-detail allocation check (2026-10-10)

**Correction to the initial result:** the earlier live captures and the
conclusion drawn from them are invalid for assessing chroma detail. In
`NestedSliceWire.values()`, the stereo estimate was unpacked as `(base, _)`,
so the receiver scattered only base chroma coefficients and discarded the
detail leg even though it was transmitted. `prepared()` also had no remapped
detail indices for an experimental FoldGrid. The initial near-zero viewer
deltas therefore did not test the candidate's intended reconstruction. Those
captures remain preserved at `tmp/v7-chroma-detail-live-target30/` as rejected
evidence; do not use their measurements as a negative result.

Fixed the receiver to prepare FoldGrid mappings for both chroma legs and
scatter the estimated base and detail coefficients into each reconstructed
chroma spectrum using a compiled `scatter_pair` kernel. Out-of-grid positions
are explicitly skipped; invalid non-sentinel indices raise. The default path
continues to use the existing base-only scatter when the estimate has no
detail leg. Regression coverage runs the real `NestedSliceWire.values()` path
on a 120x100 luma / 60x50 chroma grid: transmitted detail coefficients are
present in both reconstructed planes, the one-channel M/S path retains its
signed detail interpretation, and changing the setting leaves reconstructed
luma equal within 1e-15. A separate default-path assertion checks exact
base-only spectrum construction. The compiled paired scatter measured 1.8 us
median versus 86.0 us for its equivalent Python reference (220 base plus 220
detail writes; kernel microbenchmark, not whole-frame timing).

The corrected matched live check used stereo-nested only, six source pairs
(coloured text, repository illustration, portrait, seeded RGB noise, weak
lines and tight lines), source index 30, 100x120 luma / 50x60 chroma, 96-kHz
Pulse channels 24/25, and the matched
`final-none-area-levelm1-serpentine-step025-exact-adaptive-view-dct-integrated`
path at both ends. Host level -1, step 0.25, exact inverse, adaptive guest
range, area source preparation, integrated viewer path, and no
dither/hold/smoothing/reconstruction were held constant. Twelve captures pinned
the viewer at index 30, confirmed 96 kHz, and reported zero input gaps and
decoder exceptions. Sender RGB and converted planes match within each source
pair. The fixed budget is 1,264 slots per channel, including 8 markers and 16
signature slots; 1,020 luma slots remain. Each chroma plane has 110 base
positions in the baseline and 220 distinct transmitted positions with detail
(base plus 110 riding detail positions at strength 0.35); neither luma nor
marker/signature allocation changes. Sender and receiver both use the opt-in
environment setting; it remains unsignalled and off by default.

| Source | Arm | Received Y/Cb/Cr RMS vs sender grid | Viewer RGB RMS vs resized source | Viewer RGB delta vs baseline |
|---|---|---:|---:|---:|
| Coloured text | baseline | 17.397 / 6.852 / 11.364 | 31.243 | — |
| Coloured text | chroma detail | 17.399 / 6.508 / 10.453 | 30.884 | 4.278 |
| Illustration | baseline | 23.648 / 20.275 / 20.717 | 49.861 | — |
| Illustration | chroma detail | 23.647 / 19.167 / 19.975 | 49.086 | 10.272 |
| Portrait | baseline | 7.947 / 3.912 / 6.086 | 14.424 | — |
| Portrait | chroma detail | 7.947 / 3.519 / 5.360 | 14.063 | 3.932 |
| RGB noise | baseline | 2.594 / 0.793 / 0.846 | 10.283 | — |
| RGB noise | chroma detail | 2.591 / 0.783 / 0.829 | 10.278 | 0.510 |
| Weak lines | baseline | 0.247 / 0.001 / 0.001 | 0.975 | — |
| Weak lines | chroma detail | 0.247 / 0.001 / 0.001 | 0.976 | 0.128 |
| Tight lines | baseline | 1.107 / 0.001 / 0.001 | 3.870 | — |
| Tight lines | chroma detail | 1.106 / 0.002 / 0.003 | 3.879 | 0.265 |

The corrected captures show lower Cb/Cr error for the portrait and illustration,
with smaller/mixed changes on the other sources. Whole-viewer RGB changes are
not a pure chroma measure because the live RGB conversion couples the planes;
visual comparison sheets were inspected. This supports recovery of the extra
transmitted legs, but does not establish a generally better image or justify
production promotion. No mono inference, tape or hardware claim is made.
Evidence, original RGB sources, captures, allocation manifests, measurements
and inspected viewer sheets are in
`tmp/v7-chroma-detail-restored-live/`; the original target-30 captures are
retained separately as noted above. The dedicated runners are
`tmp/v7_chroma_detail_live.py` and `tmp/v7_chroma_detail_report.py`. Defaults
and production tables remain unchanged.

Supervisor review of the restored-detail comparison: all twelve RGB captures
were inspected. Cb/Cr RMS improves on all four colour sources (the monochrome
line controls only show tiny added chroma noise). Portrait improvement is
3.9120 -> 3.5187 Cb and 6.0858 -> 5.3602 Cr; coloured text improves
6.8522 -> 6.5077 and 11.3640 -> 10.4534. Luma remains effectively unchanged;
the text is still faint and natural texture recovery remains limited. Thus
the receive-path bug is fixed and additional colour observations are useful,
but this is not a complete bleed/fidelity correction.

The old top-level harness manifest copied an obsolete 988-luma count. Actual
per-capture allocation is 1,020 (1,264 minus 8 markers, 16 signature slots,
and 2x110 colour slots). The summary and runner were corrected; the original
summary is preserved as `manifest-original-top-level-count.json`. Supervisor
focused slices/nested/grid/adaptive/serpentine checks pass 68/68; diff checks
pass. A paired-scatter microbenchmark on actual 50x60 index maps measured
1.78 us compiled versus 1.47 us for an equivalent NumPy assignment reference;
no receiver speedup is claimed. The restored information is the purpose of
this correction. Timing evidence is `tmp/v7-chroma-detail-restored-live/scatter-timing.json`.

### Combined chroma-detail and legal luma-range live comparison (2026-10-10)

Follow-up combines the corrected stereo chroma scatter with the compiled
16-pass luma-range solver over continuous host quantization cells. Both live arms use exact adaptive
serpentine, fixed host level -1, step factor .25, area-source preparation,
100x120 luma and 50x60 chroma, and the integrated DCT viewer. Chroma detail is
enabled at both ends in both arms: 220 transmitted positions per Cb/Cr plane
(110 base plus 110 riding detail), with the same fixed wire allocation. The
candidate additionally enables host-bin range reconstruction; no source image,
white mask, learned prior or smoothness objective is supplied to the decoder.
Sender and receiver traces confirm pilot-selected factor 1 on five sources;
tight lines use factor 4. The static guest-table multiplier remains 1.

Six original RGB sources completed as twelve target-30 captures over the live
96-kHz PortAudio/Pulse route, picture channels 24/25. Sender traces confirm
96 kHz/25 channels, receiver logs confirm 96-kHz capture, and all captures have
zero input gaps and decoder exceptions. Actual RGB input matches each source.
The temporary multichannel sink was unloaded; fresh routing shows only the
default stereo `loop`/`loop.monitor` at 48 kHz. This is software-route evidence,
not tape or hardware validation.

Y/Cb/Cr and source-dark-region Y RMS (8-bit codes) from the actual packet-30
grid:

| Source | Y RMS baseline -> range16 | Dark-region Y RMS baseline -> range16 | Cb/Cr RMS (unchanged) |
|---|---:|---:|---:|
| Coloured text | 17.399 -> 11.073 | 37.421 -> 25.667 | 6.508 / 10.453 |
| Portrait | 7.947 -> 7.875 | 7.600 -> 7.578 | 3.519 / 5.360 |
| Illustration | 23.647 -> 22.924 | 23.459 -> 23.051 | 19.167 / 19.975 |
| RGB noise | 2.591 -> 1.998 | 2.829 -> 2.425 | .783 / .829 |
| Weak lines | .247 -> .247 | .247 -> .247 | .0014 / .0015 |
| Tight lines | 1.106 -> 1.106 | 1.106 -> 1.106 | .0017 / .0028 |

Actual four-panel sheets (original RGB, sender RGB grid, and both actual live
viewer images) were inspected. Text strokes are clearer, but remain faint and
background texture remains. Portrait change is negligible; illustration
cleanup is slight, with colour/detail loss still obvious. The fine-line sources
are unchanged because their decoded luma was already within the legal range.
RGB-noise matched gain/correlation improves .2081/.2788 -> .2362/.3507, while
received patch standard deviation decreases 1.7761 -> 1.6019 (source 2.3789),
so texture is still substantially attenuated. Do not describe this as a full
fidelity or bleed fix.

Blank-region source-grid RMS improves text 11.720 -> 5.185 and RGB noise
2.307 -> 1.340; text samples darkened by more than five codes fall 2330 -> 705.
The isolated-peak check is retained: maximum darkening improves text 98.0 ->
78.7 and noise 22.7 -> 14.1, but worsens illustration 112.0 -> 113.8 and
portrait 10.4 -> 11.8 codes. Those residual peaks remain visible in the actual
source/viewer evidence; cleaner aggregate RMS does not erase them.

Packet-30 array attribution confirms all carried guests, plain hosts and riding
detail remain exactly fixed; host-cell excess is zero against the measured
half-cell limit (maximum host movement .0272, maximum allowed .0817). The
canonical legal luma bound is .8. Range objective falls 13.998 -> .319 for text,
2.449 -> .019 for illustration and .503 -> .068 for RGB noise; it is zero
before and after for both line sources. This validates the bounded operation,
not a unique reconstruction of omitted image detail.

Evidence and report artifacts are under `tmp/v7-combined-range16-live/`:
`COMBINED_REPORT.md`, `REPORT.md`, `combined-measurements.json`,
`range-attribution.json`, `chroma-allocation.json`, six `*-inline.png` sheets,
and each capture's actual `viewer-picture.png`, packet and sender/receiver logs.
The corrected wave report records 12/12 captures, zero gaps/exceptions, and
the matched actual waveform captures. No production defaults or tables were
changed.

### Persisted matched fidelity options: public adapter reproduction completed

The experimental launcher exposes `--chroma-detail`, `--luma-range-passes`
and `--range-host-cells`, alongside the existing adaptive serpentine switches.
Chroma configuration is selected before importing the slice codec. The legal
range adapter now lives in `tools/v7_range_codec.py`; the gitignored probe is
a compatibility shim. Range reconstruction requires the serpentine mapping;
host-cell room uses the decoded host ladder level, not source index or the
adaptive pilot row. No defaults are changed.

Matched common flags (use identical table and codec configuration at both ends):

```text
--tables tmp/v7-chroma50-live-v15/chroma50.npz
--mapping serpentine --adaptive-guest-range --step-factor 0.25 --exact-inverse
--chroma-detail --luma-range-passes 16 --range-host-cells
```

Supervisor completed actual live public-adapter reproduction on coloured text
and RGB noise using the established 96-kHz Pulse channels 24/25 harness and
the same explicitly documented source/waveform/viewer controls. Both received
packet-30 arrays are **bit-identical** to the corresponding prior probe
captures (maximum and RMS differences both zero); sender conversion arrays
are also identical. Viewers are pinned, with zero gaps and exceptions.
Evidence and actual live before/after RGB sheets are in
`tmp/v7-combined-public-live/reproduction.json` and each source's
`public-reproduction.png`.

An initial agent refusal incorrectly applied the routine stereo-loopback rule
to this explicitly scoped V7 experiment. Repository instructions do not ban
96 kHz. The established temporary multichannel harness supplies this route
and restores `loop`/`loop.monitor` afterward. The report script initially
looked for a missing pinning field; it now verifies the receiver's actual
pinning log and reused the completed first capture rather than overwriting it.
Final supervisor checks: 73 focused range/grid/slices/adaptive/serpentine/nested
tests passed, Python compilation passed, `git diff --check` passed, and public
help plus invalid-mapping rejection were checked before audio setup. Fresh
routing confirms only the original stereo `loop` / `loop.monitor` remains.

### Last-pushed stock-code live comparison (2026-10-10)

Compared commit `04d1fb2e7365c4f385b34218675b12af06ed4838` against the
retained experimental range-16 captures on six actual RGB sources. All runs
used the supported `stereo-nested` sender selection at both code versions;
the pushed GUI's aspect-fold-500 recommendation was not used. Sender and
receiver were launched from a detached clean worktree at that commit. The
instrumentation only routes PortAudio channels and captures the actual input
RGB/native viewer; the pushed sender's default conversion and codec path were
left enabled. The sender log identifies the imported module as the clean
worktree's `tools/v7_live.py`. Sender and receiver startup report 96 kHz,
PortAudio uses the existing temporary 25-channel 96-kHz harness route on
channels 24/25, and the receiver viewer capture is pinned to source index 30.
The route was unloaded after captures; `loop` / `loop.monitor` were restored.

For coloured text, portrait, illustration, RGB noise, weak lines and tight
lines, both the pushed sender input RGB and the retained experiment's RGB input
are pixel-identical to the original PNG. All six pushed viewers published
frames and have actual native-viewer screenshots. Stock sender input arrays
are the stock DCT conversion (11,520 values; captured coefficient input is
7,680 values), not the experiment's direct 100x120 RGB grid. These source-grid
and preprocessing differences are retained explicitly in the provenance;
the six-panel sheets show each input, both sender-grid views and the actual
live viewer pictures. The experimental arms additionally use 100x120 luma,
50x60 chroma, source-area preparation and their specified waveform/range-16
controls. This is a code-version comparison of each recorded pipeline, not an
isolated range-16 effect estimate.

Evidence: `tmp/v7-pushed-baseline-comparisons/` contains the six
`*-live-comparison.png` sheets, unmodified native viewer screenshots and
picture crops, source RGB/converted values, sent coefficients, sender and
receiver logs, route snapshots, and `comparison-provenance.json`. The live
code worktree is `tmp/v7-pushed-live-worktree/`, detached at the commit above.
The source/evidence scripts are local gitignored harness artifacts. No
commit/push was made; the main worktree's pre-existing user changes were
preserved.
