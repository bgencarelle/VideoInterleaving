import time
import os
import psutil
import socket
import platform
import threading
from collections import deque
from math import log2

# --- DATA STORE ---
monitor_data = {
    "index": 0,
    "displayed": 0,
    "delta": 0,
    "mode": "",
    "target_fps": 0,   # the pictures a second this mode should reach
    "fps": 0,          # new pictures a second (scope: trace passes a second)
    "loop_fps": 0,     # display loop iterations a second
    "fifo_depth": 0,
    "staleness_ms": 0,
    "comp_slope": 0,
    "latency_state": "unknown",
    # Folder selection probes
    "main_folder": 0,
    "float_folder": 0,
    "rand_mult": 0,
    "main_folder_count": 0,
    "float_folder_count": 0,
    "successful_frame": False,
    "fifo_miss_count": 0,
    "last_fifo_miss": -1,
    "main_covered": "0/0",
    "float_covered": "0/0",
    "main_entropy": "0.00",
    "float_entropy": "0.00",
    "main_samples": 0,
    "float_samples": 0,
    # System diagnostics
    "cpu_percent": 0,
    "cpu_per_core": [],
    "mem_used": "0 MB",
    "mem_total": "0 MB",
    "script_uptime": "0d 00:00:00",
    "machine_uptime": "0d 00:00:00",
    "load_avg": "0.0, 0.0, 0.0",
    "disk_root": "0%",
    "threads": 0,
    "proc_count": 0,
    "python_mem_mb": "0 MB",
    "hostname": socket.gethostname(),
    "platform": platform.platform(),
    # Error tracking
    "failed_load_count": 0,
    "failed_indices": "",
    "last_error": "",
    "last_http_crash": "",
}

HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <title>Interleaving Project Live Playback Monitor</title>
  <style>
    :root {
      --page: #0d0d0d; --surface: #191919; --hairline: rgba(255,255,255,.10);
      --grid: #303030; --axis: #474747;
      --ink: #efefef; --ink-2: #9c9c9c;
      --brand: #53c556; --line: #0aac23;
      --good: #0aac23; --warning: #fbb315; --serious: #f18a59; --critical: #dc3c3d;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 1.25rem; background: var(--page); color: var(--ink);
      font: 14px/1.45 var(--mono); }
    a { color: var(--brand); }
    header { display: flex; flex-wrap: wrap; align-items: baseline; gap: .5rem 1rem;
      margin-bottom: 1rem; }
    h1 { margin: 0; font-size: 1.25rem; color: var(--brand); }
    .context { color: var(--ink-2); }
    .pill { display: inline-flex; align-items: center; gap: .35em; padding: .1em .6em;
      border-radius: 999px; font-weight: 600; white-space: nowrap; }
    .pill.good { background: var(--good); color: #fff; }
    .pill.warning { background: var(--warning); color: #0b0b0b; }
    .pill.serious { background: var(--serious); color: #fff; }
    .pill.critical { background: var(--critical); color: #fff; }
    .pill.quiet { background: var(--grid); color: var(--ink); }
    #connection { margin-left: auto; }

    .tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: .75rem; margin-bottom: .75rem; }
    .tile, .card { background: var(--surface); border: 1px solid var(--hairline);
      border-radius: 8px; padding: .8rem .9rem; min-width: 0; }
    .tile .label { color: var(--ink-2); }
    .tile .value { font-size: 1.9rem; font-weight: 600; font-variant-numeric: tabular-nums;
      line-height: 1.2; margin: .15rem 0; }
    .tile .sub { color: var(--ink-2); min-height: 1.45em; }
    .tile.hero .value { font-size: 2.6rem; }

    .card h2 { margin: 0 0 .6rem; font-size: 1rem; color: var(--brand); }
    .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: .75rem; margin-top: .75rem; }
    dl { display: grid; grid-template-columns: max-content 1fr; gap: .2rem 1rem; margin: 0; }
    dt { color: var(--ink-2); }
    dd { margin: 0; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }

    /* Sparkline */
    #trend-card { position: relative; }
    #trend { display: block; width: 100%; height: 120px; touch-action: none; }
    #trend .grid { stroke: var(--grid); stroke-width: 1; }
    #trend .target { stroke: var(--ink-2); stroke-width: 1; stroke-dasharray: 4 4; }
    #trend .series { fill: none; stroke: var(--line); stroke-width: 2;
      stroke-linejoin: round; stroke-linecap: round; }
    #trend .cross { stroke: var(--axis); stroke-width: 1; }
    #trend .dot { fill: var(--line); stroke: var(--surface); stroke-width: 2; }
    #trend text { fill: var(--ink-2); font: 11px var(--mono); }
    #tooltip { position: absolute; pointer-events: none; background: #262626;
      border: 1px solid var(--hairline); border-radius: 6px; padding: .25rem .5rem;
      white-space: nowrap; display: none; }
    .trend-head { display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }

    /* Meters: name, bar, figure */
    .meters { display: grid; grid-template-columns: max-content 1fr 4.5em; gap: .35rem .6rem;
      align-items: center; margin: .2rem 0 .8rem; }
    .meters .name { color: var(--ink-2); }
    .meters .figure { text-align: right; font-variant-numeric: tabular-nums; }
    .bar { height: 8px; border-radius: 4px; background: var(--grid); overflow: hidden; }
    .bar > span { display: block; height: 100%; border-radius: 4px; background: var(--line); }
    .bar > span.warning { background: var(--warning); }
    .bar > span.critical { background: var(--critical); }

    details summary { cursor: pointer; color: var(--brand); font-weight: 600; }
    table { border-collapse: collapse; width: 100%; margin-top: .6rem; }
    td { padding: .15rem .5rem .15rem 0; border-bottom: 1px solid var(--grid);
      vertical-align: top; overflow-wrap: anywhere; }
    td:first-child { color: var(--ink-2); white-space: nowrap; }
    .empty { color: var(--ink-2); }

    @media (max-width: 760px), (pointer: coarse) {
      body { padding: .75rem; }
      .tile .value { font-size: 1.6rem; }
      .tile.hero .value { font-size: 2.2rem; }
    }
  </style>
</head>
<body>
  <header>
    <h1>Interleaving Project Live Playback Monitor</h1>
    <span class="context" id="context">connecting…</span>
    <span class="pill quiet" id="connection" role="status">● Connecting</span>
  </header>

  <section class="tiles" aria-label="Headline figures">
    <div class="tile hero">
      <div class="label">Pictures per second</div>
      <div class="value" id="t-fps">–</div>
      <div class="sub"><span id="t-fps-status"></span> <span id="t-fps-target"></span></div>
    </div>
    <div class="tile">
      <div class="label">Loop rate</div>
      <div class="value" id="t-loop">–</div>
      <div class="sub">iterations a second</div>
    </div>
    <div class="tile">
      <div class="label">Picture misses</div>
      <div class="value" id="t-miss">–</div>
      <div class="sub" id="t-miss-sub"></div>
    </div>
    <div class="tile">
      <div class="label">Since last picture</div>
      <div class="value" id="t-stale">–</div>
      <div class="sub">milliseconds</div>
    </div>
    <div class="tile">
      <div class="label">Failed loads</div>
      <div class="value" id="t-failed">–</div>
      <div class="sub"><a href="log">click for error log</a></div>
    </div>
  </section>

  <section class="card" id="trend-card" aria-label="Pictures per second, last 60 seconds">
    <div class="trend-head">
      <h2>Pictures per second, last 60 s</h2>
      <span class="context" id="trend-range"></span>
    </div>
    <svg id="trend" role="img" aria-label="Pictures per second over the last minute"></svg>
    <div id="tooltip"></div>
  </section>

  <div class="cards">
    <section class="card">
      <h2>Playback</h2>
      <dl id="playback"></dl>
    </section>
    <section class="card">
      <h2>Folders</h2>
      <dl id="folders"></dl>
    </section>
    <section class="card">
      <h2>System</h2>
      <div class="meters" id="system-meters"></div>
      <dl id="system"></dl>
    </section>
    <section class="card">
      <h2>Errors</h2>
      <dl id="errors"></dl>
    </section>

  </div>

  <section class="card" style="margin-top:.75rem">
    <details open>
      <summary>All fields</summary>
      <table><tbody id="all-fields"></tbody></table>
    </details>
  </section>

  <script>
    const POLL_MS = 100, HISTORY_S = 60, STALE_MS = 3000;
    const $ = id => document.getElementById(id);
    const history = [];                 // {t: ms, fps: number}
    let lastOk = 0, lastData = null;

    const esc = v => String(v).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
    const num = v => { const n = parseFloat(v); return Number.isFinite(n) ? n : null; };
    const fmt = (v, digits = 1) => { const n = num(v); return n === null ? '–' : n.toFixed(digits); };
    const show = v => (v === '' || v === null || v === undefined) ? '<span class="empty">none</span>' : esc(v);

    function rows(el, pairs) {
      el.innerHTML = pairs.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join('');
    }

    // Status: icon + label, never colour alone.
    function rateStatus(fps, target, staleMs) {
      if (staleMs !== null && staleMs > STALE_MS) return ['critical', '✕ Stalled'];
      if (!target || fps === null) return null;
      const ratio = fps / target;
      if (ratio >= 0.95) return ['good', '✓ On target'];
      if (ratio >= 0.8) return ['warning', '▲ Below target'];
      return ['critical', '▼ Well below target'];
    }

    function meter(name, percent, figure) {
      const p = Math.max(0, Math.min(100, percent || 0));
      const level = p >= 90 ? 'critical' : p >= 70 ? 'warning' : '';
      return `<span class="name">${esc(name)}</span>` +
        `<span class="bar" role="meter" aria-label="${esc(name)}" aria-valuenow="${p.toFixed(0)}" aria-valuemin="0" aria-valuemax="100"><span class="${level}" style="width:${p}%"></span></span>` +
        `<span class="figure">${esc(figure)}</span>`;
    }

    function render(d) {
      lastData = d;
      const fps = num(d.fps), target = num(d.target_fps), stale = num(d.staleness_ms);
      $('context').textContent = [d.hostname, d.mode, d.script_uptime && ('up ' + d.script_uptime)]
        .filter(Boolean).join(' · ');

      $('t-fps').textContent = fmt(d.fps);
      $('t-fps-target').textContent = target ? `target ${fmt(target, target % 1 ? 1 : 0)}` : '';
      const status = rateStatus(fps, target, stale);
      $('t-fps-status').innerHTML = status ? `<span class="pill ${status[0]}">${status[1]}</span>` : '';
      $('t-loop').textContent = fmt(d.loop_fps);
      $('t-miss').textContent = d.fifo_miss_count ?? '–';
      $('t-miss-sub').textContent = num(d.last_fifo_miss) >= 0 ? `last at picture ${d.last_fifo_miss}` : 'none yet';
      $('t-stale').textContent = d.staleness_ms ?? '–';
      $('t-failed').textContent = d.failed_load_count ?? '–';

      rows($('playback'), [
        ['index', show(d.index)], ['displayed', show(d.displayed)], ['delta', show(d.delta)],
        ['buffered pictures', show(d.fifo_depth)], ['latency', show(d.latency_state)],
        ['compensation slope', show(d.comp_slope)],
        ['last frame shown', d.successful_frame ? 'yes' : 'no'],
      ]);
      rows($('folders'), [
        ['main folder', `${show(d.main_folder)} of ${show(d.main_folder_count)}`],
        ['float folder', `${show(d.float_folder)} of ${show(d.float_folder_count)}`],
        ['random multiplier', show(d.rand_mult)],
        ['main visited', show(d.main_covered)], ['float visited', show(d.float_covered)],
        ['main spread (entropy)', show(d.main_entropy)], ['float spread (entropy)', show(d.float_entropy)],
        ['samples (main / float)', `${show(d.main_samples)} / ${show(d.float_samples)}`],
      ]);

      const cores = Array.isArray(d.cpu_per_core) ? d.cpu_per_core : [];
      const used = num(d.mem_used), total = num(d.mem_total), disk = num(d.disk_root);
      let meters = meter('CPU', num(d.cpu_percent), fmt(d.cpu_percent, 0) + '%');
      cores.forEach((c, i) => { meters += meter(`core ${i}`, num(c), String(c)); });
      if (used !== null && total) meters += meter('memory', 100 * used / total, `${(100 * used / total).toFixed(0)}%`);
      if (disk !== null) meters += meter('disk /', disk, `${disk.toFixed(0)}%`);
      $('system-meters').innerHTML = meters;
      rows($('system'), [
        ['memory', `${show(d.mem_used)} of ${show(d.mem_total)}`], ['load average', show(d.load_avg)],
        ['app memory', show(d.python_mem_mb)], ['threads', show(d.threads)], ['processes', show(d.proc_count)],
        ['machine up', show(d.machine_uptime)], ['platform', show(d.platform)],
      ]);
      rows($('errors'), [
        ['failed loads', show(d.failed_load_count)], ['failed pictures', show(d.failed_indices)],
        ['last error', show(d.last_error)], ['last web crash', show(d.last_http_crash)],
      ]);

      $('all-fields').innerHTML = Object.entries(d).map(([k, v]) =>
        `<tr><td>${esc(k)}:</td><td>${esc(v)}</td></tr>`).join('');   // raw, as the old list showed it
    }

    // --- Sparkline: one series, dashed target line, hover/tap readout ---
    const svg = $('trend'), tip = $('tooltip');
    let geometry = null, hoverAt = null;     // hoverAt: clientX while hovering

    function drawTrend() {
      const w = svg.clientWidth || 600, h = svg.clientHeight || 120;
      const pad = {l: 30, r: 8, t: 8, b: 16};
      const now = Date.now();
      const target = lastData ? num(lastData.target_fps) : null;
      const top = Math.max(5, (target || 0) * 1.25, ...history.map(p => p.fps));
      const x = t => pad.l + (w - pad.l - pad.r) * (1 - (now - t) / (HISTORY_S * 1000));
      const y = v => pad.t + (h - pad.t - pad.b) * (1 - v / top);
      geometry = {x, y, now, pad, w, h};
      let out = `<line class="grid" x1="${pad.l}" x2="${w - pad.r}" y1="${y(0)}" y2="${y(0)}"/>` +
        `<text x="${pad.l - 4}" y="${y(0) + 4}" text-anchor="end">0</text>` +
        `<text x="${pad.l}" y="${h - 2}">60 s ago</text>` +
        `<text x="${w - pad.r}" y="${h - 2}" text-anchor="end">now</text>`;
      if (target) out += `<line class="target" x1="${pad.l}" x2="${w - pad.r}" y1="${y(target)}" y2="${y(target)}"/>` +
        `<text x="${pad.l - 4}" y="${y(target) + 4}" text-anchor="end">${fmt(target, 0)}</text>`;
      if (history.length > 1) out += `<polyline class="series" points="${history.map(p => `${x(p.t).toFixed(1)},${y(p.fps).toFixed(1)}`).join(' ')}"/>`;
      svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
      svg.innerHTML = out + '<g id="hover"></g>';
      if (hoverAt !== null) showHover();
      if (history.length) {
        const values = history.map(p => p.fps);
        $('trend-range').textContent = `low ${Math.min(...values).toFixed(1)} · high ${Math.max(...values).toFixed(1)}`;
      }
    }

    function hover(event) { hoverAt = event.clientX; showHover(); }
    function showHover() {
      if (!geometry || !history.length) return;
      const r = svg.getBoundingClientRect();
      const px = (hoverAt - r.left) * (geometry.w / r.width);
      let best = history[0];
      for (const p of history) if (Math.abs(geometry.x(p.t) - px) < Math.abs(geometry.x(best.t) - px)) best = p;
      const bx = geometry.x(best.t), by = geometry.y(best.fps);
      svg.querySelector('#hover').innerHTML =
        `<line class="cross" x1="${bx}" x2="${bx}" y1="${geometry.pad.t}" y2="${geometry.h - geometry.pad.b}"/>` +
        `<circle class="dot" cx="${bx}" cy="${by}" r="4"/>`;
      const ago = Math.round((Date.now() - best.t) / 1000);
      tip.textContent = `${best.fps.toFixed(1)} pictures/s · ${ago ? ago + ' s ago' : 'now'}`;
      tip.style.display = 'block';
      const left = Math.min(Math.max(0, bx * r.width / geometry.w - tip.offsetWidth / 2),
                            svg.parentElement.clientWidth - tip.offsetWidth);
      tip.style.left = left + 'px';
      tip.style.top = (svg.offsetTop - tip.offsetHeight - 4) + 'px';
    }
    function unhover() { hoverAt = null; tip.style.display = 'none'; const g = svg.querySelector('#hover'); if (g) g.innerHTML = ''; }
    svg.addEventListener('pointermove', hover);
    svg.addEventListener('pointerdown', hover);
    // A lifted finger also "leaves": keep a tapped readout until the next tap elsewhere.
    svg.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') unhover(); });
    document.addEventListener('pointerdown', e => { if (!svg.contains(e.target)) unhover(); });

    function setConnection(ok) {
      const el = $('connection');
      if (ok) { el.className = 'pill good'; el.textContent = '● Live'; return; }
      const secs = lastOk ? Math.round((Date.now() - lastOk) / 1000) : null;
      el.className = 'pill critical';
      el.textContent = secs === null ? '✕ No data' : `✕ No data for ${secs} s`;
    }

    async function poll() {
      try {
        const r = await fetch('data', {cache: 'no-store'});
        if (!r.ok) throw Error(r.status);
        const d = await r.json();
        lastOk = Date.now();
        const fps = num(d.fps);
        if (fps !== null) history.push({t: lastOk, fps});
        while (history.length && history[0].t < lastOk - HISTORY_S * 1000) history.shift();
        render(d);
        setConnection(true);
      } catch (e) {
        setConnection(false);
      }
      drawTrend();
    }

    document.addEventListener('DOMContentLoaded', () => {
      poll();
      setInterval(poll, POLL_MS);
      addEventListener('resize', drawTrend);
    });
  </script>
</body>
</html>
"""

def _entropy(counts):
    """
    Calculate normalized Shannon entropy for folder selection distribution.
    
    Normalizes by the maximum achievable entropy for ALL available folders,
    not just the folders that have been used. This measures randomness across
    the full set of available folders and shows progress toward using all folders.
    
    Returns a value between 0.0 (completely ordered or few folders used) and 1.0
    (maximally random across all available folders).
    
    - Early in run: Low entropy (few folders used)
    - Mid run: Increasing entropy (more folders used)
    - Late run: High entropy (all folders used randomly)
    """
    tot = sum(counts)
    if tot == 0:
        return 0.0
    
    n = len(counts)  # Total folders available
    if n <= 1:
        return 0.0
    
    # Calculate raw Shannon entropy (only sum over non-zero bins)
    h = -sum((c / tot) * log2(c / tot) for c in counts if c > 0)
    
    # Normalize by maximum entropy for ALL folders
    # This measures randomness across the full set of available folders
    max_h = log2(n)
    
    return h / max_h if max_h > 0 else 0.0

# Call this from image_display.py
def start_monitor():
    # Just returns the updater class.
    # The SERVER is now started by web_service.py
    return MonitorUpdater()

class MonitorUpdater:
    def __init__(self):
        self.last_success_time = time.monotonic()
        self.comp_history = deque(maxlen=30)
        self.failed_indices = deque(maxlen=20)
        self.failed_load_count = 0
        self.script_start_time = time.monotonic()
        self.last_heavy_update = 0
        self.heavy_interval = 5.0
        self.sys_stats_interval = 6.0
        self.last_sys_stats_time = 0
        self.cached_sys_stats = {}
        self.cpu_per_core_history = deque(maxlen=5)
        self.main_counts = None
        self.float_counts = None

    @staticmethod
    def _fmt_duration(secs):
        d, rem = divmod(int(secs), 86400)
        h, rem = divmod(rem, 3600)
        m, s = divmod(rem, 60)
        return f"{d}d {h:02}:{m:02}:{s:02}"

    def record_load_error(self, index, err):
        self.failed_load_count += 1
        self.failed_indices.append(index)
        monitor_data.update({
            'failed_load_count': self.failed_load_count,
            'failed_indices': ','.join(map(str, self.failed_indices)),
            'last_error': str(err)
        })

    def set_context(self, *, mode, target_fps):
        """What is running, and the pictures/s it should reach."""
        monitor_data['mode'] = str(mode)
        monitor_data['target_fps'] = round(float(target_fps or 0), 2)

    def update(self, payload):
        # ... (Identical update logic as previous versions) ...
        # Copied for completeness
        now = time.monotonic()
        if payload.get('successful_frame', False):
            self.last_success_time = now

        idx = payload.get('index', 0)
        displayed = payload.get('displayed', 0)
        delta = idx - displayed
        fps = payload.get('fps', 0)
        loop_fps = payload.get('loop_fps', monitor_data['loop_fps'])
        fifo_depth = payload.get('fifo_depth', monitor_data['fifo_depth'])
        succ = payload.get('successful_frame', False)
        mf = payload.get('main_folder', monitor_data['main_folder'])
        ff = payload.get('float_folder', monitor_data['float_folder'])
        rm = payload.get('rand_mult', monitor_data['rand_mult'])
        mfc = payload.get('main_folder_count', monitor_data['main_folder_count'])
        ffc = payload.get('float_folder_count', monitor_data['float_folder_count'])
        fmc = payload.get('fifo_miss_count', monitor_data['fifo_miss_count'])
        lfm = payload.get('last_fifo_miss', monitor_data['last_fifo_miss'])

        if mfc and self.main_counts is None:
            self.main_counts = [0] * mfc
        if ffc and self.float_counts is None:
            self.float_counts = [0] * ffc
        if self.main_counts and 0 <= mf < len(self.main_counts):
            self.main_counts[mf] += 1
        if self.float_counts and 0 <= ff < len(self.float_counts):
            self.float_counts[ff] += 1

        monitor_data.update({
            'index': idx,
            'displayed': displayed,
            'delta': delta,
            'fps': f"{fps:.1f}" if isinstance(fps, float) else fps,
            'loop_fps': f"{loop_fps:.1f}" if isinstance(loop_fps, float) else loop_fps,
            'fifo_depth': fifo_depth,
            'staleness_ms': f"{(now - self.last_success_time) * 1000:.0f}",
            'main_folder': mf,
            'float_folder': ff,
            'rand_mult': rm,
            'main_folder_count': mfc,
            'float_folder_count': ffc,
            'successful_frame': succ,
            'fifo_miss_count': fmc,
            'last_fifo_miss': lfm,
        })

        self.comp_history.append(delta)
        if len(self.comp_history) > 1:
            monitor_data['comp_slope'] = self.comp_history[-1] - self.comp_history[0]

        if abs(delta) <= 1:
            monitor_data['latency_state'] = 'Delta synced'
        elif delta < -1:
            monitor_data['latency_state'] = 'Delta ahead'
        else:
            monitor_data['latency_state'] = 'Delta behind'

        if now - self.last_heavy_update >= self.heavy_interval:
            if now - self.last_sys_stats_time >= self.sys_stats_interval:
                try:
                    vm = psutil.virtual_memory()
                    du = psutil.disk_usage('/')
                    upt_sec = time.time() - psutil.boot_time()
                    load = os.getloadavg() if hasattr(os, 'getloadavg') else (0.0, 0.0, 0.0)
                    proc = psutil.Process(os.getpid())
                    self.cached_sys_stats = {
                        'mem_used': f"{vm.used // (1024**2)} MB",
                        'mem_total': f"{vm.total // (1024**2)} MB",
                        'machine_uptime': self._fmt_duration(upt_sec),
                        'load_avg': ', '.join(f"{x:.2f}" for x in load),
                        'disk_root': f"{du.percent}%",
                        'threads': threading.active_count(),
                        'proc_count': len(psutil.pids()),
                        'python_mem_mb': f"{proc.memory_info().rss // (1024**2)} MB",
                    }
                except Exception:
                    pass
                self.last_sys_stats_time = now

            try:
                self.cpu_per_core_history.append(psutil.cpu_percent(percpu=True))
                cores = [sum(c) / len(self.cpu_per_core_history) for c in zip(*self.cpu_per_core_history)]
                avg_cpu = sum(cores) / len(cores)
            except Exception:
                cores, avg_cpu = [], 0.0

            monitor_data.update({
                **self.cached_sys_stats,
                'cpu_percent': avg_cpu,
                'cpu_per_core': [f"{p:.1f}%" for p in cores],
                'script_uptime': self._fmt_duration(now - self.script_start_time),
            })

            if self.main_counts:
                cov = sum(1 for c in self.main_counts if c)
                tot = len(self.main_counts)
                monitor_data.update({
                    'main_covered': f"{cov}/{tot}",
                    'main_entropy': f"{_entropy(self.main_counts):.2f}",
                    'main_samples': sum(self.main_counts),
                })
            if self.float_counts:
                cov = sum(1 for c in self.float_counts if c)
                tot = len(self.float_counts)
                monitor_data.update({
                    'float_covered': f"{cov}/{tot}",
                    'float_entropy': f"{_entropy(self.float_counts):.2f}",
                    'float_samples': sum(self.float_counts),
                })

            self.last_heavy_update = now

        return monitor_data