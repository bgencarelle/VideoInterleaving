    // ------------------------------------------------- sound for your scope
    // The server draws every sweep, in the chosen mode, with the same code as
    // for its own sound card, and sends the samples. This page only plays
    // them: 60 sweeps a second at 48 kHz, whether or not it is in front.
    const SOUND_RATE = 48000;
    let actx = null, worklet = null, localRunning = false;
    const localOutputSel = document.getElementById("local-output-mode");
    let localOutputTouched = false;

    if (localOutputSel) {
      localOutputSel.addEventListener("change", () => {
        localOutputTouched = true;
        if (!localRunning) {
          document.getElementById("local-status").textContent =
            localOutputSel.value === "x"
              ? "Ready: X-only mono signal for a single-input Y-T scope."
              : "Ready: stereo XY signal (left=X, right=Y).";
        }
      });
    }

    // The page's Y-T mode: one channel carries the picture. In
    // stereo that is the right one, with time on the left, so XY works too.
    function ytPage() {
      return typeof modeSel !== "undefined" && modeSel.value === "yt";
    }

    function syncLocalOutputMode(data) {
      if (!localOutputTouched && !localRunning && localOutputSel
          && (ytPage() || data.scope_x_only !== undefined))
        localOutputSel.value = ytPage() || data.scope_x_only ? "x" : "xy";
    }

    const WORKLET_SRC = `
      class ScopeOut extends AudioWorkletProcessor {
        constructor(){ super();
          this.queue=[]; this.now=null; this.before=null; this.pos=0;
          this.need=6;                 // sweeps to have waiting before playing
          this.fresh=0; this.held=0; this.said=0;
          this.port.onmessage = e => {
            if(e.data==="restart"){ this.queue=[]; return; }
            this.queue.push(e.data);
            // Late sweeps are dropped in pairs, so the picture stays live and
            // the order of its two halves is kept.
            while(this.queue.length>14) this.queue.splice(0,2);
          }; }
        step(){
          if(this.queue.length>=this.need){
            this.need=1; this.before=this.now; this.now=this.queue.shift(); this.fresh++;
          } else if(this.now){         // nothing came in time: hold the picture
            this.need=4; this.held++;
            if(this.before) [this.now,this.before]=[this.before,this.now];
          }
        }
        process(_i, outputs){
          const out=outputs[0], channels=out.length;
          for(let k=0;k<out[0].length;k++){
            if(!this.now || this.pos*channels>=this.now.length){ this.pos=0; this.step(); }
            for(let c=0;c<channels;c++)
              out[c][k]=this.now ? this.now[this.pos*channels+c] : 0;
            if(this.now) this.pos++;
          }
          if((this.said+=out[0].length)>=sampleRate){
            this.port.postMessage({fresh:this.fresh, held:this.held});
            this.said=this.fresh=this.held=0;
          }
          return true;
        }
      }
      registerProcessor('scope-out', ScopeOut);
    `;

    function setStatus(text) {
      document.getElementById("local-status").textContent = text;
    }

    function showSound({fresh, held}) {
      if (!localRunning || !actx) return;
      const signal = localOutputSel && localOutputSel.value === "x"
        ? "X-only mono" : "Stereo XY";
      setStatus(`${signal} at ${actx.sampleRate} Hz \u2014 ${fresh} live sweeps a second`
                + (held ? `, ${held} repeated while waiting for the network` : ""));
    }

    function soundUrl() {
      const value = id => encodeURIComponent(document.getElementById(id).value);
      return "scope/sound?mode=" + modeSel.value + "&rate=" + actx.sampleRate
        + "&trim=" + value("local-trim") + "&gamma=" + value("local-gamma")
        + (localOutputSel && localOutputSel.value === "x" ? "&x=1" : "");
    }

    // One connection at a time; starting another, or stopping, ends the last.
    let listening = null;

    function stopSound() {
      if (listening) listening.abort();
      listening = null;
    }

    async function playSound() {
      stopSound();
      if (!localRunning || !actx || !worklet) return;
      const mine = listening = new AbortController();
      const channels = localOutputSel && localOutputSel.value === "x" ? 1 : 2;
      const size = Math.floor(actx.sampleRate / 60) * channels * 2;     // bytes
      let pause = 500;
      while (listening === mine) {
        // A connection that has gone quiet raises no error, so time it.
        const link = new AbortController(), end = () => link.abort();
        mine.signal.addEventListener("abort", end);
        let quiet = setTimeout(end, 12000);
        try {
          const reply = await fetch(soundUrl(), {signal: link.signal, cache: "no-store"});
          if (!reply.ok) throw new Error("no sound: " + reply.status);
          const reader = reply.body.getReader();
          let sweep = new Uint8Array(size), filled = 0, first = true;
          for (;;) {
            const {done, value} = await reader.read();
            if (done || listening !== mine) break;
            clearTimeout(quiet);
            quiet = setTimeout(end, 3000);
            for (let at = 0; at < value.length;) {
              const part = value.subarray(at, at + size - filled);
              sweep.set(part, filled);
              filled += part.length; at += part.length;
              if (filled < size) break;
              const samples = Float32Array.from(new Int16Array(sweep.buffer), v => v / 32767);
              if (first) worklet.port.postMessage("restart");
              first = false; filled = 0; pause = 500;
              worklet.port.postMessage(samples, [samples.buffer]);
            }
          }
        } catch (_) { /* tried again below */ }
        clearTimeout(quiet);
        mine.signal.removeEventListener("abort", end);
        end();
        if (listening !== mine) return;
        setStatus("Reconnecting; the scope holds the last picture\u2026");
        await new Promise(resolve => setTimeout(resolve, pause));
        pause = Math.min(pause * 2, 5000);
      }
    }

    for (const id of ["local-trim", "local-gamma"])
      document.getElementById(id).addEventListener("change", playSound);
