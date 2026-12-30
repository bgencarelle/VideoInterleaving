const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {test} = require('node:test');
const root = path.join(__dirname, '..');

function browser() {
    let next = 0;
    const timers = new Map(), intervals = new Map(), elements = new Map();
    const classes = () => ({add(){},remove(){},toggle(){},replace(){},contains(){return false;}});
    const element = id => {
        if (!elements.has(id)) elements.set(id, {
            src:'', value:id==='preview-exposure'?'1':'512', checked:true,
            style:{},classList:classes(), writes:[], listeners:{},
            set src(value){this._src=value;this.writes.push(value);},
            get src(){return this._src||'';},
            removeAttribute(name){if(name==='src')this._src='';},
            getAttribute(name){return name==='src'?this.src:null;},
            addEventListener(name,fn){this.listeners[name]=fn;}
        });
        return elements.get(id);
    };
    const document = {hidden:false,listeners:{},body:{classList:classes()},documentElement:{},
        getElementById:element,addEventListener(name,fn){this.listeners[name]=fn;}};
    const context = vm.createContext({document,console:{log(){}},Date,Float32Array,Math,
        LiveImageStream: class {
            constructor(image){this.image=image;}
            start(url){this.image.src=url;}
            stop(){this.image.removeAttribute('src');}
        },
        window:{addEventListener(){},matchMedia(){return {matches:false};}},
        setTimeout(fn){const id=++next;timers.set(id,fn);return id;},
        clearTimeout(id){timers.delete(id);},
        setInterval(fn){const id=++next;intervals.set(id,fn);return id;},
        clearInterval(id){intervals.delete(id);}});
    return {context,document,element,timers,intervals,
        run(code){return vm.runInContext(code,context);},
        hide(){document.hidden=true;document.listeners.visibilitychange();},
        show(){document.hidden=false;document.listeners.visibilitychange();}};
}

test('web MJPEG drops hidden stream and rejects old status replies',async()=>{
    const b=browser();const replies=[];
    b.context.fetch=()=>new Promise(resolve=>replies.push(resolve));
    const html=fs.readFileSync(path.join(root,'templates/index.html'),'utf8');
    assert(!/<img[^>]*onerror=/.test(html),'image errors must not call a not-yet-defined inline handler');
    b.run(html.match(/<script>([\s\S]*?)<\/script>/)[1]);
    const img=b.element('video');
    assert.match(img.src,/video_feed/);
    b.run('handleDisconnect()');
    assert.equal(replies.length,1);
    b.hide();assert.equal(img.src,'');
    b.run('handleDisconnect()');assert.equal(replies.length,1);
    b.show();assert.match(img.src,/video_feed/);
    const writes=img.writes.length;
    replies[0]({ok:true,json:async()=>({current:1,max:20,full:false})});
    await new Promise(resolve=>setImmediate(resolve));
    assert.equal(img.writes.length,writes,'old polling response restarted a healthy stream');
});

for(const page of ['scope.html']) {
    test(`${page}: fresh preview on return, and the sound plays on while hidden`,()=>{
        const b=browser();
        b.context.LiveImageStream=class {constructor(){throw Error('Scope must use native MJPEG');}};
        b.run(fs.readFileSync(path.join(root,'static/scope_renderer.js'),'utf8'));
        const html=fs.readFileSync(path.join(root,'templates',page),'utf8');
        assert(!html.includes('live_image_stream.js'),'scope reintroduced the JavaScript image reader');
        const start=html.indexOf('    const img = document.getElementById("scope-img");');
        const end=html.indexOf('\n    startPreview();',start)+'\n    startPreview();'.length;
        assert(start>0&&end>start);
        b.run(html.slice(start,end));
        const img=b.element('scope-img');
        assert.match(img.src,/scope\/stream/);
        b.run('localRunning=true;listening={abort(){throw Error("hiding stopped the sound");}}');
        img.onerror();img.onerror();
        assert.equal(b.timers.size,1,'preview errors accumulated retries');
        b.hide();assert.equal(img.src,'');assert.equal(b.timers.size,0);
        b.run('startPreview()');
        assert.equal(img.src,'');assert.equal(b.timers.size,0);
        b.show();assert.match(img.src,/scope\/stream/);
        assert.equal(b.run('localRunning'),true,'visibility changed audio ownership');
    });
}

test('scope preview, sound and data retain the public proxy prefix',async()=>{
    const html=fs.readFileSync(path.join(root,'templates/scope.html'),'utf8');
    const inline=html.match(/<script>([\s\S]*?)<\/script>/)[1];
    for(const [base,prefix] of [
        ['http://localhost:8890/',''],
        ['http://localhost:8890/scope',''],
        ['http://localhost:8890/scope2',''],
        ['http://localhost:8890/scope.html',''],
        ['https://example.test/scope/','/scope'],
        ['https://example.test/scope2/','/scope2']
    ]) {
        const b=browser(),fetches=[];
        b.context.fetch=async url=>{fetches.push(url);return {ok:true,json:async()=>({})};};
        b.run(fs.readFileSync(path.join(root,'static/scope_renderer.js'),'utf8'));
        b.run(inline);
        const upstream=resource=>{
            const pathname=new URL(resource,base).pathname;
            assert(pathname.startsWith(prefix+'/'),`${resource} escaped ${prefix} at ${base}`);
            return pathname.slice(prefix.length);
        };
        assert.equal(upstream(b.element('scope-img').src),'/scope/stream.mjpg',base);
        assert.equal(upstream(fetches[0]),'/data',base);
        b.run('actx={sampleRate:48000}');
        assert.equal(upstream(b.run('soundUrl()')),'/scope/sound',base);
        b.hide();b.show();
        assert.equal(upstream(b.element('scope-img').src),'/scope/stream.mjpg',base);
        await new Promise(resolve=>setImmediate(resolve));
    }
});

test('one scope page shows every mode',async()=>{
    const html=fs.readFileSync(path.join(root,'templates/scope.html'),'utf8');
    const inline=html.match(/<script>([\s\S]*?)<\/script>/)[1];
    const names=[...html.match(/id="preview-mode">([\s\S]*?)<\/select>/)[1]
        .matchAll(/value="(\w*)"/g)].map(m=>m[1]);
    assert.deepEqual(names,['','raster','vector','stochastic','stipple','fusion','mix','yt']);
    const open=async(hash,data)=>{
        const b=browser(),mode=b.element('preview-mode'),heard={};
        let value='';
        Object.defineProperty(mode,'value',{get:()=>value,set(v){value=names.includes(v)?v:'';}});
        Object.defineProperty(mode,'selectedIndex',{get:()=>names.indexOf(value)});
        mode.options=[{hidden:false}];mode.parentElement={hidden:false};
        b.context.window.location={hash};
        b.context.window.addEventListener=(name,fn)=>{heard[name]=fn;};
        b.context.fetch=async()=>({ok:true,json:async()=>data});
        b.run(fs.readFileSync(path.join(root,'static/scope_renderer.js'),'utf8'));
        b.run(inline);
        await new Promise(resolve=>setImmediate(resolve));
        return {b,mode,heard,asked:()=>new URL(b.element('scope-img').src,'http://x/').searchParams.get('mode')};
    };
    let page=await open('#stipple',{scope_page_mode:'raster'});
    assert.equal(page.asked(),'stipple');
    page.b.context.window.location.hash='#fusion';page.heard.hashchange();
    assert.equal(page.asked(),'fusion');
    page=await open('',{scope_page_mode:'raster'});          // no sound card
    assert.equal(page.mode.value,'raster');assert.equal(page.mode.options[0].hidden,true);
    page=await open('',{scope_page_mode:''});                // a card to show
    assert.equal(page.mode.value,'');assert.equal(page.mode.options[0].hidden,false);
    page=await open('',{scope_page_mode:null});              // live pictures
    assert.equal(page.mode.parentElement.hidden,true);
});

function player(channels) {
    const source=fs.readFileSync(path.join(root,'static/scope_renderer.js'),'utf8')
        .match(/const WORKLET_SRC = `([\s\S]*?)`;/)[1];
    let Player;
    const said=[];
    vm.runInNewContext(source,{registerProcessor:(_,c)=>{Player=c;},Math,sampleRate:48,
        AudioWorkletProcessor:class{constructor(){this.port={postMessage:m=>said.push(m)};}}});
    const it=new Player();
    return {it,said,send:data=>it.port.onmessage({data}),
        play(n){const out=[Array.from({length:channels},()=>new Float32Array(n))];
            it.process([],out);return out[0].map(c=>[...c]);}};
}

test('the player keeps whole sweeps in order, holds the last two, and stays live',()=>{
    const p=player(2);
    assert.deepEqual(p.play(2),[[0,0],[0,0]]);
    for(let i=1;i<=6;i++)p.send([i,-i,i,-i]);            // two samples a sweep
    assert.deepEqual(p.play(5),[[1,1,2,2,3],[-1,-1,-2,-2,-3]]);
    assert.deepEqual(p.play(7)[0],[3,4,4,5,5,6,6]);
    assert.deepEqual(p.play(6)[0],[5,5,6,6,5,5],'a gap repeats both halves of the picture');
    for(let i=7;i<=10;i++)p.send([i,-i,i,-i]);
    assert.deepEqual(p.play(4)[0],[7,7,8,8]);
    for(let i=11;i<=40;i++)p.send([i,-i,i,-i]);          // far behind: skip to now
    assert(p.play(2)[0][0]>=26);
    p.play(48);assert(p.said.length>0&&p.said[0].fresh>0);
    const mono=player(1);for(let i=1;i<=6;i++)mono.send([i,i]);
    assert.deepEqual(mono.play(4),[[1,1,2,2]]);
});

test('sound arrives whole however the network cuts it, and follows the mode',async()=>{
    const b=browser(),got=[],asked=[];
    const sweeps=new Int16Array(2*2*800).map((_,i)=>i%30000);
    b.run(fs.readFileSync(path.join(root,'static/scope_renderer.js'),'utf8'));
    Object.assign(b.context,{AbortController,Uint8Array,Int16Array,encodeURIComponent,Promise,
        modeSel:{value:'stipple'},test:{port:{postMessage:m=>got.push(m)}}});
    b.element('local-trim').value='0.10';b.element('local-gamma').value='2.2';b.element('local-output-mode').value='xy';
    b.context.fetch=async url=>{asked.push(url);const bytes=new Uint8Array(sweeps.buffer);let at=0;
        return {ok:true,body:{getReader:()=>({read:async()=>{
            if(at>=bytes.length)return {done:true};
            const value=bytes.slice(at,at+=777);return {done:false,value};}})}};};
    b.run('actx={sampleRate:48000};worklet=test;localRunning=true;playSound()');
    for(let i=0;i<60;i++)await new Promise(resolve=>setImmediate(resolve));
    assert.match(asked[0],/^scope\/sound\?mode=stipple&rate=48000&trim=0\.10&gamma=2\.2$/);
    assert.equal(got[0],'restart');assert.equal(got.length,3);
    assert.equal(got[1].length,1600);
    assert(Math.abs(got[2][7]-sweeps[1607]/32767)<1e-6);
    assert.match(b.element('local-status').textContent,/Reconnecting/);
    b.context.modeSel.value='yt';b.element('local-output-mode').value='x';b.run('playSound()');
    assert.match(asked.at(-1),/mode=yt&.*&x=1$/);
    b.run('stopSound()');assert.equal(b.run('listening'),null);
});
