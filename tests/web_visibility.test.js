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
    test(`${page}: fresh preview/luma on return, no stale retry`,()=>{
        const b=browser();
        b.context.LiveImageStream=class {constructor(){throw Error('Scope must use native MJPEG');}};
        b.run(fs.readFileSync(path.join(root,'static/scope_renderer.js'),'utf8'));
        const html=fs.readFileSync(path.join(root,'templates',page),'utf8');
        assert(!html.includes('live_image_stream.js'),'scope reintroduced the JavaScript image reader');
        const start=html.indexOf('    const img = document.getElementById("scope-img");');
        const end=html.indexOf('\n    startPreview();',start)+'\n    startPreview();'.length;
        assert(start>0&&end>start);
        b.run(html.slice(start,end));
        const img=b.element('scope-img'),luma=b.element('luma-src');
        assert.match(img.src,/scope\/stream/);
        b.run('localRunning=true;lumImg.src="old-luma"');
        img.onerror();img.onerror();
        assert.equal(b.timers.size,1,'preview errors accumulated retries');
        b.run('reconnectLuma("test");reconnectLuma("test")');
        assert.equal(b.timers.size,2,'luma errors accumulated retries');
        b.hide();assert.equal(img.src,'');assert.equal(luma.src,'');assert.equal(b.timers.size,0);
        b.run('startPreview();reconnectLuma("hidden")');
        assert.equal(img.src,'');assert.equal(b.timers.size,0);
        b.show();assert.match(img.src,/scope\/stream/);
        assert.match(luma.src,/scope\/luma/);
        assert.notEqual(luma.src,'old-luma');
        assert.equal(b.run('localRunning'),true,'visibility changed audio ownership');
        b.run('reconnectLuma("test");stopLumaLoop()');
        assert.equal(b.timers.size,0,'stopping left a pending luma reconnect');
    });
}

test('scope preview, luma, retries and data retain the public proxy prefix',async()=>{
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
        b.run('localRunning=true;resumeLuma()');
        assert.equal(upstream(b.element('luma-src').src),'/scope/luma.mjpg',base);
        b.run('reconnectLuma("test")');
        for(const callback of [...b.timers.values()])callback();
        assert.equal(upstream(b.element('luma-src').src),'/scope/luma.mjpg',base);
        b.hide();b.show();
        assert.equal(upstream(b.element('scope-img').src),'/scope/stream.mjpg',base);
        assert.equal(upstream(b.element('luma-src').src),'/scope/luma.mjpg',base);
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

test('Y-T sound: one channel, one upright picture per trace, at any rate',()=>{
    for(const sampleRate of [44100,48000,96000]) {
        const b=browser(),sent=[];
        // The feed as the server turns it: rows are the picture's columns from
        // the left, and along a row is up. Lit: the top left quarter.
        const w=128,h=96,px=new Uint8ClampedArray(w*h*4);
        for(let r=0;r<h/2;r++)for(let c=w/2;c<w;c++)px[4*(r*w+c)]=220;
        b.run(fs.readFileSync(path.join(root,'static/scope_renderer.js'),'utf8'));
        b.context.modeSel={value:'yt'};b.context.lastData={scope_x_only:false,scope_trigger:false};
        Object.assign(b.element('luma-src'),{naturalWidth:w,naturalHeight:h});
        b.element('local-trim').value='0.10';b.element('local-gamma').value='2.2';
        b.context.test={sampleRate,canvas:{},ctx:{drawImage(){},getImageData:()=>({data:px})},
            worklet:{port:{postMessage:t=>sent.push(t)}}};
        b.run('syncLocalOutputMode(lastData)');
        assert.equal(b.element('local-output-mode').value,'x');
        assert.match(b.run('lumaUrl()'),/^scope\/luma\.mjpg\?mode=yt&/);
        b.run('actx=test;lumCanvas=test.canvas;lumCtx=test.ctx;worklet=test.worklet;localRunning=true;renderFromLuma()');
        const marker=Math.round(sampleRate*250e-6),half=Math.floor(Math.round(sampleRate/30)/2);
        assert.equal(sent.length,1);assert.equal(sent[0].length,2*(marker+half));
        for(const sweep of [0,1]) {              // two sweeps, half the columns each
            const one=[...sent[0]].slice(sweep*(marker+half),(sweep+1)*(marker+half));
            const picture=one.slice(marker),middle=half/2;
            const left=picture.slice(20,middle-20),right=picture.slice(middle+20);
            assert(left.filter(v=>v>-0.02).length>.95*left.length,'top left is not lit');
            assert(right.every(v=>v<-0.9),'light where the picture is dark');
            assert(Math.max(...one.slice(0,marker))>Math.max(...picture),'no trigger above the picture');
        }
        b.context.modeSel.value='raster';b.run('localRunning=false;syncLocalOutputMode(lastData)');
        assert.equal(b.element('local-output-mode').value,'xy');
        assert.doesNotMatch(b.run('lumaUrl()'),/mode=/);
    }
});

test('the sound changes picture only between sweeps',()=>{
    const source=fs.readFileSync(path.join(root,'static/scope_renderer.js'),'utf8')
        .match(/const WORKLET_SRC = `([\s\S]*?)`;/)[1];
    let Player;
    vm.runInNewContext(source,{registerProcessor:(_,c)=>{Player=c;},Math,
        AudioWorkletProcessor:class{constructor(){this.port={};}}});
    const player=new Player(),heard=[];
    const play=()=>{const out=[[new Float32Array(4)]];player.process([],out);heard.push(...out[0][0]);};
    player.port.onmessage({data:[1,2,3,4,5,6]});play();
    player.port.onmessage({data:[7,8,9]});play();play();
    assert.deepEqual(heard,[1,2,3,4,5,6,7,8,9,7,8,9]);
});
