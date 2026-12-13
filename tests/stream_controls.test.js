const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const {test}=require('node:test');

test('main layout keeps full-picture default, centered rotations and explicit toolbar visibility',()=>{
    const css=fs.readFileSync(path.join(__dirname,'../static/stream.css'),'utf8');
    const html=fs.readFileSync(path.join(__dirname,'../templates/index.html'),'utf8');
    assert(!/body:hover\s+\.ui/.test(css),'body hover must not reveal the toolbar');
    assert.match(css,/#video\s*\{[^}]*position:\s*absolute/s);
    for(const degrees of [0,90,180,270]){
        assert(css.includes(`translate(-50%, -50%) rotate(${degrees}deg)`));
    }
    assert.match(css,/--view-height:\s*100dvh/);
    assert.match(html,/<body class="contain no-cursor rot0">/);
    assert(!html.includes("replace('contain','cover')"),'portrait must not force cropping');
});

function harness({fullscreen=false,webkit=false,reject=false}={}){
    const classes=new Set(['contain','rot0','no-cursor']),timers=new Map();let next=0,entered=0,exited=0;
    function element(){return {listeners:{},attributes:{},addEventListener(name,fn){this.listeners[name]=fn;},
        setAttribute(name,value){this.attributes[name]=value;}};}
    const body={classList:{add(...names){names.forEach(n=>classes.add(n));},
        remove(...names){names.forEach(n=>classes.delete(n));},contains:n=>classes.has(n),
        toggle(name,force){const value=force===undefined?!classes.has(name):force;
            if(value)classes.add(name);else classes.delete(name);return value;}}};
    const fit=element(),rotate=element(),fsButton=element(),stage=element(),ui=element(),root=element();
    ui.contains=target=>[fit,rotate,fsButton,ui].includes(target);
    const document={...element(),body,documentElement:root,activeElement:body,
        querySelector:selector=>selector==='.ui'?ui:stage,
        getElementById:id=>({fitToggle:fit,rotateToggle:rotate,fsToggle:fsButton})[id]};
    if(fullscreen){
        root[webkit?'webkitRequestFullscreen':'requestFullscreen']=async function(){
            assert.equal(this,root);entered++;if(reject)throw Error('denied');
            document[webkit?'webkitFullscreenElement':'fullscreenElement']=root;
        };
        document[webkit?'webkitExitFullscreen':'exitFullscreen']=async function(){
            assert.equal(this,document);exited++;
            document[webkit?'webkitFullscreenElement':'fullscreenElement']=null;
        };
    }
    const window=element();
    vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../static/stream_controls.js'),'utf8'),{
        document,window,setTimeout(fn){const id=++next;timers.set(id,fn);return id;},clearTimeout:id=>timers.delete(id)});
    return {classes,timers,document,window,fit,rotate,fsButton,stage,ui,
        get entered(){return entered;},get exited(){return exited;},
        idle(){for(const fn of [...timers.values()])fn();}};
}

test('toolbar starts hidden, touch hover cannot pin it, taps reveal then auto-hide',()=>{
    const h=harness();
    assert(!h.classes.has('ui-visible'));assert(h.classes.has('no-cursor'));
    h.document.listeners.pointermove({pointerType:'touch'});assert(!h.classes.has('ui-visible'));
    h.stage.listeners.click();assert(h.classes.has('ui-visible'));assert(!h.classes.has('no-cursor'));
    h.idle();assert(!h.classes.has('ui-visible'));
    h.stage.listeners.click();h.stage.listeners.click();assert(!h.classes.has('ui-visible'));
    h.document.listeners.pointermove({pointerType:'mouse'});assert(h.classes.has('ui-visible'));
    h.idle();assert(!h.classes.has('ui-visible'));
});

test('keyboard focus stays usable but a pointer-focused button cannot keep UI visible',()=>{
    const h=harness();
    h.document.listeners.keydown({key:'Tab',target:h.document.body});
    h.document.activeElement=h.fit;h.ui.listeners.focusin();
    assert(h.classes.has('ui-visible'));assert.equal(h.timers.size,0);
    h.document.listeners.pointerdown({target:h.fit});h.ui.listeners.focusin();
    assert.equal(h.timers.size,1);h.idle();assert(!h.classes.has('ui-visible'));
    h.ui.listeners.focusout({relatedTarget:null});
    assert(!h.classes.has('ui-visible')); // blur of an old touch-focused button must not toggle twice
    h.stage.listeners.click();assert(h.classes.has('ui-visible'));
    h.idle();
    h.document.listeners.pointermove({pointerType:'mouse'});h.document.listeners.keydown({key:'Escape'});
    assert(!h.classes.has('ui-visible'));
    h.stage.listeners.click();h.window.listeners.blur();assert(!h.classes.has('ui-visible'));
    h.stage.listeners.click();h.document.listeners.visibilitychange();assert(!h.classes.has('ui-visible'));
});

test('fit remains explicit and rotations cycle without any stream calls',()=>{
    const h=harness();assert(h.classes.has('contain'));assert(!h.classes.has('cover'));
    h.fit.onclick();assert(h.classes.has('cover'));assert(!h.classes.has('contain'));
    assert.equal(h.fit.textContent,'Cover');
    h.fit.onclick();assert(h.classes.has('contain'));assert.equal(h.fit.textContent,'Contain');
    for(const rotation of ['rot90','rot180','rot270','rot0']){
        h.rotate.onclick();assert(h.classes.has(rotation));
    }
});

test('unsupported fullscreen is hidden; standard/prefixed APIs work and rejection is contained',async()=>{
    const unsupported=harness();assert.equal(unsupported.fsButton.hidden,true);
    await unsupported.fsButton.onclick();assert.equal(unsupported.entered,0);
    for(const webkit of [false,true]){
        const h=harness({fullscreen:true,webkit});assert.equal(h.fsButton.hidden,false);
        await h.fsButton.onclick();await h.fsButton.onclick();
        assert.equal(h.entered,1);assert.equal(h.exited,1);
    }
    const denied=harness({fullscreen:true,reject:true});
    await denied.fsButton.onclick();assert.match(denied.fsButton.title,/unavailable/);
});
