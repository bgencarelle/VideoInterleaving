const assert = require('node:assert/strict');
const {test} = require('node:test');
const Selection = require('../static/ascii_text_selection.js');
const grid = require('../static/ascii_resolution.js');

test('snapshot uses the displayed grid mapping, preserves whitespace and Unicode',()=>{
    const frame={width:4,height:3,glyphs:['A',' ','😀','D','E','F',' ','H','I','J','K','L'],
        colours:new Uint32Array(12).fill(0xff00aa)};
    const copy=Selection.snapshot(frame,4,3);
    assert.equal(copy.text,'A 😀D\nEF H\nIJKL');
    assert.deepEqual(copy.offsets[0],[0,1,2,4,5]);
    assert.equal(copy.offsets[1][0],6);
    const small=Selection.snapshot(frame,2,2);
    const encoded=grid.decode(grid.encode(frame,2,2),2,2);
    assert.equal(small.text,[encoded.glyphs.slice(0,2).join(''),encoded.glyphs.slice(2).join('')].join('\n'));
    frame.glyphs.fill('Z');
    assert.equal(copy.text,'A 😀D\nEF H\nIJKL'); // no mutable decode-buffer references
});

function harness(){
    const handlers={},selected={anchorNode:null,focusNode:null,anchorOffset:0,focusOffset:0,
        get isCollapsed(){return this.anchorNode===this.focusNode&&this.anchorOffset===this.focusOffset;},
        removeAllRanges(){this.anchorNode=this.focusNode=null;this.anchorOffset=this.focusOffset=0;},
        addRange(range){this.anchorNode=range.startNode;this.focusNode=range.endNode;
            this.anchorOffset=range.start;this.focusOffset=range.end;}};
    const document={addEventListener(name,fn){handlers[name]=fn;},
        createElement(){return {style:{},setAttribute(){},focus(){},remove(){this.removed=true;},
            set textContent(value){this.firstChild={textContent:value};},
            getBoundingClientRect(){return {width:80,height:48};}};},
        createRange(){return {setStart(node,n){this.startNode=node;this.start=n;},
            setEnd(node,n){this.endNode=node;this.end=n;}};}};
    const stage={children:[],appendChild(pre){this.children.push(pre);},
        contains(target){return target===this||this.children.includes(target);},setPointerCapture(){}};
    const view={...Selection.snapshot({width:4,height:3,
        glyphs:['A',' ','😀','D','E','F',' ','H','I','J','K','L']},4,3),
        rect:{left:10,top:20,width:80,height:48},lineSpacing:1,fontFamily:'monospace',fontWeight:900};
    let resumed=0,snapshots=0;
    const controller=new Selection({stage,document,window:{getSelection:()=>selected},
        getSnapshot(){snapshots++;return view;},onResume(){resumed++;}});
    const event=(type,x,y,extra={})=>({type,clientX:x,clientY:y,pointerType:'mouse',button:0,
        pointerId:1,preventDefault(){this.prevented=true;},...extra});
    return {controller,selected,handlers,stage,event,
        get resumed(){return resumed;},get snapshots(){return snapshots;}};
}

test('drag copies a stable plain-text range; mouseup keeps it, Escape resumes',()=>{
    const h=harness();
    h.controller.pointerDown(h.event('pointerdown',30,25));
    h.controller.pointerMove(h.event('pointermove',70,41));
    h.controller.pointerUp(h.event('pointerup',70,41));
    h.controller.pointerUp(h.event('lostpointercapture',70,41));
    assert(h.controller.active);
    let copied=null,prevented=false;
    h.handlers.copy({clipboardData:{setData(type,text){assert.equal(type,'text/plain');copied=text;}},
        preventDefault(){prevented=true;}});
    assert.equal(copied,' 😀D\nEF ');assert(prevented);
    assert.equal(h.snapshots,1);
    h.handlers.keydown({key:'Escape',target:{tagName:'PRE'},preventDefault(){}});
    assert.equal(h.controller.active,null);assert.equal(h.resumed,1);
});

test('reverse drag, select-all, outside click, cancellation and pinch stay local',()=>{
    const h=harness();
    h.controller.pointerDown(h.event('pointerdown',70,41));
    h.controller.pointerMove(h.event('pointermove',30,25));
    h.controller.pointerUp(h.event('pointerup',30,25));
    assert.equal(h.selected.anchorOffset,1);assert.equal(h.selected.focusOffset,9);
    h.handlers.keydown({key:'a',ctrlKey:true,target:{tagName:'PRE'},preventDefault(){}});
    assert.equal(h.snapshots,1); // Select-all expands the same frozen snapshot.
    assert.equal(h.selected.anchorOffset,0);
    assert.equal(h.selected.focusOffset,h.controller.active.text.length);
    h.handlers.pointerdown({target:{}});assert.equal(h.controller.active,null);
    h.controller.pointerDown(h.event('pointerdown',30,25));
    h.controller.pointerUp(h.event('pointercancel',30,25));assert.equal(h.controller.active,null);
    assert.equal(h.controller.pointerDown(h.event('pointerdown',30,25,{pointerType:'touch'})),false);
    assert.equal(h.controller.active,null);
});

test('right-click preserves selection and editable controls keep their own copy behavior',()=>{
    const h=harness();
    h.handlers.keydown({key:'a',metaKey:true,target:{tagName:'PRE'},preventDefault(){}});
    const active=h.controller.active;
    const right=h.event('pointerdown',30,25,{button:2});
    h.controller.pointerDown(right);assert.equal(h.controller.active,active);assert(!right.prevented);
    h.handlers.keydown({key:'a',ctrlKey:true,target:{tagName:'TEXTAREA'},preventDefault(){throw Error('intercepted settings');}});
    h.handlers.copy({target:{tagName:'TEXTAREA'},clipboardData:{setData(){throw Error('overrode settings copy');}}});
    assert.equal(h.controller.active,active);
    h.selected.removeAllRanges();h.handlers.selectionchange();
    assert.equal(h.controller.active,null);
});
