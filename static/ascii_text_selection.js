/* Selection is a one-time text snapshot, never a second live renderer. */
(function (root) {
    'use strict';

    function snapshot(frame, cols, rows) {
        const lines = [], offsets = [];
        let offset = 0;
        for (let y = 0; y < rows; y++) {
            const sy = Math.min(frame.height - 1, Math.floor((y + .5) * frame.height / rows));
            let line = '';
            const boundaries = [];
            for (let x = 0; x < cols; x++) {
                const sx = Math.min(frame.width - 1, Math.floor((x + .5) * frame.width / cols));
                boundaries.push(offset);
                const glyph = frame.glyphs[sy * frame.width + sx];
                line += glyph; offset += glyph.length;
            }
            boundaries.push(offset);
            lines.push(line); offsets.push(boundaries); offset++;
        }
        return {text: lines.join('\n'), offsets, cols, rows};
    }

    class AsciiTextSelection {
        constructor({stage, document, window, getSnapshot, onResume}) {
            Object.assign(this, {stage, document, window, getSnapshot, onResume});
            this.active = null;
            document.addEventListener('copy', event => {
                if (!this.active || !event.clipboardData) return;
                if (event.target && (/^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName) || event.target.isContentEditable)) return;
                const selected = window.getSelection(), node = this.active.pre.firstChild;
                if (selected.anchorNode !== node || selected.focusNode !== node || selected.isCollapsed) return;
                const start = Math.min(selected.anchorOffset, selected.focusOffset);
                const end = Math.max(selected.anchorOffset, selected.focusOffset);
                event.clipboardData.setData('text/plain', this.active.text.slice(start, end));
                event.preventDefault();
            });
            document.addEventListener('keydown', event => {
                if (/^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName) || event.target.isContentEditable) return;
                if (event.key === 'Escape' && this.active) {
                    event.preventDefault(); this.clear();
                } else if ((event.ctrlKey || event.metaKey) && !event.altKey && event.key.toLowerCase() === 'a') {
                    if (!this.active && !this.begin()) return;
                    event.preventDefault();
                    this.active.pointer = null;
                    this.active.anchor = 0;
                    this.select(this.active.text.length);
                }
            });
            document.addEventListener('pointerdown', event => {
                if (this.active && !stage.contains(event.target)) this.clear();
            }, true);
            document.addEventListener('selectionchange', () => {
                if (!this.active || this.active.pointer !== null) return;
                const selected = window.getSelection(), node = this.active.pre.firstChild;
                if (selected.isCollapsed || selected.anchorNode !== node || selected.focusNode !== node) this.clear();
            });
        }
        begin() {
            const view = this.getSnapshot();
            if (!view || view.rect.width <= 0 || view.rect.height <= 0) return false;
            const pre = this.document.createElement('pre');
            pre.className = 'ascii-copy-selection';
            pre.textContent = view.text;
            pre.setAttribute('aria-label', 'Selected ASCII snapshot. Escape resumes live playback.');
            pre.tabIndex = 0;
            const line = 16, spacing = view.lineSpacing;
            pre.style.fontFamily = view.fontFamily;
            pre.style.fontWeight = String(view.fontWeight);
            pre.style.lineHeight = line * spacing + 'px';
            pre.style.height = line * (1 + (view.rows - 1) * spacing) + 'px';
            pre.style.left = view.rect.left + 'px'; pre.style.top = view.rect.top + 'px';
            this.stage.appendChild(pre);
            const natural = pre.getBoundingClientRect();
            pre.style.transform = `scale(${view.rect.width / natural.width}, ${view.rect.height / natural.height})`;
            this.active = {...view, pre, anchor: 0, pointer: null};
            pre.focus({preventScroll: true});
            return true;
        }
        offset(x, y) {
            const {rect, cols, rows, offsets, text, lineSpacing} = this.active;
            if (y < rect.top) return 0;
            if (y >= rect.top + rect.height) return text.length;
            const step = rect.height * lineSpacing / (1 + (rows - 1) * lineSpacing);
            const row = Math.max(0, Math.min(rows - 1, Math.floor((y - rect.top) / step)));
            const col = Math.max(0, Math.min(cols, Math.round((x - rect.left) * cols / rect.width)));
            return offsets[row][col];
        }
        select(end) {
            const {pre, anchor} = this.active;
            const range = this.document.createRange();
            range.setStart(pre.firstChild, Math.min(anchor, end));
            range.setEnd(pre.firstChild, Math.max(anchor, end));
            const selected = this.window.getSelection();
            selected.removeAllRanges(); selected.addRange(range);
        }
        pointerDown(event) {
            if (event.pointerType !== 'mouse' && event.pointerType !== 'pen') {
                this.clear(); return false; // Touch remains available for pinch zoom.
            }
            if (event.button !== 0 || event.ctrlKey) return true; // Keep native context-menu copy.
            this.clear();
            if (!this.begin()) return true;
            const {rect} = this.active;
            if (event.clientX < rect.left || event.clientX > rect.left + rect.width ||
                    event.clientY < rect.top || event.clientY > rect.top + rect.height) {
                this.clear(); return true;
            }
            event.preventDefault();
            this.active.pointer = event.pointerId;
            this.active.anchor = this.offset(event.clientX, event.clientY);
            this.select(this.active.anchor);
            this.stage.setPointerCapture(event.pointerId);
            return true;
        }
        pointerMove(event) {
            if (!this.active || this.active.pointer !== event.pointerId) return false;
            event.preventDefault(); this.select(this.offset(event.clientX, event.clientY));
            return true;
        }
        pointerUp(event) {
            if (!this.active || this.active.pointer !== event.pointerId) return false;
            if (event.type === 'pointerup') {
                this.select(this.offset(event.clientX, event.clientY));
                this.active.pointer = null;
                if (this.window.getSelection().isCollapsed) this.clear();
            } else this.clear();
            return true;
        }
        clear() {
            if (!this.active) return;
            const {pre} = this.active;
            this.active = null;
            const selected = this.window.getSelection();
            if (selected.anchorNode === pre.firstChild) selected.removeAllRanges();
            pre.remove(); this.onResume();
        }
    }
    AsciiTextSelection.snapshot = snapshot;
    if (typeof module === 'object' && module.exports) module.exports = AsciiTextSelection;
    else root.AsciiTextSelection = AsciiTextSelection;
})(typeof window === 'object' ? window : globalThis);
