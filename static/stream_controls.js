/* Presentation controls only. No stream, decode or clock work lives here. */
(function () {
  'use strict';
  const body = document.body, ui = document.querySelector('.ui');
  const fit = document.getElementById('fitToggle');
  const rotate = document.getElementById('rotateToggle');
  const fullscreen = document.getElementById('fsToggle');
  let timer = null, keyboard = false;

  function hide() {
    clearTimeout(timer); timer = null; keyboard = false;
    body.classList.remove('ui-visible'); body.classList.add('no-cursor');
  }
  function show() {
    clearTimeout(timer); timer = null;
    body.classList.add('ui-visible'); body.classList.remove('no-cursor');
    if (!keyboard || !ui.contains(document.activeElement)) timer = setTimeout(hide, 2500);
  }
  document.querySelector('.stage').addEventListener('click', () => {
    if (body.classList.contains('ui-visible')) hide(); else show();
  });
  document.addEventListener('pointermove', event => {
    if (event.pointerType === 'mouse') show();
  });
  document.addEventListener('pointerdown', event => {
    keyboard = false;
    if (ui.contains(event.target)) show();
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') hide();
    else if (event.key === 'Tab' || ui.contains(event.target)) { keyboard = true; show(); }
  });
  ui.addEventListener('focusin', () => { if (keyboard) show(); });
  ui.addEventListener('focusout', event => {
    if (!ui.contains(event.relatedTarget)) {
      const wasKeyboard = keyboard;
      keyboard = false;
      if (wasKeyboard) show();
    }
  });
  document.addEventListener('visibilitychange', hide);
  window.addEventListener('blur', hide);

  fit.onclick = () => {
    const cover = body.classList.toggle('cover');
    body.classList.toggle('contain', !cover);
    fit.textContent = cover ? 'Cover' : 'Contain';
    fit.setAttribute('aria-pressed', String(cover));
    show();
  };
  const rotations = ['rot0','rot90','rot180','rot270'];
  rotate.onclick = () => {
    const index = rotations.findIndex(name => body.classList.contains(name));
    body.classList.remove(...rotations); body.classList.add(rotations[(index + 1) % 4]);
    show();
  };
  const root = document.documentElement;
  const enter = root.requestFullscreen || root.webkitRequestFullscreen;
  const exit = document.exitFullscreen || document.webkitExitFullscreen;
  fullscreen.hidden = typeof enter !== 'function' || typeof exit !== 'function';
  fullscreen.onclick = async () => {
    if (fullscreen.hidden) return;
    show();
    try {
      if (document.fullscreenElement || document.webkitFullscreenElement) await exit.call(document);
      else await enter.call(root);
    } catch (_) {
      fullscreen.title = 'Fullscreen is unavailable in this browser or context.';
    }
  };
  hide();
})();
