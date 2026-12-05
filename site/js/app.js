/* Finder depth explainer: time-lapse player, matched-twin explorer, and data charts.
   Plain JavaScript, no dependencies. Every number shown comes from assets/figure_data_v51.json
   (the paper's figure data) or assets/pairs3d.json (the matched pairs those figures were computed from). */
(function () {
  'use strict';

  // ------------------------------------------------------------------ helpers
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var RM = window.matchMedia ? matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  var reduced = function () { return RM.matches; };
  var NS = 'http://www.w3.org/2000/svg';
  function S(tag, attrs, parent, text) {
    var e = document.createElementNS(NS, tag);
    if (attrs) for (var k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function f3(v, d) { return v == null || !isFinite(v) ? '–' : v.toFixed(d == null ? 3 : d); }
  function grp(n) { return Math.round(n).toLocaleString('en-US'); }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function lin(d0, d1, r0, r1) { var f = function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); }; f.inv = function (p) { return d0 + (p - r0) / (r1 - r0) * (d1 - d0); }; return f; }
  function logS(d0, d1, r0, r1) { var a = Math.log(d0), b = Math.log(d1); var f = function (v) { return r0 + (Math.log(v) - a) / (b - a) * (r1 - r0); }; f.inv = function (p) { return Math.exp(a + (p - r0) / (r1 - r0) * (b - a)); }; return f; }
  function median(a) { if (!a.length) return NaN; var s = a.slice().sort(function (x, y) { return x - y; }); var m = s.length >> 1; return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]); }
  function mean(a) { var t = 0; for (var i = 0; i < a.length; i++) t += a[i]; return a.length ? t / a.length : NaN; }
  var easeOut = function (t) { return 1 - Math.pow(1 - t, 3); };
  function tween(dur, fn, done) {
    if (reduced() || dur <= 0) { fn(1); if (done) done(); return function () {}; }
    var t0 = performance.now(), raf, stop = false;
    function step(t) { if (stop) return; var k = Math.min(1, (t - t0) / dur); fn(easeOut(k)); if (k < 1) raf = requestAnimationFrame(step); else if (done) done(); }
    raf = requestAnimationFrame(step);
    return function () { stop = true; cancelAnimationFrame(raf); };
  }
  function setRangeFill(input) {
    var p = (input.value - input.min) / (input.max - input.min) * 100;
    input.style.setProperty('--p', p + '%');
  }
  function jget(u) { return fetch(u).then(function (r) { if (!r.ok) throw new Error(u + ' ' + r.status); return r.json(); }); }

  // Segmented buttons: aria-pressed (group) or aria-selected (tablist), arrow-key roving for tablists.
  function seg(container, key, onChange) {
    var btns = $$('button', container);
    var tab = container.getAttribute('role') === 'tablist';
    var attr = tab ? 'aria-selected' : 'aria-pressed';
    function set(b, fire) {
      btns.forEach(function (x) { x.setAttribute(attr, x === b ? 'true' : 'false'); if (tab) x.tabIndex = x === b ? 0 : -1; });
      if (fire !== false) onChange(b.dataset[key], b);
    }
    btns.forEach(function (b) {
      b.addEventListener('click', function () { set(b); });
      if (tab) b.addEventListener('keydown', function (e) {
        var i = btns.indexOf(b), j = -1;
        if (e.key === 'ArrowRight') j = (i + 1) % btns.length; else if (e.key === 'ArrowLeft') j = (i - 1 + btns.length) % btns.length;
        if (j >= 0) { e.preventDefault(); btns[j].focus(); set(btns[j]); }
      });
    });
    if (tab) btns.forEach(function (x) { x.tabIndex = x.getAttribute(attr) === 'true' ? 0 : -1; });
    return { set: function (v, fire) { var b = btns.filter(function (x) { return x.dataset[key] === String(v); })[0]; if (b) set(b, fire); },
             get: function () { var b = btns.filter(function (x) { return x.getAttribute(attr) === 'true'; })[0]; return b && b.dataset[key]; } };
  }

  // Responsive SVG chart: redraws at the container's real pixel width.
  function chart(el, draw, heightFor) {
    var svg = S('svg', { role: 'img' }, el), W = 0;
    function render() {
      W = el.clientWidth; if (!W) return;
      var H = heightFor(W);
      svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H); svg.setAttribute('height', H);
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      draw(svg, W, H);
    }
    if (window.ResizeObserver) new ResizeObserver(function () { if (el.clientWidth !== W) render(); }).observe(el);
    else window.addEventListener('resize', render);
    return { render: render, svg: svg };
  }

  function marker(g, shape, x, y, r, fill, stroke, extra) {
    var a = { fill: fill, stroke: stroke || 'none', 'stroke-width': stroke ? 1.8 : null };
    var e;
    if (shape === 'square') e = S('rect', Object.assign(a, { x: x - r * 0.85, y: y - r * 0.85, width: r * 1.7, height: r * 1.7 }), g);
    else if (shape === 'diamond') e = S('path', Object.assign(a, { d: 'M' + x + ' ' + (y - r * 1.2) + 'L' + (x + r * 1.2) + ' ' + y + 'L' + x + ' ' + (y + r * 1.2) + 'L' + (x - r * 1.2) + ' ' + y + 'Z' }), g);
    else if (shape === 'tri') e = S('path', Object.assign(a, { d: 'M' + x + ' ' + (y - r * 1.2) + 'L' + (x + r * 1.1) + ' ' + (y + r * 0.8) + 'L' + (x - r * 1.1) + ' ' + (y + r * 0.8) + 'Z' }), g);
    else e = S('circle', Object.assign(a, { cx: x, cy: y, r: r }), g);
    if (extra) for (var k in extra) e.setAttribute(k, extra[k]);
    return e;
  }
  function legendIcon(shape, fill, stroke) {
    var s = '<svg viewBox="0 0 14 14">';
    if (shape === 'square') s += '<rect x="2.5" y="2.5" width="9" height="9"';
    else if (shape === 'diamond') s += '<path d="M7 1.5L12.5 7 7 12.5 1.5 7z"';
    else if (shape === 'tri') s += '<path d="M7 1.8L12.6 12H1.4z"';
    else s += '<circle cx="7" cy="7" r="4.8"';
    return s + ' fill="' + fill + '" stroke="' + (stroke || 'none') + '" stroke-width="1.8"/></svg>';
  }
  // y axis with gridlines, x axis ticks
  function axes(g, o) {
    var gg = S('g', { class: 'grid' }, g);
    o.yt.forEach(function (v) { S('line', { x1: o.m.l, x2: o.W - o.m.r, y1: o.y(v), y2: o.y(v) }, gg); });
    var ax = S('g', { class: 'axis' }, g);
    S('line', { x1: o.m.l, x2: o.W - o.m.r, y1: o.H - o.m.b, y2: o.H - o.m.b }, ax);
    o.yt.forEach(function (v) { S('text', { x: o.m.l - 8, y: o.y(v) + 4, 'text-anchor': 'end' }, g, o.yf ? o.yf(v) : v); });
    o.xt.forEach(function (v) {
      var x = o.x(v);
      S('line', { x1: x, x2: x, y1: o.H - o.m.b, y2: o.H - o.m.b + 5 }, ax);
      S('text', { x: x, y: o.H - o.m.b + 19, 'text-anchor': 'middle' }, g, o.xf ? o.xf(v) : v);
    });
    if (o.xlab) S('text', { x: (o.m.l + o.W - o.m.r) / 2, y: o.H - 4, 'text-anchor': 'middle', class: 'lab' }, g, o.xlab);
    if (o.ylab) S('text', { x: 14, y: (o.m.t + o.H - o.m.b) / 2, 'text-anchor': 'middle', class: 'lab', transform: 'rotate(-90 14 ' + (o.m.t + o.H - o.m.b) / 2 + ')' }, g, o.ylab);
  }
  function supNum(v) { var s = { 300: '300', 1000: '1000', 3000: '3000', 10000: '10⁴', 250: '250', 750: '750', 24000: '24000' }; return s[v] || grp(v); }

  // ------------------------------------------------------------------ theme + nav
  (function theme() {
    var btn = $('#themeBtn'), root = document.documentElement;
    function eff() { var t = root.getAttribute('data-theme'); if (t) return t; return matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'; }
    function label() { btn.setAttribute('aria-label', eff() === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'); }
    btn.addEventListener('click', function () {
      var t = eff() === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', t);
      try { localStorage.setItem('theme', t); } catch (e) {}
      label();
    });
    label();
  })();
  (function navSpy() {
    var links = $$('.navl a');
    if (!window.IntersectionObserver) return;
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (e.isIntersecting) links.forEach(function (a) { a.setAttribute('aria-current', a.getAttribute('href') === '#' + e.target.id ? 'true' : 'false'); });
      });
    }, { rootMargin: '-45% 0px -50% 0px' });
    links.forEach(function (a) { var s = $(a.getAttribute('href')); if (s) io.observe(s); });
  })();

  // ------------------------------------------------------------------ 1. time-lapse player
  (function timelapse() {
    var view = $('#tlView'), cv = $('#tlCanvas'), ctx = cv.getContext('2d', { alpha: false });
    var playBtn = $('#tlPlay'), scrub = $('#tlScrub'), handle = $('#tlHandle');
    var tagL = $('#tlTagL'), tagR = $('#tlTagR');
    var meta = null, N = 150, idx = 149, vname = 'full', mode = 'wipe', speed = 1, playing = false, wipe = 0.5, blinkW = false;
    var blobs = { full: { cdm: [], wdm: [] }, zoom: { cdm: [], wdm: [] } };
    var started = { full: false, zoom: false }, nLoaded = { full: 0, zoom: 0 };
    var cache = new Map(), pending = new Map(), LRU = 40;
    var shown = null, visible = true, pausedByVis = false, autoplayed = false;
    var poster = { cdm: new Image(), wdm: new Image() };
    var canBitmap = typeof createImageBitmap === 'function';
    poster.cdm.src = 'assets/tl/poster_cdm.jpg'; poster.wdm.src = 'assets/tl/poster_wdm.jpg';
    poster.cdm.onload = poster.wdm.onload = function () { if (!shown) draw(); };

    function size() {
      var dpr = Math.min(window.devicePixelRatio || 1, 2), w = Math.round(view.clientWidth * dpr);
      w = Math.min(w, 1280);
      if (w && cv.width !== w) { cv.width = w; cv.height = w; draw(); }
    }
    if (window.ResizeObserver) new ResizeObserver(size).observe(view); else window.addEventListener('resize', size);

    function order() {
      var o = [N - 1, 0], seen = {}; seen[N - 1] = seen[0] = 1;
      [16, 8, 4, 2, 1].forEach(function (s) { for (var i = 0; i < N; i += s) if (!seen[i]) { seen[i] = 1; o.push(i); } });
      return o;
    }
    function fname(v, m, i) { return 'assets/tl/' + m + '/' + (v === 'full' ? 'f' : 'z') + ('00' + i).slice(-3) + '.webp'; }
    function load(v) {
      if (started[v]) return; started[v] = true;
      var q = []; order().forEach(function (i) { q.push(['cdm', i], ['wdm', i]); });
      var active = 0, CONC = 6;
      function next() {
        while (active < CONC && q.length) {
          (function (job) {
            active++;
            fetch(fname(v, job[0], job[1])).then(function (r) { if (!r.ok) throw new Error(r.status); return r.blob(); }).then(function (b) {
              blobs[v][job[0]][job[1]] = b; nLoaded[v]++;
              if (v === vname) { $('#tlLoad').style.width = (nLoaded[v] / (2 * N) * 100) + '%'; if (nLoaded[v] >= 2 * N) setTimeout(function () { $('#tlLoad').style.opacity = 0; }, 400); }
              if (v === vname && (!shown || Math.abs(job[1] - idx) <= 2)) draw();
              maybeAutoplay();
            }).catch(function () {}).then(function () { active--; next(); });
          })(q.shift());
        }
      }
      next();
    }
    function have(v, i) { return blobs[v].cdm[i] && blobs[v].wdm[i]; }
    function nearest(v, i) {
      if (have(v, i)) return i;
      for (var d = 1; d < N; d++) { if (i - d >= 0 && have(v, i - d)) return i - d; if (i + d < N && have(v, i + d)) return i + d; }
      return -1;
    }
    function bitmap(v, m, i) {
      var k = v + m + i;
      if (cache.has(k)) { var b = cache.get(k); cache.delete(k); cache.set(k, b); return b; }
      if (!pending.has(k) && blobs[v][m][i]) {
        var p;
        if (canBitmap) p = createImageBitmap(blobs[v][m][i]);
        else p = new Promise(function (res, rej) { var im = new Image(); im.onload = function () { res(im); }; im.onerror = rej; im.src = URL.createObjectURL(blobs[v][m][i]); });
        pending.set(k, p);
        p.then(function (bm) {
          pending.delete(k); cache.set(k, bm);
          while (cache.size > LRU) { var first = cache.keys().next().value, old = cache.get(first); cache.delete(first); if (old && old.close) old.close(); }
          if (v === vname && Math.abs(i - idx) <= 3) draw();
        }).catch(function () { pending.delete(k); });
      }
      return null;
    }
    function prefetch(i) { for (var d = 1; d <= 4; d++) { var j = (i + d) % N; if (have(vname, j)) { bitmap(vname, 'cdm', j); bitmap(vname, 'wdm', j); } } }

    function draw() {
      var W = cv.width, H = cv.height; if (!W) return;
      var j = nearest(vname, idx), bc = null, bw = null;
      if (j >= 0) { bc = bitmap(vname, 'cdm', j); bw = bitmap(vname, 'wdm', j); }
      if (!(bc && bw)) {
        if (shown) return; // keep the last good frame on screen until the bitmap is ready
        if (vname === 'full' && poster.cdm.complete && poster.wdm.complete && poster.cdm.naturalWidth) { bc = poster.cdm; bw = poster.wdm; j = N - 1; }
        else { ctx.fillStyle = '#05070C'; ctx.fillRect(0, 0, W, H); return; }
      }
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      var showW = mode === 'wdm' || (mode === 'blink' && blinkW);
      if (mode === 'wipe') {
        ctx.drawImage(bc, 0, 0, W, H);
        var wx = Math.round(wipe * W);
        ctx.save(); ctx.beginPath(); ctx.rect(wx, 0, W - wx, H); ctx.clip(); ctx.drawImage(bw, 0, 0, W, H); ctx.restore();
      } else ctx.drawImage(showW ? bw : bc, 0, 0, W, H);
      shown = { j: j };
      hud(j);
    }
    function ageAt(i) { return meta ? meta.t_gyr[i] : 13.467; }
    function hud(j) {
      var a = meta ? meta.a[j] : 1, z = meta ? meta.z[j] : 0, t = ageAt(j);
      var ts = t < 1 ? Math.round(t * 1000) + ' million years' : t.toFixed(2) + ' billion years';
      $('#tlHudA').textContent = 'a = ' + a.toFixed(3) + ' · z = ' + (z < 10 ? z.toFixed(2) : z.toFixed(1));
      $('#tlHudT').textContent = ts + ' after the Big Bang';
      $('#tlA').textContent = a.toFixed(3); $('#tlZ').textContent = z < 10 ? z.toFixed(2) : z.toFixed(1);
      $('#tlT').textContent = (t < 1 ? Math.round(t * 1000) + ' Myr' : t.toFixed(2) + ' Gyr');
      $('#tlS').textContent = Math.round(a * 100) + '% of today';
      scrub.setAttribute('aria-valuetext', 'scale factor ' + a.toFixed(3) + ', redshift ' + z.toFixed(1) + ', ' + ts + ' after the Big Bang');
      var txt;
      if (vname === 'zoom') {
        txt = a < 0.12 ? 'The particles that will form the biggest halo are still spread out, tracing the initial ripples.' :
          a < 0.35 ? 'Small clumps collapse first along the filaments. In the cold run they are everywhere; in the warm run most never form.' :
          a < 0.7 ? 'The clumps fall together and merge. Cold-run pieces survive as satellites inside the growing halo.' :
          'Today the warm halo is smooth; the cold one is studded with satellites, which the finder subtracts from its central mass.';
      } else {
        txt = a < 0.1 ? 'Early on the universe is nearly smooth; the density contrasts are small and the two runs look almost identical.' :
          a < 0.25 ? 'Filaments and the first haloes condense. Small clumps appear throughout the cold run; in the warm run they are suppressed.' :
          a < 0.6 ? 'Haloes grow by merging and by accreting along filaments. The large-scale web is the same in both runs.' :
          'Today: the big filaments and the most massive haloes sit in the same places in both runs. What differs is the swarm of small clumps.';
      }
      var n = $('#tlNarr'); if (n.textContent !== txt) n.textContent = txt;
    }
    function setIdx(i, fromScrub) {
      idx = clamp(i, 0, N - 1);
      if (!fromScrub) scrub.value = idx;
      setRangeFill(scrub);
      draw(); prefetch(idx);
    }
    function setPlaying(p) {
      playing = p;
      playBtn.setAttribute('aria-label', p ? 'Pause' : 'Play');
      $('#tlPlayIcon').innerHTML = p ? '<path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z"/>' : '<path d="M8 5.5v13l11-6.5z"/>';
      if (p) { if (idx >= N - 1) setIdx(0); last = performance.now(); acc = 0; hold = 0; requestAnimationFrame(loop); }
    }
    var last = 0, acc = 0, hold = 0, blinkAcc = 0;
    function loop(t) {
      var dt = Math.min(0.1, (t - last) / 1000); last = t;
      if (mode === 'blink') { blinkAcc += dt; if (blinkAcc > 0.7) { blinkAcc = 0; blinkW = !blinkW; tags(); draw(); } }
      if (playing) {
        if (idx >= N - 1) { hold += dt; if (hold > 1.4) { hold = 0; setIdx(0); } }
        else {
          acc += dt * 20 * speed;
          while (acc >= 1) {
            acc -= 1;
            var nx = idx + 1;
            while (nx < N - 1 && !have(vname, nx)) nx++;           // skip frames still downloading
            var ready = cache.has(vname + 'cdm' + nx) && cache.has(vname + 'wdm' + nx);
            if (!ready) { bitmap(vname, 'cdm', nx); bitmap(vname, 'wdm', nx); acc = 0; break; } // buffer
            setIdx(nx);
          }
        }
      }
      if ((playing || mode === 'blink') && visible && !document.hidden) requestAnimationFrame(loop);
    }
    function kick() { last = performance.now(); requestAnimationFrame(loop); }
    function maybeAutoplay() {
      if (autoplayed || reduced() || !visible) return;
      var need = 0; for (var i = 0; i < N; i += 8) if (have('full', i)) need++;
      if (need >= Math.ceil(N / 8)) { autoplayed = true; setIdx(0); setPlaying(true); }
    }
    function tags() {
      if (mode === 'wipe') { tagL.style.opacity = 1; tagR.style.opacity = 1; tagL.textContent = 'CDM'; tagR.textContent = 'WDM · 0.28 keV'; }
      else {
        var w = mode === 'wdm' || (mode === 'blink' && blinkW);
        tagL.style.opacity = w ? 0 : 1; tagR.style.opacity = w ? 1 : 0;
      }
      view.classList.toggle('blink', mode !== 'wipe');
    }
    function scale() {
      var full = vname === 'full';
      $('#tlScaleTxt').textContent = full ? '5 h⁻¹ Mpc' : '1 h⁻¹ Mpc';
      $('#tlScaleBar').style.width = (full ? 5 / 20 : 1 / 4) * view.clientWidth + 'px';
    }

    playBtn.addEventListener('click', function () { setPlaying(!playing); });
    scrub.addEventListener('input', function () { if (playing) setPlaying(false); setIdx(+scrub.value, true); });
    seg($('[aria-label="View"]', view.parentNode.parentNode), 'view', function (v) { vname = v; shown = null; load(v); $('#tlLoad').style.opacity = 1; $('#tlLoad').style.width = (nLoaded[v] / (2 * N) * 100) + '%'; scale(); draw(); });
    seg($('[aria-label="Comparison mode"]'), 'mode', function (m) { mode = m; blinkAcc = 0; blinkW = false; tags(); draw(); if (m === 'blink') kick(); });
    seg($('[aria-label="Playback speed"]'), 'speed', function (s) { speed = +s; });
    function setWipe(x) { wipe = clamp(x, 0, 1); handle.style.left = (wipe * 100) + '%'; if (mode === 'wipe') draw(); }
    var dragging = false;
    view.addEventListener('pointerdown', function (e) {
      if (mode !== 'wipe') { if (mode === 'blink') { blinkW = !blinkW; tags(); draw(); } return; }
      dragging = true; try { view.setPointerCapture(e.pointerId); } catch (er) {}
      var r = view.getBoundingClientRect(); setWipe((e.clientX - r.left) / r.width);
    });
    view.addEventListener('pointermove', function (e) { if (!dragging) return; var r = view.getBoundingClientRect(); setWipe((e.clientX - r.left) / r.width); });
    ['pointerup', 'pointercancel'].forEach(function (ev) { view.addEventListener(ev, function () { dragging = false; }); });
    view.addEventListener('keydown', function (e) {
      if (e.key === ' ' || e.key === 'k') { e.preventDefault(); setPlaying(!playing); }
      else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault(); var d = e.key === 'ArrowRight' ? 1 : -1;
        if (e.shiftKey) setWipe(wipe + d * 0.05); else { if (playing) setPlaying(false); setIdx(idx + d); }
      } else if (e.key === 'Home') { e.preventDefault(); setIdx(0); } else if (e.key === 'End') { e.preventDefault(); setIdx(N - 1); }
      else if (e.key === 'b' || e.key === 'B') { $('[data-mode="' + (mode === 'blink' ? 'wipe' : 'blink') + '"]').click(); }
    });
    if (window.IntersectionObserver) new IntersectionObserver(function (es) {
      visible = es[0].isIntersecting;
      if (!visible && playing) { pausedByVis = true; setPlaying(false); }
      else if (visible && pausedByVis) { pausedByVis = false; setPlaying(true); }
      else if (visible) { maybeAutoplay(); if (mode === 'blink') kick(); }
    }, { threshold: 0.15 }).observe(view);
    document.addEventListener('visibilitychange', function () { if (!document.hidden && (playing || mode === 'blink')) kick(); });

    jget('assets/timelapse.json').then(function (m) {
      meta = m; N = m.n; scrub.max = N - 1; idx = N - 1; scrub.value = idx; setRangeFill(scrub);
      $('.timeaxis span').textContent = 'a = ' + m.a[0].toFixed(2) + ' · z = ' + Math.round(m.z[0]);
      size(); scale(); hud(idx); load('full');
    }).catch(function () { $('#tlNarr').textContent = 'The time-lapse data could not be loaded. Serve the site over HTTP (for example python -m http.server) rather than opening the file directly.'; });
    size(); setRangeFill(scrub); scale();
    window.addEventListener('resize', scale);
  })();

  // ------------------------------------------------------------------ 2D map wipe
  (function map2d() {
    var v = $('#map2d'), top = $('#map2dTop'), h = $('#map2dHandle'), x = 0.5, drag = false;
    function set(p) { x = clamp(p, 0, 1); top.style.clipPath = 'inset(0 0 0 ' + (x * 100) + '%)'; h.style.left = (x * 100) + '%'; }
    v.addEventListener('pointerdown', function (e) { drag = true; try { v.setPointerCapture(e.pointerId); } catch (er) {} var r = v.getBoundingClientRect(); set((e.clientX - r.left) / r.width); });
    v.addEventListener('pointermove', function (e) { if (drag) { var r = v.getBoundingClientRect(); set((e.clientX - r.left) / r.width); } });
    ['pointerup', 'pointercancel'].forEach(function (ev) { v.addEventListener(ev, function () { drag = false; }); });
    v.addEventListener('keydown', function (e) { if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); set(x + (e.key === 'ArrowRight' ? 0.05 : -0.05)); } });
  })();

  // ------------------------------------------------------------------ data-driven sections
  Promise.all([jget('assets/figure_data_v51.json'), jget('assets/pairs3d.json')]).then(function (res) {
    var FD = res[0], PR = res[1];
    var pairs = buildPairs(PR);
    window.CosmoPairs = pairs;
    twin(pairs);
    depthChart(FD);
    sandbox(pairs);
    tail(pairs, FD);
    seeds(FD);
    satellites(FD);
    nfw(FD);
    suppression(FD);
    drift(FD);
    growth(FD);
    document.dispatchEvent(new CustomEvent('pairs-ready', { detail: pairs }));
  }).catch(function (e) {
    $$('.chart').forEach(function (c) { if (!c.firstChild) c.innerHTML = '<p class="err">Data could not be loaded (' + String(e.message || e) + '). Serve the site over HTTP.</p>'; });
  });

  // matched pairs: columnar -> per-pair objects with cumulative satellite sums for fast add-back
  function buildPairs(PR) {
    var out = {};
    Object.keys(PR.suites).forEach(function (s) {
      out[s] = {};
      Object.keys(PR.suites[s]).forEach(function (m) {
        var c = PR.suites[s][m], n = c.seed.length, list = [];
        for (var i = 0; i < n; i++) {
          var p = { i: i, seed: c.seed[i], ids: c.ids[i], fc: c.fof_c[i], fw: c.fof_w[i], ec: c.excl_c[i], ew: c.excl_w[i], ic: c.incl_c[i], iw: c.incl_w[i],
            m2c: c.m200c_c[i], m2w: c.m200c_w[i], mmc: c.m200m_c[i], mmw: c.m200m_w[i], pc: c.pos_c[i], pw: c.pos_w[i], sc: c.sats_c[i], sw: c.sats_w[i] };
          p.lr = Math.log(p.ew / p.fw) - Math.log(p.ec / p.fc);
          p.sub = (p.iw > p.ew + 1e-6) || (p.ic > p.ec + 1e-6);
          list.push(p);
        }
        out[s][m] = list;
      });
    });
    return out;
  }
  function addBack(excl, sats, thr) { var a = excl; for (var k = sats.length - 1; k >= 0; k--) { if (sats[k] < thr * (1 - 1e-4)) a += sats[k]; else break; } return a; }
  function lrAt(p, thr) {
    if (thr <= 20) return p.lr;
    return Math.log(addBack(p.ew, p.sw, thr) / p.fw) - Math.log(addBack(p.ec, p.sc, thr) / p.fc);
  }
  function subAt(p, thr) {
    if (thr <= 20) return p.sub;
    return (p.iw > addBack(p.ew, p.sw, thr) + 1e-6) || (p.ic > addBack(p.ec, p.sc, thr) + 1e-6);
  }
  function popStats(list, thr) {
    var lr = list.map(function (p) { return lrAt(p, thr); });
    var ns = list.filter(function (p) { return subAt(p, thr); }).length;
    return { med: Math.exp(median(lr)), mean: Math.exp(mean(lr)), psub: ns / list.length, n: list.length };
  }
  var KEV = { 300: '0.56', 1000: '0.39', 3000: '0.28' };

  // ------------------------------------------------------------------ 3. matched-twin explorer
  function twin(pairs) {
    var st = { s: 'L20', m: '3000', thr: 20, pos: 0, sc: 'share' }, list, sorted;
    var thrIn = $('#twinThr');
    var strip = chart($('#twinStrip'), drawStrip, function (W) { return W < 500 ? 78 : 86; });
    function thrFromSlider() { var Mhm = +st.m; var t = Math.exp(Math.log(20) + thrIn.value / 1000 * (Math.log(Mhm) - Math.log(20))); return t; }
    function sliderFromThr(t) { var Mhm = +st.m; thrIn.value = Math.round((Math.log(t) - Math.log(20)) / (Math.log(Mhm) - Math.log(20)) * 1000); }
    function setData() {
      list = pairs[st.s][st.m];
      sorted = list.slice().sort(function (a, b) { return a.lr - b.lr; });
      st.pos = clamp(st.pos, 0, sorted.length - 1);
    }
    function cur() { return sorted[st.pos]; }
    function drawStrip(svg, W, H) {
      var m = { l: 12, r: 12, t: 10, b: 22 };
      var lrs = list.map(function (p) { return lrAt(p, st.thr); });
      var lo = Math.min(-0.12, Math.min.apply(null, lrs)), hi = Math.max(0.3, Math.max.apply(null, lrs));
      var x = lin(lo, hi, m.l, W - m.r);
      var g = S('g', null, svg);
      (W < 560 ? [0.9, 1, 1.2, 1.4] : [0.9, 1, 1.1, 1.2, 1.3, 1.4, 1.5]).forEach(function (r) { var lr = Math.log(r); if (lr < lo || lr > hi) return; S('line', { x1: x(lr), x2: x(lr), y1: m.t, y2: H - m.b, class: r === 1 ? 'ref' : '', stroke: r === 1 ? null : 'var(--border)' }, g); S('text', { x: x(lr), y: H - 6, 'text-anchor': 'middle' }, g, (r === 1 ? 'r = ' : '') + r.toFixed(1)); });
      var c = cur();
      list.forEach(function (p, i) {
        var lr = lrs[i], jy = ((p.i * 0.6180339887) % 1);
        var y = m.t + 4 + jy * (H - m.t - m.b - 8), sub = subAt(p, st.thr), tie = Math.abs(lr) < 1e-9;
        S('circle', { cx: x(lr), cy: y, r: list.length > 600 ? 2.2 : 3, fill: tie ? 'var(--wdm-fill)' : sub ? 'var(--depth)' : 'var(--ink-3)', opacity: p === c ? 1 : 0.7 }, g);
        p._sx = x(lr); p._sy = y;
      });
      if (c) { S('circle', { cx: c._sx, cy: c._sy, r: 8, fill: 'none', stroke: 'var(--ink)', 'stroke-width': 2 }, g); }
      var ps = popStats(list, st.thr);
      S('line', { x1: x(Math.log(ps.mean)), x2: x(Math.log(ps.mean)), y1: m.t - 4, y2: H - m.b, stroke: 'var(--wdm)', 'stroke-width': 2, 'stroke-dasharray': '5 3' }, g);
      S('text', { x: x(Math.log(ps.mean)) + 4, y: m.t + 2, fill: 'var(--wdm)', style: 'fill:var(--wdm);font-size:11px' }, g, 'mean');
      svg.setAttribute('aria-label', list.length + ' matched pairs ordered by double ratio. Selected pair r = ' + f3(Math.exp(lrAt(c, st.thr))));
    }
    $('#twinStrip').addEventListener('click', function (e) {
      var r = strip.svg.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, best = null, bd = 1e9;
      list.forEach(function (p) { var d = Math.pow(p._sx - mx, 2) + Math.pow(p._sy - my, 2) * 0.3; if (d < bd) { bd = d; best = p; } });
      if (best) { st.pos = sorted.indexOf(best); update(); }
    });

    function haloSvg(svg, fof, excl, sats, thr, maxFof, warm, gid) {
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      var defs = S('defs', null, svg), rg = S('radialGradient', { id: gid }, defs);
      var col = warm ? '255,158,68' : '110,178,255';
      S('stop', { offset: '0', 'stop-color': 'rgba(255,255,255,0.95)' }, rg);
      S('stop', { offset: '0.25', 'stop-color': 'rgba(' + col + ',0.85)' }, rg);
      S('stop', { offset: '1', 'stop-color': 'rgba(' + col + ',0.08)' }, rg);
      var R = 86 * Math.sqrt(fof / maxFof);
      var ex = addBack(excl, sats, thr);
      S('circle', { cx: 0, cy: 0, r: R, fill: 'none', stroke: 'rgba(200,210,230,0.35)', 'stroke-dasharray': '2 3' }, svg);
      S('circle', { cx: 0, cy: 0, r: R * Math.sqrt(Math.min(1, ex / fof)), fill: 'url(#' + gid + ')' }, svg);
      var nDraw = Math.min(sats.length, 90);
      for (var k = 0; k < nDraw; k++) {
        var s = sats[k], rs = Math.max(1.1, R * Math.sqrt(s / fof)), ang = k * 2.39996 + (warm ? 0.7 : 0.2);
        var rho = R * (0.38 + 0.5 * Math.sqrt((k + 0.5) / Math.max(nDraw, 1)));
        var cx = rho * Math.cos(ang), cy = rho * Math.sin(ang), subd = s >= thr * (1 - 1e-4);
        if (subd) {
          S('circle', { cx: cx, cy: cy, r: rs, fill: 'rgba(255,158,68,0.9)' }, svg);
          S('circle', { cx: cx, cy: cy, r: rs + 2.4, fill: 'none', stroke: '#FFB877', 'stroke-width': 0.9, 'stroke-dasharray': '2 1.6' }, svg);
        } else S('circle', { cx: cx, cy: cy, r: rs, fill: 'rgba(' + col + ',0.35)' }, svg);
      }
    }
    function bars(p) {
      var host = $('#twinBars'); host.innerHTML = '';
      var maxF = Math.max(p.fc, p.fw);
      [['CDM', 'cdm', p.fc, p.ec, p.ic, p.m2c, p.sc], ['WDM', 'wdm', p.fw, p.ew, p.iw, p.m2w, p.sw]].forEach(function (r) {
        var fof = r[2], ex = addBack(r[3], r[6], st.thr), inc = r[4], m2 = r[5];
        var den = st.sc === 'share' ? fof : maxF;
        var a = ex / den * 100, b = Math.max(0, inc - ex) / den * 100, c = Math.max(0, fof - inc) / den * 100;
        var row = document.createElement('div'); row.className = 'barrow';
        row.innerHTML = '<span class="who ' + r[1] + '">' + r[0] + '</span><div class="bartrack" role="img" aria-label="' + r[0] + ': central ' + grp(ex) + ', subtracted satellites ' + grp(inc - ex) + ', unbound ' + grp(fof - inc) + ' of ' + grp(fof) + ' FoF particles">' +
          '<span class="seg-b" style="left:0;width:' + a + '%;background:var(--depth)"></span>' +
          '<span class="seg-b" style="left:' + a + '%;width:' + b + '%;background:var(--wdm-fill)"></span>' +
          '<span class="seg-b" style="left:' + (a + b) + '%;width:' + c + '%;background:var(--ghost)"></span>' +
          '<span class="m200" style="left:' + Math.min(100, m2 / den * 100) + '%"></span></div>';
        host.appendChild(row);
      });
    }
    function update() {
      var p = cur(); if (!p) return;
      var thr = st.thr, ec = addBack(p.ec, p.sc, thr), ew = addBack(p.ew, p.sw, thr);
      var maxF = Math.max(p.fc, p.fw);
      haloSvg($('#haloC'), p.fc, p.ec, p.sc, thr, maxF, false, 'gC');
      haloSvg($('#haloW'), p.fw, p.ew, p.sw, thr, maxF, true, 'gW');
      var nsc = p.sc.filter(function (s) { return s >= thr * (1 - 1e-4); }).length, nsw = p.sw.filter(function (s) { return s >= thr * (1 - 1e-4); }).length;
      $('#haloCm').textContent = grp(p.fc) + ' particles · ' + nsc + ' subtracted';
      $('#haloWm').textContent = grp(p.fw) + ' particles · ' + nsw + ' subtracted';
      bars(p);
      var r = (ew / p.fw) / (ec / p.fc);
      $('#twinFormula').innerHTML = '<span>r =</span><span class="frac"><span class="wdm">' + grp(ew) + ' / ' + grp(p.fw) + '</span><span class="cdm">' + grp(ec) + ' / ' + grp(p.fc) + '</span></span>' +
        '<span class="eq">=</span><span class="frac"><span class="wdm">' + f3(ew / p.fw) + '</span><span class="cdm">' + f3(ec / p.fc) + '</span></span><span class="eq">=</span><span class="big">' + f3(r) + '</span>';
      var b = [];
      b.push('<span class="badge">FoF mass W/C ' + f3(p.fw / p.fc) + '</span>');
      b.push('<span class="badge">incl/FoF ' + f3((p.iw / p.fw) / (p.ic / p.fc)) + '</span>');
      b.push('<span class="badge">M<sub>200c</sub>/FoF ' + f3((p.m2w / p.fw) / (p.m2c / p.fc)) + '</span>');
      b.push('<span class="badge">' + (p.ids ? 'matched by particle IDs' : 'Lagrangian fallback') + '</span>');
      b.push('<span class="badge">' + (st.s === 'L20' ? 'seed ' + p.seed + ' · 128³/L20' : '256³/L40') + '</span>');
      $('#twinBadges').innerHTML = b.join('');
      $('#twinWhich').textContent = 'pair ' + (st.pos + 1) + ' of ' + sorted.length + ' (ordered by native r)';
      var depth = +st.m / thr;
      $('#twinThrOut').textContent = Math.round(thr) + ' particles';
      thrIn.setAttribute('aria-valuetext', 'Satellites of at least ' + Math.round(thr) + ' particles are subtracted; depth ' + depth.toFixed(1));
      setRangeFill(thrIn);
      var ps = popStats(list, thr);
      $('#twinPop').innerHTML = (thr <= 20 ? 'Native finder (n<sub>min</sub> = 20, depth ' + (+st.m / 20).toFixed(0) + ')' : 'Depth N<sub>hm</sub>/n<sub>thr</sub> = <b>' + depth.toFixed(1) + '</b>') +
        ' · all ' + ps.n + ' pairs: median <b>' + f3(ps.med) + '</b>, mean exp⟨ln r⟩ <b>' + f3(ps.mean) + '</b>, p<sub>sub</sub> <b>' + f3(ps.psub, 2) + '</b>';
      strip.render();
    }
    function pick(kind) {
      var k = 0;
      if (kind === 'median') k = sorted.length >> 1;
      else if (kind === 'max') k = sorted.length - 1;
      else if (kind === 'min') k = 0;
      else if (kind === 'tie') { k = -1; for (var i = 0; i < sorted.length; i++) if (Math.abs(sorted[i].lr) < 1e-12) { k = i; break; } if (k < 0) { $('#twinWhich').textContent = 'No exact ties in this sample.'; return; } }
      else if (kind === 'rich') { var best = -1; sorted.forEach(function (p, i) { var s = (p.ic - p.ec) / p.fc; if (s > best) { best = s; k = i; } }); }
      st.pos = k; update();
    }
    seg($('#twinModel'), 'm', function (m) { var t = st.thr; st.m = m; setData(); st.thr = clamp(t, 20, +m); sliderFromThr(st.thr); st.pos = sorted.length >> 1; update(); });
    seg($('#twinSuite'), 's', function (s) { st.s = s; setData(); st.pos = sorted.length >> 1; update(); });
    seg($('#twinScale'), 'sc', function (s) { st.sc = s; bars(cur()); });
    $$('#twinChips button').forEach(function (b) { b.addEventListener('click', function () { pick(b.dataset.pick); }); });
    $('#twinPrev').addEventListener('click', function () { st.pos = Math.max(0, st.pos - 1); update(); });
    $('#twinNext').addEventListener('click', function () { st.pos = Math.min(sorted.length - 1, st.pos + 1); update(); });
    thrIn.addEventListener('input', function () { st.thr = thrFromSlider(); update(); });
    setData(); st.pos = sorted.length >> 1; update();

    window.CosmoTwin = {
      select: function (suite, model, idx) {
        $('#twinSuite [data-s="' + suite + '"]').click(); $('#twinModel [data-m="' + model + '"]').click();
        var p = pairs[suite][model][idx]; st.pos = sorted.indexOf(p); update();
      }
    };
  }

  // ------------------------------------------------------------------ 4a. paper depth chart
  function depthChart(FD) {
    var F2 = FD.fig2_depth, state = 'native_nmin20', stat = 'median', disp = {}, stop = null;
    var T4 = { 250: { native_nmin20: 1.053, depth_R15: null, 'depth_R12.5': 1.053, depth_R5: 1.002 }, 750: { native_nmin20: 1.129, depth_R15: 1.067, 'depth_R12.5': 1.052, depth_R5: 0.998 } };
    var SER = [
      { k: '2d_seed1_6144', lab: '2D · 6144², seed 1', shape: 'circle', col: 'var(--s2d)', fill: true, dx: 0.93 },
      { k: '2d_seed1_3072', lab: '2D · 3072², seed 1', shape: 'circle', col: 'var(--s2d)', fill: false, dx: 0.93, medianOnly: true },
      { k: '2d_seeds3072', lab: '2D · 3072², seeds 2–11', shape: 'square', col: 'var(--s2d)', fill: false, dx: 1.08, medianOnly: true },
      { k: '3d_128_combined', lab: '3D · 128³, 5 seeds', shape: 'diamond', col: 'var(--depth)', fill: true, dx: 1.0 },
      { k: '3d_L40', lab: '3D · 256³/L40', shape: 'circle', col: 'var(--depth)', fill: false, dx: 1.08 },
      { k: '3d_256_L20', lab: '3D · 256³/L20', shape: 'tri', col: 'var(--depth)', fill: true, dx: 1.0 }
    ];
    function pts(ser, stt, sta) {
      var o = {};
      if (ser.k === '2d_seed1_3072') { if (sta === 'mean') return o; [250, 750].forEach(function (n) { var v = T4[n][stt]; if (v != null) o[n] = { v: v, lo: v, hi: v }; }); return o; }
      var arr = (F2[ser.k] || {})[stt] || [];
      arr.forEach(function (e) {
        if (ser.k === '2d_seeds3072') { if (sta === 'mean') return; o[e.N_hm] = { v: e.mean, lo: e.mean - e.sd, hi: e.mean + e.sd }; }
        else if (sta === 'mean') o[e.N_hm] = { v: e.gmean, lo: e.gmean_lo, hi: e.gmean_hi };
        else o[e.N_hm] = { v: e.v, lo: e.lo, hi: e.hi };
      });
      return o;
    }
    function target() { var t = {}; SER.forEach(function (s) { var p = pts(s, state, stat); for (var n in p) t[s.k + '|' + n] = p[n]; }); return t; }
    var ch = chart($('#depthChart'), draw, function (W) { return W < 560 ? 340 : 420; });
    function draw(svg, W, H) {
      var m = { l: 52, r: 14, t: 14, b: 44 };
      var x = logS(22, 36000, m.l, W - m.r), y = lin(0.96, 1.42, H - m.b, m.t);
      axes(svg, { x: x, y: y, W: W, H: H, m: m, xt: W < 560 ? [30, 300, 3000, 24000] : [30, 100, 250, 750, 3000, 10000, 24000], yt: [1.0, 1.1, 1.2, 1.3, 1.4], yf: function (v) { return v.toFixed(1); }, xf: supNum, xlab: 'N_hm: half-mode mass in particles of the run', ylab: stat === 'mean' ? 'mean shift exp⟨ln r⟩' : 'median double ratio r' });
      S('line', { x1: m.l, x2: W - m.r, y1: y(1), y2: y(1), class: 'ref' }, svg);
      var nat = {}; SER.forEach(function (s) { var p = pts(s, 'native_nmin20', stat); for (var n in p) nat[s.k + '|' + n] = p[n]; });
      var gh = S('g', null, svg);
      if (state !== 'native_nmin20') SER.forEach(function (s) {
        var keys = Object.keys(nat).filter(function (k) { return k.indexOf(s.k + '|') === 0; }).sort(function (a, b) { return +a.split('|')[1] - +b.split('|')[1]; });
        if (keys.length > 1) S('path', { d: keys.map(function (k, i) { return (i ? 'L' : 'M') + x(+k.split('|')[1] * s.dx) + ' ' + y(nat[k].v); }).join(''), fill: 'none', stroke: 'var(--ghost)', 'stroke-width': 1.5, 'stroke-dasharray': '3 3' }, gh);
        keys.forEach(function (k) { marker(gh, s.shape, x(+k.split('|')[1] * s.dx), y(nat[k].v), 4, 'var(--ghost)'); });
      });
      var g = S('g', null, svg);
      SER.forEach(function (s) {
        var keys = Object.keys(disp).filter(function (k) { return k.indexOf(s.k + '|') === 0 && disp[k].o > 0.01; }).sort(function (a, b) { return +a.split('|')[1] - +b.split('|')[1]; });
        if (keys.length > 1) S('path', { d: keys.map(function (k, i) { return (i ? 'L' : 'M') + x(+k.split('|')[1] * s.dx) + ' ' + y(disp[k].v); }).join(''), fill: 'none', stroke: s.col, 'stroke-width': 1.6, opacity: 0.55 }, g);
        keys.forEach(function (k) {
          var d = disp[k], px = x(+k.split('|')[1] * s.dx), gg = S('g', { opacity: d.o }, g);
          if (d.hi > d.lo) { S('line', { x1: px, x2: px, y1: y(Math.min(d.hi, 1.42)), y2: y(Math.max(d.lo, 0.96)), stroke: s.col, 'stroke-width': 1.6 }, gg); }
          marker(gg, s.shape, px, y(clamp(d.v, 0.96, 1.42)), s.shape === 'diamond' ? 4.6 : 5, s.fill ? s.col : 'var(--bg-elev)', s.col);
        });
      });
    }
    function go() {
      var to = target(), from = {}, k;
      for (k in disp) from[k] = disp[k];
      var all = {}; for (k in from) all[k] = 1; for (k in to) all[k] = 1;
      if (stop) stop();
      stop = tween(420, function (t) {
        var d = {};
        for (var key in all) {
          var a = from[key], b = to[key];
          if (a && b) d[key] = { v: a.v + (b.v - a.v) * t, lo: a.lo + (b.lo - a.lo) * t, hi: a.hi + (b.hi - a.hi) * t, o: a.o + (1 - a.o) * t };
          else if (b) d[key] = { v: b.v, lo: b.lo, hi: b.hi, o: t };
          else if (a) d[key] = { v: a.v, lo: a.lo, hi: a.hi, o: a.o * (1 - t) };
        }
        disp = d; ch.render();
      });
      text();
    }
    function vals(k) { var p = pts(SER.filter(function (s) { return s.k === k; })[0], state, stat); return Object.keys(p).sort(function (a, b) { return a - b; }).map(function (n) { return f3(p[n].v); }).join(', '); }
    function text() {
      var name = { native_nmin20: 'Native depth (n_min = 20)', depth_R15: 'Depth 15', 'depth_R12.5': 'Depth 12.5', depth_R5: 'Depth 5' }[state];
      $('#depthRead').innerHTML = '<b>' + name + ', ' + (stat === 'mean' ? 'mean shift' : 'median') + '.</b> 2D 6144²: ' + vals('2d_seed1_6144') + ' · 3D 128³: ' + vals('3d_128_combined') + ' · L40: ' + vals('3d_L40') + ' · 256³/L20: ' + vals('3d_256_L20');
      var notes = {
        native_nmin20: 'At native depth the bias grows with N<sub>hm</sub> because a heavier half-mode mass lets the finder subtract relatively smaller satellites. The same physical 2D model gives 1.129 at 3072² and 1.215 at 6144² simply because the finer run is deeper.',
        depth_R15: 'At fixed depth 15 about 90% of the 2D growth is gone: the growth in ln r across M<sub>hm</sub> = 300 to 10⁴ falls from 0.199 to 0.020. What remains, +1.5% per factor of 3 in M<sub>hm</sub> (p = 0.017), is a small real trend.',
        'depth_R12.5': 'The resolution test: the physical M<sub>hm</sub> = 3000 model gives 1.052 at 3072² and 1.051 at 6144² at depth 12.5, against 1.129 and 1.215 natively. The apparent resolution dependence was depth.',
        depth_R5: 'At depth 5 only satellites above a fifth of the half-mode mass are subtracted, and the 2D medians are 0.994–1.030; the 3D medians are at most 1.005.'
      };
      var n = notes[state];
      if (stat === 'mean') n = 'The mean shift does not vanish at fixed depth: in 3D it is 1.034, 1.048 and 1.050 at depth 15 (128³), within the 2D range of 1.010–1.072. The pairs that still have satellites to subtract keep a similar conditional shift; fixed depth mainly changes how many pairs have any.';
      $('#depthNote').innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 3v3M12 18v3M3 12h3M18 12h3"/><circle cx="12" cy="12" r="4"/></svg><div>' + n + '</div>';
    }
    $('#depthLegend').innerHTML = SER.map(function (s) { return '<span>' + legendIcon(s.shape, s.fill ? s.col : 'none', s.col) + s.lab + '</span>'; }).join('') + '<span>' + legendIcon('circle', 'var(--ghost)') + 'native (for reference)</span>';
    seg($('#depthSeg'), 'd', function (d) { state = d; go(); });
    seg($('#depthStat'), 'st', function (s) { state = state; stat = s; go(); });
    disp = {}; var t0 = target(); for (var k in t0) disp[k] = { v: t0[k].v, lo: t0[k].lo, hi: t0[k].hi, o: 1 };
    ch.render(); text();
  }

  // ------------------------------------------------------------------ 4b. live 3D depth sandbox
  function sandbox(pairs) {
    var suite = 'L20', stat = 'both', curves = {}, hover = null;
    var MODELS = [{ m: '300', col: 'var(--cdm)' }, { m: '1000', col: 'var(--s2d)' }, { m: '3000', col: 'var(--wdm)' }];
    function compute() {
      curves = {};
      MODELS.forEach(function (o) {
        var list = pairs[suite][o.m], Mhm = +o.m, Rmax = Mhm / 20, arr = [];
        var nPts = 44;
        for (var j = 0; j <= nPts; j++) {
          var R = Math.exp(Math.log(1) + j / nPts * Math.log(Rmax)), thr = Mhm / R;
          var s = popStats(list, thr); arr.push({ R: R, med: s.med, mean: s.mean, psub: s.psub });
        }
        curves[o.m] = arr;
      });
    }
    var ch = chart($('#sandChart'), draw, function (W) { return W < 560 ? 320 : 380; });
    var X;
    function draw(svg, W, H) {
      var m = { l: 52, r: 16, t: 14, b: 44 };
      var x = logS(1, 170, m.l, W - m.r), y = lin(0.985, 1.1, H - m.b, m.t); X = x;
      axes(svg, { x: x, y: y, W: W, H: H, m: m, xt: [1, 2, 5, 12.5, 15, 50, 150], yt: [1.0, 1.02, 1.04, 1.06, 1.08, 1.1], yf: function (v) { return v.toFixed(2); }, xlab: 'finder depth N_hm / n_thr (deeper →)', ylab: 'double ratio r' });
      S('line', { x1: m.l, x2: W - m.r, y1: y(1), y2: y(1), class: 'ref' }, svg);
      [5, 12.5, 15].forEach(function (R) { S('line', { x1: x(R), x2: x(R), y1: m.t, y2: H - m.b, stroke: 'var(--border-ui)', 'stroke-dasharray': '2 4' }, svg); });
      MODELS.forEach(function (o) {
        var c = curves[o.m];
        if (stat !== 'mean') S('path', { d: c.map(function (p, i) { return (i ? 'L' : 'M') + x(p.R) + ' ' + y(clamp(p.med, 0.985, 1.1)); }).join(''), fill: 'none', stroke: o.col, 'stroke-width': 2.4 }, svg);
        if (stat !== 'median') S('path', { d: c.map(function (p, i) { return (i ? 'L' : 'M') + x(p.R) + ' ' + y(clamp(p.mean, 0.985, 1.1)); }).join(''), fill: 'none', stroke: o.col, 'stroke-width': 2, 'stroke-dasharray': '6 4' }, svg);
        var e = c[c.length - 1];
        if (stat !== 'mean') marker(svg, 'circle', x(e.R), y(e.med), 4.5, o.col);
        if (stat !== 'median') marker(svg, 'diamond', x(e.R), y(e.mean), 4.5, 'var(--bg-elev)', o.col);
      });
      S('text', { x: x(15) + 4, y: m.t + 10 }, svg, 'depth 15');
      if (hover) {
        S('line', { x1: x(hover), x2: x(hover), y1: m.t, y2: H - m.b, stroke: 'var(--ink-2)' }, svg);
      }
    }
    function read(R) {
      var parts = MODELS.map(function (o) {
        var c = curves[o.m], Rmax = +o.m / 20;
        if (R > Rmax * 1.0001) return '<span style="color:' + o.col + '">M<sub>hm</sub> ' + o.m + '</span>: deeper than native';
        var best = c.reduce(function (a, b) { return Math.abs(Math.log(b.R / R)) < Math.abs(Math.log(a.R / R)) ? b : a; });
        return '<span style="color:' + o.col + '">M<sub>hm</sub> ' + o.m + '</span>: median <b>' + f3(best.med) + '</b>, mean <b>' + f3(best.mean) + '</b>';
      });
      $('#sandRead').innerHTML = 'Depth ' + (R < 10 ? R.toFixed(1) : Math.round(R)) + ' · ' + parts.join(' · ');
    }
    function exact15() {
      var parts = MODELS.map(function (o) { var s = popStats(pairs[suite][o.m], +o.m / 15); return '<span style="color:' + o.col + '">' + o.m + '</span>: median <b>' + f3(s.med) + '</b>, mean <b>' + f3(s.mean) + '</b>'; });
      $('#sandRead').innerHTML = 'At depth 15 (' + (suite === 'L20' ? '128³, five seeds' : 'L40') + '): ' + parts.join(' · ') + '. Solid lines: median; dashed: mean. Hover or drag across the chart to read values.';
    }
    function pointer(e) { var r = ch.svg.getBoundingClientRect(); if (!X) return; var R = clamp(X.inv(e.clientX - r.left), 1, 150); hover = R; ch.render(); read(R); }
    ch.svg.addEventListener('pointermove', pointer);
    ch.svg.addEventListener('pointerdown', pointer);
    ch.svg.addEventListener('pointerleave', function () { hover = null; ch.render(); exact15(); });
    ch.svg.style.touchAction = 'pan-y';
    $('#sandLegend').innerHTML = MODELS.map(function (o) { return '<span><svg viewBox="0 0 14 14"><path d="M1 7h12" stroke="' + o.col + '" stroke-width="2.4"/></svg>M<sub>hm</sub> ' + o.m + ' (' + KEV[o.m] + ' keV)</span>'; }).join('') +
      '<span><svg viewBox="0 0 14 14"><path d="M1 7h12" stroke="var(--ink-2)" stroke-width="2"/></svg>median</span><span><svg viewBox="0 0 14 14"><path d="M1 7h12" stroke="var(--ink-2)" stroke-width="2" stroke-dasharray="4 3"/></svg>mean exp⟨ln r⟩</span><span>' + legendIcon('circle', 'var(--ink-3)') + 'native depth N<sub>hm</sub>/20</span>';
    seg($('#sandSuite'), 's', function (s) { suite = s; compute(); ch.render(); exact15(); });
    seg($('#sandStat'), 'st', function (s) { stat = s; ch.render(); });
    compute(); ch.render(); exact15();
  }

  // ------------------------------------------------------------------ 5. spike and tail
  function tail(pairs, FD) {
    var st = { m: '300', s: 'L20' };
    var hc = chart($('#histChart'), drawHist, function (W) { return W < 500 ? 280 : 320; });
    var dc = chart($('#decompChart'), drawDec, function () { return 150; });
    function data() { return pairs[st.s][st.m]; }
    function drawHist(svg, W, H) {
      var list = data(), m = { l: 44, r: 12, t: 16, b: 42 };
      var lo = -0.12, hi = 0.36, nb = 40, w = (hi - lo) / nb;
      var sub = new Array(nb).fill(0), none = new Array(nb).fill(0), ties = 0;
      list.forEach(function (p) {
        if (Math.abs(p.lr) < 1e-9) { ties++; return; }
        var b = clamp(Math.floor((p.lr - lo) / w), 0, nb - 1);
        if (p.sub) sub[b]++; else none[b]++;
      });
      var ymax = Math.max(ties, Math.max.apply(null, sub.map(function (v, i) { return v + none[i]; })));
      var x = lin(lo, hi, m.l, W - m.r), y = lin(0, ymax * 1.08, H - m.b, m.t);
      var yt = []; var step = Math.pow(10, Math.floor(Math.log10(ymax))) * (ymax / Math.pow(10, Math.floor(Math.log10(ymax))) > 5 ? 2 : 1); for (var v = 0; v <= ymax * 1.05; v += step) yt.push(v);
      axes(svg, { x: x, y: y, W: W, H: H, m: m, xt: [0.9, 1, 1.1, 1.2, 1.3, 1.4].map(Math.log), xf: function (v) { return Math.exp(v).toFixed(1); }, yt: yt, xlab: 'per-pair double ratio r (log scale)', ylab: 'pairs' });
      for (var b = 0; b < nb; b++) {
        var x0 = x(lo + b * w) + 0.5, bw = Math.max(1, x(lo + (b + 1) * w) - x(lo + b * w) - 1);
        if (sub[b]) S('rect', { x: x0, y: y(sub[b]), width: bw, height: y(0) - y(sub[b]), fill: 'var(--depth)' }, svg);
        if (none[b]) S('rect', { x: x0, y: y(sub[b] + none[b]), width: bw, height: y(sub[b]) - y(sub[b] + none[b]), fill: 'var(--ink-3)', opacity: 0.8 }, svg);
      }
      if (ties) { S('rect', { x: x(0) - 2.5, y: y(ties), width: 5, height: y(0) - y(ties), fill: 'var(--wdm-fill)' }, svg); S('text', { x: x(0) + 6, y: y(ties) + 4, style: 'fill:var(--wdm)' }, svg, ties + ' exact ties'); }
      var lr = list.map(function (p) { return p.lr; }), md = median(lr), mn = mean(lr);
      S('line', { x1: x(md), x2: x(md), y1: m.t - 6, y2: H - m.b, stroke: 'var(--ink)', 'stroke-width': 2 }, svg);
      S('text', { x: x(md) - 4, y: m.t - 8 + 10, 'text-anchor': 'end', style: 'fill:var(--ink)' }, svg, 'median ' + f3(Math.exp(md)));
      S('line', { x1: x(mn), x2: x(mn), y1: m.t + 10, y2: H - m.b, stroke: 'var(--wdm)', 'stroke-width': 2, 'stroke-dasharray': '5 3' }, svg);
      S('text', { x: x(mn) + 4, y: m.t + 22, style: 'fill:var(--wdm)' }, svg, 'mean ' + f3(Math.exp(mn)));
      svg.setAttribute('aria-label', 'Histogram of ' + list.length + ' per-pair double ratios; ' + ties + ' exact ties at r = 1; median ' + f3(Math.exp(md)) + ', mean ' + f3(Math.exp(mn)));
    }
    function drawDec(svg, W) {
      var list = data(), s = list.filter(function (p) { return p.sub; }), ns = list.filter(function (p) { return !p.sub; });
      var ps = s.length / list.length, ms = mean(s.map(function (p) { return p.lr; })), mns = ns.length ? mean(ns.map(function (p) { return p.lr; })) : 0;
      var a = ps * ms, b = (1 - ps) * mns, tot = a + b;
      var x = lin(Math.min(0, b), Math.max(0.1, a + Math.max(0, b)) * 1.05, 120, W - 16);
      var rows = [['with substructure', a, 'p_sub ' + f3(ps, 2) + ' × ' + f3(ms, 3), 'var(--depth)'], ['without', b, (1 - ps).toFixed(2) + ' × ' + f3(mns, 3), 'var(--ink-3)'], ['⟨ln r⟩ total', tot, '= ' + f3(tot, 3) + ' → exp ' + f3(Math.exp(tot)), 'var(--wdm-fill)']];
      rows.forEach(function (r, i) {
        var yy = 14 + i * 44;
        S('text', { x: 0, y: yy + 14, class: 'lab' }, svg, r[0]);
        var x0 = x(Math.min(0, r[1])), x1 = x(Math.max(0, r[1]));
        S('rect', { x: x0, y: yy, width: Math.max(1, x1 - x0), height: 20, rx: 3, fill: r[3] }, svg);
        S('text', { x: 120, y: yy + 36, style: 'font-family:var(--mono);font-size:11.5px' }, svg, r[2]);
      });
      S('line', { x1: x(0), x2: x(0), y1: 6, y2: 140, stroke: 'var(--border-ui)' }, svg);
      var nt = list.filter(function (p) { return Math.abs(p.lr) < 1e-9; }).length;
      $('#tailRead').innerHTML = list.length + ' pairs · p<sub>sub</sub> <b>' + f3(ps, 2) + '</b> · exact ties <b>' + Math.round(nt / list.length * 100) + '%</b> · conditional shift ⟨ln r⟩<sub>sub</sub> <b>' + f3(ms) + '</b>. ' +
        (ps < 0.6 ? 'Most pairs have nothing to subtract, so the median sits on the spike.' : 'Almost every pair has substructure here, so the median leaves the spike.');
    }
    function redraw() { hc.render(); dc.render(); }
    seg($('#tailModel'), 'm', function (m) { st.m = m; redraw(); });
    seg($('#tailSuite'), 's', function (s) { st.s = s; redraw(); });
    redraw();
  }

  function seeds(FD) {
    var F3 = FD.fig3_3d_seeds, m = '3000', old = false;
    var ch = chart($('#seedChart'), draw, function () { return rows().length * 34 + 56; });
    function rows() {
      var r = F3.per_seed[m].map(function (e) { return { lab: e.seed.replace('seed', 'seed '), e: e }; });
      r.push({ lab: '128³ pooled', e: F3.combined[m], bold: true });
      r.push({ lab: '256³ · L40', e: F3.L40[m], bold: true });
      if (m === '3000') r.push({ lab: '256³ · L20', e: F3.n256_L20_v5, bold: true });
      if (old) r.push({ lab: 'seed 42, uncorrected', e: F3.seed42_v4_superseded[m], ghost: true });
      return r;
    }
    function draw(svg, W, H) {
      var R = rows(), mm = { l: W < 480 ? 118 : 150, r: 16, t: 8, b: 40 };
      var x = lin(0.98, 1.17, mm.l, W - mm.r);
      var y = function (i) { return mm.t + 17 + i * 34; };
      var gg = S('g', { class: 'grid' }, svg);
      [1, 1.05, 1.1, 1.15].forEach(function (v) { S('line', { x1: x(v), x2: x(v), y1: mm.t, y2: H - mm.b }, gg); S('text', { x: x(v), y: H - mm.b + 18, 'text-anchor': 'middle' }, svg, v.toFixed(2)); });
      S('line', { x1: x(1), x2: x(1), y1: mm.t, y2: H - mm.b, class: 'ref' }, svg);
      S('text', { x: (mm.l + W - mm.r) / 2, y: H - 4, 'text-anchor': 'middle', class: 'lab' }, svg, 'excl/FoF double ratio');
      R.forEach(function (r, i) {
        var e = r.e, yy = y(i), c = r.ghost ? 'var(--ink-3)' : 'var(--cdm)';
        S('text', { x: mm.l - 10, y: yy + 4, 'text-anchor': 'end', class: r.bold ? 'lab' : '', style: r.bold ? 'font-weight:600' : null }, svg, r.lab + ' (' + e.n + ')');
        S('line', { x1: x(e.lo), x2: x(Math.max(e.hi, e.lo + 0.0004)), y1: yy, y2: yy, stroke: c, 'stroke-width': 2.4, 'stroke-linecap': 'round' }, svg);
        marker(svg, 'circle', x(e.v), yy, 5, c);
        if (e.gmean != null) { S('line', { x1: x(e.gmean_lo), x2: x(e.gmean_hi), y1: yy + 9, y2: yy + 9, stroke: r.ghost ? 'var(--ink-3)' : 'var(--wdm)', 'stroke-width': 1.2, opacity: 0.7 }, svg); marker(svg, 'diamond', x(e.gmean), yy + 9, 4, 'var(--bg-elev)', r.ghost ? 'var(--ink-3)' : 'var(--wdm)'); }
      });
    }
    seg($('#seedModel'), 'm', function (v) { m = v; ch.render(); });
    $('#seedOld').addEventListener('change', function (e) { old = e.target.checked; ch.render(); });
    ch.render();
  }

  // ------------------------------------------------------------------ 6. satellites and M200c
  function satellites(FD) {
    var F9 = FD.fig9_satellites, T7 = FD.fig9_table7, mode = 'pre', ids = true;
    var tabs = seg($('#physTabs'), 'x', function () {});
    $$('#physTabs button').forEach(function (b) {
      b.addEventListener('click', function () {
        $$('#physTabs button').forEach(function (x) { $('#' + x.getAttribute('aria-controls')).hidden = x !== b; });
        if (b.id === 'tabM200') document.dispatchEvent(new Event('m200-shown'));
      });
    });
    var KEY = { pre: 'sat:excl_pre_over_incl_pre', post: 'sat:excl_a1_over_excl_pre', mixed: 'sat:excl_over_fof_pre' };
    function rows() {
      // pre / post: Table 7 generator (ID-matched primary; all pairs when unticked); mixed: v5.1 table
      var d = mode === 'mixed' ? F9[KEY[mode]] : T7[mode + '|' + (ids ? 'id' : 'all')], out = [];
      [['128^3/L20 combined', '128³'], ['256^3/L40', 'L40']].forEach(function (s) { (d[s[0]] || []).forEach(function (e) { out.push({ lab: s[1] + ' · M_hm ' + e.N_hm + (s[1] === 'L40' && e.N_hm === 3000 && mode !== 'mixed' ? ' (fallback-dominated)' : ''), e: e }); }); });
      return out;
    }
    var ch = chart($('#satChart'), draw, function () { return rows().length * 40 + 60; });
    function draw(svg, W, H) {
      var R = rows(), mm = { l: W < 480 ? 116 : 140, r: 16, t: 10, b: 42 };
      var x = lin(0.35, 1.2, mm.l, W - mm.r), y = function (i) { return mm.t + 20 + i * 40; };
      var gg = S('g', { class: 'grid' }, svg);
      [0.4, 0.6, 0.8, 1.0, 1.2].forEach(function (v) { S('line', { x1: x(v), x2: x(v), y1: mm.t, y2: H - mm.b }, gg); S('text', { x: x(v), y: H - mm.b + 18, 'text-anchor': 'middle' }, svg, v.toFixed(1)); });
      S('rect', { x: x(0.35), y: mm.t, width: x(1) - x(0.35), height: H - mm.b - mm.t, fill: mode === 'pre' ? 'transparent' : 'var(--counter)', opacity: 0.06 }, svg);
      S('line', { x1: x(1), x2: x(1), y1: mm.t, y2: H - mm.b, class: 'ref' }, svg);
      S('text', { x: (mm.l + W - mm.r) / 2, y: H - 4, 'text-anchor': 'middle', class: 'lab' }, svg,
        mode === 'pre' ? 'pre-infall exclusive / inclusive, WDM over CDM' : mode === 'post' ? 'exclusive mass at a = 1 / pre-infall exclusive peak, WDM over CDM' : 'whole-branch exclusive peak / pre-infall FoF peak');
      R.forEach(function (r, i) {
        var e = r.e, yy = y(i), c = mode === 'pre' ? 'var(--depth)' : 'var(--counter)';
        S('text', { x: mm.l - 10, y: yy + 4, 'text-anchor': 'end', class: 'lab' }, svg, r.lab.replace('M_hm', 'Mhm') + ' (' + e.n + ')');
        S('line', { x1: x(e.lo), x2: x(Math.max(e.hi, e.lo + 0.002)), y1: yy, y2: yy, stroke: c, 'stroke-width': 2.4, 'stroke-linecap': 'round' }, svg);
        marker(svg, 'circle', x(e.v), yy, 5.5, c);
        if (e.gmean != null) marker(svg, 'diamond', x(clamp(e.gmean, 0.35, 1.2)), yy + 11, 4.2, 'var(--bg-elev)', 'var(--wdm)');
      });
    }
    var TXT = {
      pre: '<b>Before infall</b>, while each satellite was still a central, it carries the same finder bias as field haloes. On pairs matched by particle IDs (the paper\'s primary rows, shown) the medians are 1.018 and 1.041 in L40 and 1.000 and 1.044 at 128³; on all pairs 1.015 and 1.041 in L40 (means 1.050 and 1.066). The L40 row at M<sub>hm</sub> = 3000 has only 6 ID-matched pairs of 17 and is dominated by fallback-matched pairs, so it is not interpreted.',
      post: '<b>After infall</b> the sign flips and the effect grows. On ID-matched pairs (shown) WDM satellites keep 0.780 and 0.764 (L40) and 0.674 and 0.484 (128³) of the fraction their CDM partners keep, 22–52% less (24–41% on all pairs). For twins that fall in within one snapshot of each other the deficit shrinks to 17–31%. Up to 4% of it (10% in the mean) is the mass definition, because the pre-infall exclusive peak in the denominator carries the WDM bias. Tidal stripping and the finder\'s saddle-point truncation were not separated.',
      mixed: '<b>A trap.</b> Dividing the whole-branch exclusive peak by the pre-infall FoF peak mixes two epochs: the L40 medians look harmless (0.993, 1.015, 1.027) but the means are 0.779, 0.764 and 0.654.'
    };
    function upd() { $('#satIds').disabled = mode === 'mixed'; ch.render(); $('#satRead').innerHTML = TXT[mode] + (mode !== 'mixed' ? (ids ? ' Showing ID-matched pairs; untick to see all pairs.' : ' Showing all pairs, including fallback-matched ones.') : ''); }
    seg($('#satSeg'), 'k', function (k) { mode = k; upd(); });
    $('#satIds').addEventListener('change', function (e) { ids = e.target.checked; upd(); });
    upd();
  }

  function nfw(FD) {
    var F4 = FD.fig4_m200c, OM = 0.3, hoverPt = null;
    function m(x) { return Math.log(1 + x) - x / (1 + x); }
    function ym(c) { var lo = 1, hi = 10; for (var i = 0; i < 70; i++) { var y = 0.5 * (lo + hi); if (m(c * y) / m(c) / (y * y * y) > OM) lo = y; else hi = y; } return 0.5 * (lo + hi); }
    function ratio(c) { return m(c) / m(c * ym(c)); }
    var rIn = $('#nfwRatio'), cIn = $('#nfwC');
    var ch = chart($('#nfwChart'), draw, function (W) { return W < 500 ? 260 : 300; });
    function draw(svg, W, H) {
      var cc = cIn.value / 10, cw = cc * rIn.value / 100, mm = { l: 46, r: 12, t: 12, b: 42 };
      var x = lin(0, 1.15, mm.l, W - mm.r), y = lin(0, 1.12, H - mm.b, mm.t);
      axes(svg, { x: x, y: y, W: W, H: H, m: mm, xt: [0, 0.25, 0.5, 0.75, 1], yt: [0, 0.25, 0.5, 0.75, 1], xlab: 'radius / r200m', ylab: 'M(<r) / M200m' });
      [[cc, 'var(--cdm)', 'CDM'], [cw, 'var(--wdm)', 'WDM']].forEach(function (o, k) {
        var c = o[0], yy = ym(c), d = '';
        for (var i = 0; i <= 80; i++) { var xr = i / 80 * 1.15, mv = m(xr * yy * c) / m(yy * c); d += (i ? 'L' : 'M') + x(xr) + ' ' + y(mv); }
        S('path', { d: d, fill: 'none', stroke: o[1], 'stroke-width': 2.4 }, svg);
        var r2c = 1 / yy, f = ratio(c);
        S('line', { x1: x(r2c), x2: x(r2c), y1: y(0), y2: y(f), stroke: o[1], 'stroke-dasharray': '3 3' }, svg);
        S('line', { x1: x(0), x2: x(r2c), y1: y(f), y2: y(f), stroke: o[1], 'stroke-dasharray': '3 3', opacity: 0.6 }, svg);
        marker(svg, 'circle', x(r2c), y(f), 4.5, o[1]);
        S('text', { x: x(0.03), y: y(1.06) + k * 16, style: 'fill:' + o[1] }, svg, o[2] + ' (c = ' + c.toFixed(1) + '): M200c/M200m = ' + f.toFixed(3) + ' at r200c = ' + r2c.toFixed(2) + ' r200m');
      });
      var dr = ratio(cw) / ratio(cc);
      $('#nfwRatioOut').textContent = (rIn.value / 100).toFixed(2); $('#nfwCOut').textContent = cc.toFixed(1);
      setRangeFill(rIn); setRangeFill(cIn);
      $('#nfwRead').innerHTML = 'Same M<sub>200m</sub>, lower concentration: M<sub>200c</sub>/M<sub>200m</sub> double ratio <b>' + f3(dr) + '</b>. Measured (128³ pooled): 0.913, 0.899, 0.904; NFW prediction from each pair\'s half-mass concentration: 0.913, 0.904, 0.910.';
    }
    rIn.addEventListener('input', ch.render); cIn.addEventListener('input', ch.render);
    // measured vs predicted
    var pts = F4.points.map(function (p) {
      var s = p.suite, kind = /n256_L40/.test(s) ? 'L40' : /n256_L20/.test(s) ? 'L20hi' : 'seed';
      return { lab: (kind === 'seed' ? s.replace(/_.*/, '').replace('seed', 'seed ') + ' · 128³' : kind === 'L40' ? '256³/L40' : '256³/L20') + ' · M_hm ' + p.M_hm, kind: kind, mx: p.measured, pr: p.predicted };
    });
    F4.pooled.forEach(function (p) { pts.push({ lab: '128³ pooled · M_hm ' + p.M_hm, kind: 'pool', mx: p.measured, pr: p.predicted }); });
    var STY = { seed: ['circle', 'var(--ink-3)', 3.6], L40: ['square', 'var(--depth)', 4.6], L20hi: ['tri', 'var(--counter)', 5.5], pool: ['diamond', 'var(--cdm)', 5.2] };
    var c2 = chart($('#m200Chart'), function (svg, W, H) {
      var mm = { l: 50, r: 12, t: 12, b: 42 }, lo = 0.85, hi = 0.95;
      var x = lin(lo, hi, mm.l, W - mm.r), y = lin(lo, hi, H - mm.b, mm.t);
      axes(svg, { x: x, y: y, W: W, H: H, m: mm, xt: [0.86, 0.88, 0.9, 0.92, 0.94], yt: [0.86, 0.88, 0.9, 0.92, 0.94], xf: function (v) { return v.toFixed(2); }, yf: function (v) { return v.toFixed(2); }, xlab: 'NFW prediction', ylab: 'measured M200c/M200m' });
      S('path', { d: 'M' + x(lo) + ' ' + y(lo * 0.988) + 'L' + x(hi) + ' ' + y(hi * 0.988) + 'L' + x(hi) + ' ' + y(hi * 1.012) + 'L' + x(lo) + ' ' + y(lo * 1.012) + 'Z', fill: 'var(--depth-soft)' }, svg);
      S('line', { x1: x(lo), y1: y(lo), x2: x(hi), y2: y(hi), class: 'ref' }, svg);
      pts.forEach(function (p) {
        var s = STY[p.kind], px = x(clamp(p.pr.v, lo, hi)), py = y(clamp(p.mx.v, lo, hi));
        var g = S('g', { style: 'cursor:pointer' }, svg);
        if (p.kind !== 'seed') { S('line', { x1: px, x2: px, y1: y(clamp(p.mx.lo, lo, hi)), y2: y(clamp(p.mx.hi, lo, hi)), stroke: s[1], opacity: 0.6 }, g); S('line', { y1: py, y2: py, x1: x(clamp(p.pr.lo, lo, hi)), x2: x(clamp(p.pr.hi, lo, hi)), stroke: s[1], opacity: 0.6 }, g); }
        marker(g, s[0], px, py, p === hoverPt ? s[2] + 2 : s[2], s[1], p === hoverPt ? 'var(--ink)' : null);
        S('circle', { cx: px, cy: py, r: 12, fill: 'transparent' }, g);
        g.addEventListener('pointerenter', function () { show(p); });
        g.addEventListener('click', function () { show(p); });
      });
      S('text', { x: x(0.86), y: y(0.935), class: 'lab' }, svg, 'band: ±0.012');
    }, function (W) { return W < 500 ? 260 : 300; });
    function show(p) { hoverPt = p; c2.render(); $('#m200Read').innerHTML = p.lab.replace('M_hm', 'M<sub>hm</sub>') + ': measured <b>' + f3(p.mx.v) + '</b>, NFW predicted <b>' + f3(p.pr.v) + '</b>' + (p.kind === 'L20hi' ? ' — the outlier: concentration explains 64% of the log shift here.' : ''); }
    var legend = document.createElement('div'); legend.className = 'legend';
    legend.innerHTML = '<span>' + legendIcon('circle', 'var(--ink-3)') + 'single seed</span><span>' + legendIcon('diamond', 'var(--cdm)') + '128³ pooled</span><span>' + legendIcon('square', 'var(--depth)') + 'L40</span><span>' + legendIcon('tri', 'var(--counter)') + '256³/L20</span>';
    $('#m200Chart').after(legend);
    document.addEventListener('m200-shown', function () { ch.render(); c2.render(); });
    ch.render(); c2.render();
  }

  // ------------------------------------------------------------------ 7. suppression + drift
  function suppression(FD) {
    var F10 = FD.fig10_suppression_L40_cleaned_L14_wdm || FD.fig10_suppression_L40, m = '3000', scaled = false, k = 0, stop = null;
    var CDEF = { 300: { fof: 1, excl: 0.99, m200c: 0.82 }, 1000: { fof: 1, excl: 0.96, m200c: 0.81 }, 3000: { fof: 1, excl: 0.94, m200c: 0.78 } };
    var M50 = { 300: { fof: 1.610, excl: 1.436, m200c: 1.157, se: 1.46, sm: 1.41 }, 1000: { fof: 1.189, excl: 1.072, m200c: 1.006, se: 1.11, sm: 1.24 }, 3000: { fof: 1.322, excl: 1.189, m200c: 1.003, se: 1.26, sm: 1.28 } };  // cleaned catalogues (paper v5.2, Section 7.2)
    var DEF = [['fof', 'square', 'var(--cdm)'], ['excl', 'circle', 'var(--depth)'], ['m200c', 'tri', 'var(--counter)']];
    var ch = chart($('#supChart'), function (svg, W, H) {
      var mm = { l: 48, r: 14, t: 12, b: 44 };
      var x = logS(0.1, 80, mm.l, W - mm.r), y = lin(0, 1.45, H - mm.b, mm.t);
      axes(svg, { x: x, y: y, W: W, H: H, m: mm, xt: [0.1, 0.3, 1, 3, 10, 30], yt: [0, 0.25, 0.5, 0.75, 1, 1.25], yf: function (v) { return v.toFixed(2); }, xlab: scaled ? 'M / (c_def M_hm)' : 'M / M_hm (each in its own definition)', ylab: 'WDM / CDM halo counts' });
      S('line', { x1: mm.l, x2: W - mm.r, y1: y(1), y2: y(1), class: 'ref' }, svg);
      S('line', { x1: mm.l, x2: W - mm.r, y1: y(0.5), y2: y(0.5), stroke: 'var(--ink-3)', 'stroke-width': 1 }, svg);
      S('text', { x: W - mm.r - 4, y: y(0.5) - 6, 'text-anchor': 'end' }, svg, 'half suppression');
      DEF.forEach(function (d, j) {
        var c = F10[m][d[0]], s = 1 + (1 / CDEF[m][d[0]] - 1) * k, pts = [];
        c.x.forEach(function (xv, i) { if (c.ratio[i] == null || c.n_cdm[i] < 10) return; var xx = xv * s * (1 + (j - 1) * 0.025); if (xx < 0.1 || xx > 80) return; pts.push([x(xx), c.ratio[i], c.err[i]]); });
        if (pts.length > 1) S('path', { d: pts.map(function (p, i) { return (i ? 'L' : 'M') + p[0] + ' ' + y(Math.min(p[1], 1.45)); }).join(''), fill: 'none', stroke: d[2], 'stroke-width': 1.6, opacity: 0.7 }, svg);
        pts.forEach(function (p) { S('line', { x1: p[0], x2: p[0], y1: y(clamp(p[1] - p[2], 0, 1.45)), y2: y(clamp(p[1] + p[2], 0, 1.45)), stroke: d[2], opacity: 0.6 }, svg); marker(svg, d[1], p[0], y(Math.min(p[1], 1.45)), 3.8, d[2]); });
      });
    }, function (W) { return W < 520 ? 300 : 380; });
    function text() {
      var v = M50[m];
      $('#supRead').innerHTML = scaled ?
        'Baseline divided out: M<sub>50</sub>/(c<sub>def</sub>M<sub>hm</sub>) is <b>' + v.se.toFixed(2) + '</b> (exclusive) and <b>' + v.sm.toFixed(2) + '</b> (M<sub>200c</sub>) against <b>' + v.fof.toFixed(3) + '</b> for FoF: within 13%. The lower raw M<sub>200c</sub> value was the CDM baseline, not a contradiction of its counter-shift.' :
        'Raw half-suppression mass M<sub>50</sub>/M<sub>hm</sub>: FoF <b>' + v.fof.toFixed(3) + '</b>, exclusive <b>' + v.excl.toFixed(3) + '</b>, M<sub>200c</sub> <b>' + v.m200c.toFixed(3) + '</b>. Quantiles are step crossings on a 0.15-dex grid, so compare intervals, not points.';
    }
    seg($('#supModel'), 'm', function (v) { m = v; ch.render(); text(); });
    $('#supScale').addEventListener('change', function (e) {
      scaled = e.target.checked; var a = k, b = scaled ? 1 : 0; if (stop) stop();
      stop = tween(450, function (t) { k = a + (b - a) * t; ch.render(); }); text();
    });
    ch.render(); text();
  }
  function drift(FD) {
    var rows = FD.fig8_drift.filter(function (r) { return r.x_range === 'x_le_10'; });
    var LAB = { 'field|fof': 'field FoF', 'field|incl': 'field inclusive', 'field|excl': 'field exclusive', 'sub_all|excl': 'subhalo excl. M_peak', 'sub_all|incl': 'subhalo incl. M_peak' };
    var ch = chart($('#driftChart'), function (svg, W, H) {
      var mm = { l: W < 480 ? 130 : 160, r: 16, t: 8, b: 40 }, x = lin(-0.12, 0.12, mm.l, W - mm.r);
      var gg = S('g', { class: 'grid' }, svg);
      [-0.1, -0.05, 0, 0.05, 0.1].forEach(function (v) { S('line', { x1: x(v), x2: x(v), y1: mm.t, y2: H - mm.b }, gg); S('text', { x: x(v), y: H - mm.b + 18, 'text-anchor': 'middle' }, svg, (v > 0 ? '+' : '') + v.toFixed(2)); });
      S('line', { x1: x(0), x2: x(0), y1: mm.t, y2: H - mm.b, class: 'ref' }, svg);
      S('text', { x: (mm.l + W - mm.r) / 2, y: H - 4, 'text-anchor': 'middle', class: 'lab' }, svg, 'drift per dex in M_hm (0 = universal)');
      rows.forEach(function (r, i) {
        var yy = mm.t + 18 + i * 32;
        S('text', { x: mm.l - 10, y: yy + 4, 'text-anchor': 'end', class: 'lab' }, svg, LAB[r.sample + '|' + r.definition] || (r.sample + ' ' + r.definition));
        var b = r.beta_shrunk != null ? r.beta_shrunk : r.beta, e = r.err_boot != null ? r.err_boot : r.err;  // regularised GLS slope, bootstrap error (paper v5.2, Section 7.1)
        S('line', { x1: x(clamp(b - e, -0.12, 0.12)), x2: x(clamp(b + e, -0.12, 0.12)), y1: yy, y2: yy, stroke: 'var(--counter)', 'stroke-width': 2.4, 'stroke-linecap': 'round' }, svg);
        marker(svg, 'circle', x(b), yy, 5, 'var(--counter)');
        S('text', { x: x(b) + (b > 0 ? 12 : -12), y: yy - 7, 'text-anchor': b > 0 ? 'start' : 'end', style: 'font-family:var(--mono);font-size:11px' }, svg, r.collapse_p_boot != null ? (r.collapse_p_boot <= 0.001 ? 'p ≤ 0.001' : 'p = ' + r.collapse_p_boot.toFixed(r.collapse_p_boot < 0.1 ? 3 : 2)) : 'χ² ' + Math.round(r.chi2) + '/' + r.dof);
      });
    }, function () { return rows.length * 32 + 56; });
    $('details.more').addEventListener('toggle', function () { ch.render(); });
    ch.render();
  }

  // ------------------------------------------------------------------ 9. growth
  function growth(FD) {
    var G = FD.fig5_growth, n = '128', disp = G.lattice['128'].slice(), stop = null;
    var ch = chart($('#growChart'), function (svg, W, H) {
      var mm = { l: 48, r: 14, t: 12, b: 44 }, x = lin(0.0055, 0.016, mm.l, W - mm.r), y = lin(-6.5, 1.8, H - mm.b, mm.t);
      axes(svg, { x: x, y: y, W: W, H: H, m: mm, xt: G.k, xf: function (v) { return v.toFixed(4); }, yt: [-6, -4, -2, 0], xlab: 'k [h/Mpc], six lowest shells', ylab: 'power growth error [%]' });
      S('line', { x1: mm.l, x2: W - mm.r, y1: y(0), y2: y(0), class: 'ref' }, svg);
      ['32', '64', '128'].forEach(function (nn) { if (nn === n) return; var v = G.lattice[nn]; S('path', { d: G.k.map(function (k, i) { return (i ? 'L' : 'M') + x(k) + ' ' + y(v[i]); }).join(''), fill: 'none', stroke: 'var(--ghost)', 'stroke-width': 1.5 }, svg); });
      S('path', { d: G.k.map(function (k, i) { return (i ? 'L' : 'M') + x(k) + ' ' + y(disp[i]); }).join(''), fill: 'none', stroke: 'var(--depth)', 'stroke-width': 2.2 }, svg);
      G.k.forEach(function (k, i) { marker(svg, 'circle', x(k), y(disp[i]), 4.5, 'var(--depth)'); S('text', { x: x(k), y: y(disp[i]) + (disp[i] < 0 ? 18 : -10), 'text-anchor': 'middle', style: 'font-family:var(--mono);font-size:11px' }, svg, disp[i].toFixed(2)); });
    }, function (W) { return W < 520 ? 240 : 280; });
    seg($('#growSeg'), 'n', function (v) {
      n = v; var a = disp.slice(), b = G.lattice[v]; if (stop) stop();
      stop = tween(400, function (t) { disp = a.map(function (x0, i) { return x0 + (b[i] - x0) * t; }); ch.render(); });
    });
    ch.render();
  }

  // ------------------------------------------------------------------ 6b. independent finder (AHF, v5.2)
  function ahfSection(A) {
    var m = '3000', st = 'mean';
    var ROWS = [
      { k: 'sf_full', lab: 'Ours · whole FoF group', c: 'var(--depth)', shape: 'circle' },
      { k: 'sf_r200c', lab: 'Ours · inside r₂₀₀c', c: 'var(--cdm)', shape: 'square' },
      { k: 'ahf', lab: 'AHF · inside r₂₀₀c', c: 'var(--s2d)', shape: 'diamond' }
    ];
    function val(e) { return st === 'mean' ? { v: e.gmean, lo: e.gmean_lo, hi: e.gmean_hi } : { v: e.ratio, lo: e.lo, hi: e.hi }; }
    var ch = chart($('#ahfChart'), function (svg, W, H) {
      var M = A.models[m], narrow = W < 520, mm = { l: narrow ? 14 : 190, r: narrow ? 44 : 18, t: 10, b: 42 };
      var x = lin(0.995, 1.095, mm.l, W - mm.r), y = function (i) { return mm.t + (narrow ? 34 : 22) + i * (narrow ? 54 : 44); };
      var gg = S('g', { class: 'grid' }, svg);
      (narrow ? [1, 1.04, 1.08] : [1, 1.02, 1.04, 1.06, 1.08]).forEach(function (v) { S('line', { x1: x(v), x2: x(v), y1: mm.t, y2: H - mm.b }, gg); S('text', { x: x(v), y: H - mm.b + 18, 'text-anchor': 'middle' }, svg, v.toFixed(2)); });
      S('line', { x1: x(1), x2: x(1), y1: mm.t, y2: H - mm.b, class: 'ref' }, svg);
      S('text', { x: (mm.l + W - mm.r) / 2, y: H - 4, 'text-anchor': 'middle', class: 'lab' }, svg, narrow ? 'excl/incl double ratio (' + (st === 'mean' ? 'mean' : 'median') + ')' : 'excl/incl double ratio, WDM over CDM (' + (st === 'mean' ? 'mean exp⟨ln r⟩' : 'median') + ')');
      ROWS.forEach(function (r, i) {
        var e = val(M[r.k]), yy = y(i);
        if (narrow) S('text', { x: mm.l, y: yy - 13, class: 'lab', style: 'font-weight:600' }, svg, r.lab);
        else S('text', { x: mm.l - 10, y: yy + 4, 'text-anchor': 'end', class: 'lab', style: 'font-weight:600' }, svg, r.lab);
        S('line', { x1: x(e.lo), x2: x(Math.max(e.hi, e.lo + 0.0004)), y1: yy, y2: yy, stroke: r.c, 'stroke-width': 3, 'stroke-linecap': 'round' }, svg);
        marker(svg, r.shape, x(e.v), yy, 6, r.c);
        S('text', { x: x(e.hi) + 10, y: yy + 4, style: 'font-family:var(--mono);font-size:12px' }, svg, f3(e.v));
      });
    }, function (W) { return W < 520 ? 3 * 54 + 76 : 3 * 44 + 64; });
    function read() {
      var M = A.models[m], a = val(M.sf_full).v - 1, b = val(M.sf_r200c).v - 1, c = val(M.ahf).v - 1;
      $('#ahfRead').textContent = 'M_hm = ' + m + ', ' + M.ahf.n + ' pairs. Over the whole group our finder gives ' + (100 * a).toFixed(1) + '%; inside r200c it gives ' + (100 * b).toFixed(1) + '%, against ' + (100 * c).toFixed(1) + '% for AHF.' +
        (a > 0.002 ? ' Restricting to the sphere removes ' + Math.round(100 * (1 - b / a)) + '% of our shift.' : ' The median sits on the tied spike at r = 1.');
    }
    var fr = chart($('#ahfFrac'), function (svg, W, H) {
      var F = A.models[m].frac_inside, seeds_ = Object.keys(F), mm = { l: 44, r: 12, t: 10, b: 40 };
      var x = function (i) { return mm.l + (i + 0.5) * (W - mm.l - mm.r) / seeds_.length; }, bw = Math.min(42, (W - mm.l - mm.r) / seeds_.length * 0.6);
      var y = lin(0, 0.5, H - mm.b, mm.t);
      axes(svg, { x: function (v) { return x(v); }, y: y, W: W, H: H, m: mm, xt: seeds_.map(function (_, i) { return i; }), xf: function (i) { return 'seed ' + seeds_[i]; }, yt: [0, 0.25, 0.5], yf: function (v) { return Math.round(100 * v) + '%'; } });
      seeds_.forEach(function (s, i) {
        S('rect', { x: x(i) - bw / 2, y: y(F[s]), width: bw, height: y(0) - y(F[s]), rx: 3, fill: 'var(--wdm-fill)', opacity: 0.85 }, svg);
        S('text', { x: x(i), y: y(F[s]) - 6, 'text-anchor': 'middle', style: 'font-family:var(--mono);font-size:11px' }, svg, Math.round(100 * F[s]) + '%');
      });
    }, function (W) { return W < 520 ? 200 : 220; });
    var mc = chart($('#ahfM200'), function (svg, W, H) {
      var F = A.models[m].m200c_over_fof, seeds_ = Object.keys(F), mm = { l: 48, r: 12, t: 10, b: 40 };
      var x = function (i) { return mm.l + (i + 0.5) * (W - mm.l - mm.r) / seeds_.length; };
      var y = lin(0.85, 0.95, H - mm.b, mm.t);
      axes(svg, { x: function (v) { return x(v); }, y: y, W: W, H: H, m: mm, xt: seeds_.map(function (_, i) { return i; }), xf: function (i) { return 'seed ' + seeds_[i]; }, yt: [0.85, 0.9, 0.95], yf: function (v) { return v.toFixed(2); } });
      seeds_.forEach(function (s, i) {
        marker(svg, 'circle', x(i) - 6, y(F[s].ours), 5.5, 'var(--depth)');
        marker(svg, 'diamond', x(i) + 6, y(F[s].ahf), 5, 'var(--bg-elev)', 'var(--s2d)');
      });
      var lg = S('g', {}, svg);
      marker(lg, 'circle', mm.l + 12, mm.t + 8, 4.5, 'var(--depth)'); S('text', { x: mm.l + 22, y: mm.t + 12 }, lg, 'ours');
      marker(lg, 'diamond', mm.l + 70, mm.t + 8, 4.5, 'var(--bg-elev)', 'var(--s2d)'); S('text', { x: mm.l + 80, y: mm.t + 12 }, lg, 'AHF');
    }, function (W) { return W < 520 ? 200 : 220; });
    function all() { ch.render(); fr.render(); mc.render(); read(); }
    seg($('#ahfModel'), 'm', function (v) { m = v; all(); });
    seg($('#ahfStat'), 'st', function (v) { st = v; all(); });
    all();
  }
  jget('assets/ahf_v52.json').then(ahfSection).catch(function (e) {
    ['#ahfChart', '#ahfFrac', '#ahfM200'].forEach(function (q) { var c = $(q); if (c && !c.firstChild) c.innerHTML = '<p class="err">AHF data could not be loaded (' + String(e.message || e) + ').</p>'; });
  });
})();
