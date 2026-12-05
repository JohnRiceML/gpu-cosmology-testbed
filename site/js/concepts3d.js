/* Interactive concept viewers (paper v5.2). Canvas 2D with a small right-handed orbit camera (no extra
   WebGL context next to the particle fly-through), each loaded and drawn only when on screen:
     A  #anatView   one real matched CDM/WDM pair: satellites, finder depth and aperture, exact readout
     B  #ahf3View   the same pairs as AHF sees them at VescTune 1.5 and 1.0
     C  #convChart  the convergence tests as a 2D dot-and-interval chart (exact comparison needs 2D)
   Data: assets/halos3d.{json,bin} (site/tools/export_halos.py) and assets/concepts_v52.json
   (site/tools/make_concepts_json.py). Round 1 of the Gemini site panel (gemini_review_site) applied. */
(function () {
  'use strict';
  var RM = window.matchMedia ? matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  var coarse = window.matchMedia && matchMedia('(pointer: coarse) and (hover: none)').matches;
  var TOL = 1 - 1e-4;
  // Fixed colours: the plates are always dark, in both page themes.
  var COL = { cdm: [0.43, 0.70, 1.0], wdm: [1.0, 0.62, 0.27], cut: [1.0, 0.36, 0.56], unb: [0.36, 0.40, 0.47],
              shell: [0.85, 0.94, 0.35], own: [1.0, 0.96, 0.86], sat: [0.31, 0.82, 0.72] };
  var HEX = { cdm: '#6EB2FF', wdm: '#FF9E44', cut: '#FF5D8F', shell: '#D8F05A', sat: '#4FD1B8' };
  var fmt = function (x, d) { return x.toFixed(d == null ? 3 : d); };
  var int = function (x) { return Math.round(x).toLocaleString('en-US'); };
  var pct = function (x, d) { return (100 * x).toFixed(d == null ? 1 : d) + '%'; };
  var $ = function (id) { return document.getElementById(id); };
  var getJSON = function (u) { return fetch(u).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }); };
  var FAIL = 'Could not load the data. Serve the site over HTTP (python -m http.server) rather than opening the file directly.';

  // ------------------------------------------------------------------ orbit view (shared)
  function View(o) {
    var host = o.host, cv = o.canvas, ctx = cv.getContext('2d', { alpha: false });
    var v = { yaw: o.yaw || 0.7, pitch: o.pitch || 0.32, dist: o.dist || 3.2, w: 0, h: 0, dpr: 1, f: 1, cx: 0, cy: 0,
              ctx: ctx, cv: cv, visible: false, dirty: true, spin: false, active: !coarse, pan: [0, 0, 0] };
    var pts = new Map(), pinch = null, drag = null, raf = 0, last = 0;
    function resize() {
      var dpr = coarse ? 1 : Math.min(window.devicePixelRatio || 1, 1.5);
      var w = Math.max(2, Math.round(cv.clientWidth * dpr)), h = Math.max(2, Math.round(cv.clientHeight * dpr));
      if (w !== v.w || h !== v.h) {
        cv.width = w; cv.height = h; v.w = w; v.h = h; v.dpr = dpr;
        ctx.fillStyle = '#05070C'; ctx.fillRect(0, 0, w, h);
      }
      v.cx = w / 2; v.cy = h / 2; v.f = 0.42 * Math.min(w, h) * 3.2;
      v.dirty = true;
    }
    v.mat = function () { return [Math.cos(v.yaw), Math.sin(v.yaw), Math.cos(v.pitch), Math.sin(v.pitch)]; };
    // right-handed world (x right, y up, z towards the viewer at yaw = pitch = 0); positive pitch looks down
    v.project = function (x, y, z, out) {
      x -= v.pan[0]; y -= v.pan[1]; z = -(z - v.pan[2]);
      var c = Math.cos(v.yaw), s = Math.sin(v.yaw), cp = Math.cos(v.pitch), sp = Math.sin(v.pitch);
      var x1 = c * x + s * z, z1 = -s * x + c * z;
      var y2 = cp * y + sp * z1, z2 = -sp * y + cp * z1 + v.dist;
      if (z2 < 0.05) return false;
      out[0] = v.cx + v.f * x1 / z2; out[1] = v.cy - v.f * y2 / z2; out[2] = z2;
      return true;
    };
    v.request = function () { v.dirty = true; if (!raf && v.visible) raf = requestAnimationFrame(frame); };
    function frame(t) {
      raf = 0;
      if (document.hidden) { last = 0; return; }
      var dt = last ? Math.min(0.05, (t - last) / 1000) : 0; last = t;
      var dragging = drag || pinch;
      if (v.spin && !dragging) { v.yaw += dt * 0.1; v.dirty = true; }       // the checkbox is an explicit opt-in
      if (o.tick && o.tick(dt)) v.dirty = true;
      if (v.dirty && v.visible) { v.dirty = false; o.draw(v); }
      if (v.visible && (v.spin || (o.animating && o.animating()))) raf = requestAnimationFrame(frame); else last = 0;
    }
    v.zoom = function (k) { v.dist = Math.max(o.minDist || 1.4, Math.min(o.maxDist || 14, v.dist * k)); v.request(); };
    cv.addEventListener('pointerdown', function (e) {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      if (!v.active) return;
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      try { cv.setPointerCapture(e.pointerId); } catch (_) {}
      if (pts.size === 2) {
        var a = Array.from(pts.values());
        pinch = { d: Math.max(1, Math.hypot(a[0].x - a[1].x, a[0].y - a[1].y)), dist: v.dist }; drag = null; host.classList.remove('dragging');
      } else if (pts.size === 1) { drag = { x: e.clientX, y: e.clientY, id: e.pointerId }; host.classList.add('dragging'); }
    });
    cv.addEventListener('pointermove', function (e) {
      if (!pts.has(e.pointerId)) return;
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinch && pts.size >= 2) {
        var a = Array.from(pts.values()), d = Math.hypot(a[0].x - a[1].x, a[0].y - a[1].y);
        if (d > 0) { v.dist = Math.max(o.minDist || 1.4, Math.min(o.maxDist || 14, pinch.dist * pinch.d / d)); v.request(); }
        return;
      }
      if (!drag || e.pointerId !== drag.id) return;
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      v.yaw -= dx * 0.008; v.pitch = Math.max(-1.45, Math.min(1.45, v.pitch + dy * 0.008));     // same sense as sky3d.js
      v.request();
    });
    function up(e) {
      pts.delete(e.pointerId);
      if (pinch && pts.size === 1) {                                   // two fingers to one: keep orbiting
        var rest = Array.from(pts.entries())[0]; drag = { x: rest[1].x, y: rest[1].y, id: rest[0] };
      }
      if (pts.size < 2) pinch = null;
      if (drag && e.pointerId === drag.id) { drag = null; host.classList.remove('dragging'); }
      if (!pts.size) { drag = null; host.classList.remove('dragging'); }
    }
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(function (t) { cv.addEventListener(t, up); });
    cv.addEventListener('wheel', function (e) {
      if (document.activeElement !== cv) return;                       // never hijack page scrolling
      if (Math.abs(e.deltaY) < Math.abs(e.deltaX)) return;
      e.preventDefault(); v.zoom(Math.exp(Math.max(-0.3, Math.min(0.3, e.deltaY * (e.deltaMode ? 0.05 : 0.0015)))));
    }, { passive: false });
    cv.addEventListener('click', function () { try { cv.focus({ preventScroll: true }); } catch (_) { cv.focus(); } });
    cv.addEventListener('keydown', function (e) {
      var k = e.key, used = true;
      if (k === 'ArrowLeft') v.yaw += 0.12; else if (k === 'ArrowRight') v.yaw -= 0.12;
      else if (k === 'ArrowUp') v.pitch = Math.max(-1.45, v.pitch - 0.1); else if (k === 'ArrowDown') v.pitch = Math.min(1.45, v.pitch + 0.1);
      else if (k === '+' || k === '=') v.zoom(1 / 1.15); else if (k === '-' || k === '_') v.zoom(1.15);
      else if ((k === 'r' || k === 'R' || k === '0') && o.reset) o.reset();
      else used = false;
      if (used) { e.preventDefault(); v.request(); }
    });
    if (o.zin) o.zin.addEventListener('click', function () { v.zoom(1 / 1.2); });
    if (o.zout) o.zout.addEventListener('click', function () { v.zoom(1.2); });
    if (o.spin) {
      if (RM.matches) o.spin.checked = false;
      v.spin = o.spin.checked;
      o.spin.addEventListener('change', function () { v.spin = o.spin.checked; v.request(); });
    }
    if (o.gate && coarse) {                                            // touch: opt in to 3D, and back out again
      o.gate.hidden = false;
      var btn = o.gate.querySelector('button');
      btn.addEventListener('click', function () {
        v.active = !v.active; host.classList.toggle('active', v.active);
        btn.textContent = v.active ? 'Done · back to scrolling' : 'Tap to explore in 3D';
        btn.setAttribute('aria-pressed', String(v.active));
      });
    }
    if ('ResizeObserver' in window) new ResizeObserver(function () { resize(); v.request(); }).observe(cv);
    else window.addEventListener('resize', function () { resize(); v.request(); });
    resize();
    v.start = function (load) {                                       // load data the first time the viewer nears the screen
      var loaded = false;
      if (!('IntersectionObserver' in window)) { v.visible = true; if (load) load(); return; }
      new IntersectionObserver(function (es) {
        es.forEach(function (en) {
          v.visible = en.isIntersecting;
          if (v.visible && !loaded) { loaded = true; if (load) load(); }
          if (v.visible) { resize(); v.request(); }
        });
      }, { rootMargin: '400px' }).observe(host);
    };
    document.addEventListener('visibilitychange', function () { if (!document.hidden) v.request(); });
    return v;
  }

  // additive point splatting into a float buffer (optionally clipped to a screen column), then a soft tone map
  function Splat(v) {
    var s = { w: 0, h: 0, box: null, prev: null };
    s.begin = function () {
      if (s.w !== v.w || s.h !== v.h) {
        s.w = v.w; s.h = v.h; s.acc = new Float32Array(v.w * v.h * 3); s.img = v.ctx.createImageData(v.w, v.h);
        var d = s.img.data; for (var q = 0; q < d.length; q += 4) { d[q] = 5; d[q + 1] = 7; d[q + 2] = 12; d[q + 3] = 255; }
        s.prev = null;
      }
      s.box = [s.w, s.h, -1, -1];
    };
    s.points = function (P, C, n, xa, xb) {
      var m = v.mat(), c = m[0], sn = m[1], cp = m[2], sp = m[3], f = v.f, cx = v.cx, cy = v.cy, w = s.w, h = s.h, acc = s.acc;
      var px = v.pan[0], py = v.pan[1], pz = v.pan[2], dist = v.dist;
      var X0 = xa == null ? 0 : Math.round(xa), X1 = (xb == null ? w : Math.round(xb)) - 1, bx = s.box;
      for (var i = 0; i < n; i++) {
        var x = P[3 * i] - px, y = P[3 * i + 1] - py, z = pz - P[3 * i + 2];
        var x1 = c * x + sn * z, z1 = -sn * x + c * z;
        var y2 = cp * y + sp * z1, z2 = -sp * y + cp * z1 + dist;
        if (z2 < 0.05) continue;
        var X = (cx + f * x1 / z2) | 0, Y = (cy - f * y2 / z2) | 0;
        if (X < X0 || Y < 0 || X >= X1 || Y >= h - 1) continue;
        if (X < bx[0]) bx[0] = X; if (Y < bx[1]) bx[1] = Y; if (X > bx[2]) bx[2] = X; if (Y > bx[3]) bx[3] = Y;
        var k = (Y * w + X) * 3, r = C[3 * i], g = C[3 * i + 1], b = C[3 * i + 2];
        acc[k] += r; acc[k + 1] += g; acc[k + 2] += b;
        var r2 = r * 0.45, g2 = g * 0.45, b2 = b * 0.45, k2 = k + 3, k3 = k + w * 3, k4 = k3 + 3;    // 2x2 kernel
        acc[k2] += r2; acc[k2 + 1] += g2; acc[k2 + 2] += b2; acc[k3] += r2; acc[k3 + 1] += g2; acc[k3 + 2] += b2;
        acc[k4] += r2 * 0.6; acc[k4 + 1] += g2 * 0.6; acc[k4 + 2] += b2 * 0.6;
      }
    };
    s.end = function () {                                             // tone-map the union of this frame's and the last frame's box
      var d = s.img.data, acc = s.acc, w = s.w, b = s.box, pv = s.prev;
      var x0 = b[0], y0 = b[1], x1 = Math.min(w - 1, b[2] + 1), y1 = Math.min(s.h - 1, b[3] + 1);
      if (pv) { x0 = Math.min(x0, pv[0]); y0 = Math.min(y0, pv[1]); x1 = Math.max(x1, pv[2]); y1 = Math.max(y1, pv[3]); }
      if (x1 >= x0 && y1 >= y0) {
        for (var y = y0; y <= y1; y++) {
          for (var x = x0, k = (y * w + x0) * 3, q = (y * w + x0) * 4; x <= x1; x++, k += 3, q += 4) {
            var r = acc[k], g = acc[k + 1], bb = acc[k + 2];
            d[q] = 5 + 250 * r / (1 + r); d[q + 1] = 7 + 248 * g / (1 + g); d[q + 2] = 12 + 243 * bb / (1 + bb);
            acc[k] = 0; acc[k + 1] = 0; acc[k + 2] = 0;
          }
        }
      }
      s.prev = b[2] >= b[0] ? [b[0], b[1], Math.min(w - 1, b[2] + 1), Math.min(s.h - 1, b[3] + 1)] : null;
      v.ctx.putImageData(s.img, 0, 0);
    };
    return s;
  }

  function sphere(v, c, R, color, label, dash) {
    var ctx = v.ctx, o = [0, 0, 0];
    if (!v.project(c[0], c[1], c[2], o)) return;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.4 * v.dpr; ctx.setLineDash(dash ? [5 * v.dpr, 5 * v.dpr] : []);
    ctx.beginPath(); ctx.arc(o[0], o[1], v.f * R / o[2], 0, 2 * Math.PI); ctx.stroke();
    ctx.globalAlpha = 0.45; ctx.beginPath();
    var p = [0, 0, 0], first = true;
    for (var i = 0; i <= 64; i++) {
      var a = i / 64 * 2 * Math.PI;
      if (v.project(c[0] + R * Math.cos(a), c[1], c[2] + R * Math.sin(a), p)) { if (first) { ctx.moveTo(p[0], p[1]); first = false; } else ctx.lineTo(p[0], p[1]); }
    }
    ctx.stroke();
    if (label) {
      ctx.globalAlpha = 0.95; ctx.setLineDash([]); ctx.fillStyle = color; ctx.font = '600 ' + Math.round(11 * v.dpr) + 'px "IBM Plex Mono",monospace';
      ctx.fillText(label, o[0] + v.f * R / o[2] * 0.72, o[1] - v.f * R / o[2] * 0.72);
    }
    ctx.restore();
  }
  function ring(v, c, rpx, color, w, alpha) {
    var o = [0, 0, 0];
    if (!v.project(c[0], c[1], c[2], o)) return;
    var ctx = v.ctx; ctx.save(); ctx.globalAlpha = alpha == null ? 1 : alpha; ctx.strokeStyle = color; ctx.lineWidth = (w || 1.6) * v.dpr;
    ctx.beginPath(); ctx.arc(o[0], o[1], Math.max(4 * v.dpr, rpx * v.dpr), 0, 2 * Math.PI); ctx.stroke(); ctx.restore();
  }
  function text(v, s, x, y, color, align, size) {
    var ctx = v.ctx; ctx.save(); ctx.fillStyle = color; ctx.textAlign = align || 'left';
    ctx.font = '600 ' + Math.round((size || 11) * v.dpr) + 'px "IBM Plex Mono",monospace'; ctx.fillText(s, x, y); ctx.restore();
  }
  function seg(el, attr, cb) {
    if (!el) return;
    el.addEventListener('click', function (e) {
      var b = e.target.closest('button'); if (!b || !el.contains(b)) return;
      el.querySelectorAll('button').forEach(function (x) { x.setAttribute('aria-pressed', String(x === b)); });
      cb(b.getAttribute(attr));
    });
  }
  function press(el, attr, val) { if (el) el.querySelectorAll('button').forEach(function (x) { x.setAttribute('aria-pressed', String(x.getAttribute(attr) === String(val))); }); }
  function setFill(r) { r.style.setProperty('--p', (100 * (r.value - r.min) / (r.max - r.min)) + '%'); }

  // ------------------------------------------------------------------ halo data (A and B share it)
  var haloP = null, conceptsP = null;
  function loadConcepts() { if (!conceptsP) conceptsP = getJSON('assets/concepts_v52.json').catch(function (e) { conceptsP = null; throw e; }); return conceptsP; }
  function loadHalos() {
    if (!haloP) haloP = Promise.all([getJSON('assets/halos3d.json'),
                                     fetch('assets/halos3d.bin').then(function (r) { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); })])
      .then(function (a) {
        var meta = a[0], buf = a[1];
        meta.pairs.forEach(function (p) {
          ['cdm', 'wdm'].forEach(function (m) {
            var b = p[m], n = b.n_draw, q = new Int16Array(buf, b.off, 3 * n);
            b.lab = new Uint16Array(buf, b.off + 6 * n, n);
            b.flag = new Uint8Array(buf, b.off + 8 * n, n);
            b.xyz = new Float32Array(3 * n);
            var s = b.ext / 32767;
            for (var i = 0; i < 3 * n; i++) b.xyz[i] = q[i] * s;           // h^-1 kpc, relative to the group centre
            b.wt = b.nfof / n;                                             // display weight if subsampled
          });
        });
        return meta;
      }).catch(function (e) { haloP = null; throw e; });
    return haloP;
  }
  // exact bookkeeping (same definitions as analysis/ahf/aperture_check.py and v51lib.estimators)
  function share(b, T, ap) {
    var i, s, rem = 0, back = 0, nrem = 0;
    if (ap === 'fof') {
      for (i = 0; i < b.sats.length; i++) { s = b.sats[i]; if (s.n >= T * TOL) { rem += s.n; nrem++; } else back += s.n; }
      var excl = b.excl + back;
      return { own: excl, ref: b.nfof, share: excl / b.nfof, removed: rem, nrem: nrem, other: b.nfof - b.incl, refName: 'FoF particles' };
    }
    var cut = 0, out = 0;
    for (i = 0; i < b.sats.length; i++) { s = b.sats[i]; if (s.cin && s.n >= T * TOL) { cut += s.n_in; out += s.n - s.n_in; nrem++; } }
    var incl = b.incl_R + out, ex = b.incl_R - cut;
    return { own: ex, ref: incl, share: ex / incl, removed: cut + out, nrem: nrem, other: 0, out: out, refName: 'bound particles' };
  }
  function selSat(s, T, ap) { return ap === 'fof' ? s.n >= T * TOL : (s.cin && s.n >= T * TOL); }

  // ------------------------------------------------------------------ A: halo anatomy
  function initAnatomy() {
    var host = $('anatView'); if (!host) return;
    var st = { pair: 0, model: 'both', T: 20, ap: 'fof' }, meta = null, M = {};
    var hint = $('anatHint'), read = $('anatRead'), bars = $('anatBars'), out = $('anatDepthOut'), depthIn = $('anatDepth');
    var DIST = { both: 6.4, cdm: 4.2, wdm: 4.2 };
    function dist0() { return st.model === 'both' ? DIST.both * Math.max(1, 1.6 * v.h / Math.max(1, v.w)) : DIST[st.model]; }
    var v = View({ host: host, canvas: $('anatCanvas'), zin: $('anatIn'), zout: $('anatOut'), spin: $('anatSpin'), gate: $('anatGate'),
                   yaw: 0.5, pitch: 0.3, dist: DIST.both, draw: draw, reset: function () { v.yaw = 0.5; v.pitch = 0.3; v.dist = dist0(); v.request(); } });
    var sp = Splat(v);
    function models() { return st.model === 'both' ? ['cdm', 'wdm'] : [st.model]; }
    function build() {
      var p = meta.pairs[st.pair], scale = 1 / Math.max(p.cdm.r200c, p.wdm.r200c);
      models().forEach(function (m) {
        var b = p[m], n = b.n_draw, P = new Float32Array(3 * n), C = new Float32Array(3 * n), R2 = b.r200c * b.r200c;
        var wgt = 0.34 * Math.min(2.5, Math.max(0.6, b.wt)) * (coarse ? 1.6 : 1) * (v.dpr < 1.2 ? 1.3 : 1);
        var sel = b.sats.map(function (s) { return selSat(s, st.T, st.ap); });
        for (var i = 0; i < n; i++) {
          var x = b.xyz[3 * i], y = b.xyz[3 * i + 1], z = b.xyz[3 * i + 2];
          P[3 * i] = x * scale; P[3 * i + 1] = y * scale; P[3 * i + 2] = z * scale;
          var L = b.lab[i], col, w = wgt, isSel = L > 0 && L !== 65535 && sel[L - 1];
          if (L === 0) col = COL[m];
          else if (L === 65535) { col = COL.unb; w *= 0.7; }
          else if (isSel) { col = COL.cut; w *= 3.2; }
          else { col = COL[m]; w *= 1.1; }
          if (st.ap === 'r200c' && !isSel && (L === 65535 || (x * x + y * y + z * z) > R2)) w *= 0.12;   // not in the r200c estimator
          C[3 * i] = col[0] * w; C[3 * i + 1] = col[1] * w; C[3 * i + 2] = col[2] * w;
        }
        M[m] = { P: P, C: C, n: n, scale: scale, sel: sel };
      });
      readout(p);
      v.request();
    }
    function overlays(p, m, x0, x1) {
      var b = p[m], sc = M[m].scale, ctx = v.ctx;
      ctx.save(); ctx.beginPath(); ctx.rect(x0, 0, x1 - x0, v.h); ctx.clip();
      sphere(v, [0, 0, 0], b.r200c * sc, HEX[m], 'r₂₀₀c', st.ap !== 'r200c');
      b.sats.forEach(function (s, j) {
        var c = [s.pos[0] * sc, s.pos[1] * sc, s.pos[2] * sc];
        if (M[m].sel[j]) ring(v, c, 3 + 1.1 * Math.cbrt(s.n), HEX.cut, 1.4);
        else if (st.ap === 'fof' || s.cin) ring(v, c, 3 + 1.1 * Math.cbrt(s.n), 'rgba(200,210,230,.9)', 1, 0.35);     // faint: below n_thr, returned to the central
      });
      var narrowP = (x1 - x0) < 300 * v.dpr;
      text(v, m.toUpperCase() + (narrowP ? ' ' : '  r₂₀₀c = ') + b.r200c.toFixed(0) + (narrowP ? ' kpc/h' : ' h⁻¹kpc'), x0 + 10 * v.dpr, 50 * v.dpr, HEX[m], 'left', narrowP ? 10 : 11);
      ctx.restore();
    }
    function draw() {
      if (!meta) return;
      var p = meta.pairs[st.pair], ms = models(), cx0 = v.cx;
      sp.begin();
      if (ms.length === 2) {
        v.cx = v.w / 4; sp.points(M.cdm.P, M.cdm.C, M.cdm.n, 0, v.w / 2);
        v.cx = 3 * v.w / 4; sp.points(M.wdm.P, M.wdm.C, M.wdm.n, v.w / 2, v.w);
      } else sp.points(M[ms[0]].P, M[ms[0]].C, M[ms[0]].n);
      sp.end();
      if (ms.length === 2) {
        v.cx = v.w / 4; overlays(p, 'cdm', 0, v.w / 2);
        v.cx = 3 * v.w / 4; overlays(p, 'wdm', v.w / 2, v.w);
        var ctx = v.ctx; ctx.save(); ctx.strokeStyle = 'rgba(200,210,230,.25)'; ctx.lineWidth = v.dpr;
        ctx.beginPath(); ctx.moveTo(v.w / 2, 0); ctx.lineTo(v.w / 2, v.h); ctx.stroke(); ctx.restore();
      } else overlays(p, ms[0], 0, v.w);
      v.cx = cx0;
    }
    function line(name, m, s) {
      var t = '<b style="color:var(--' + m + ')">' + name + '</b> keeps <b>' + pct(s.share) + '</b> as its own (' + int(s.own) + ' of ' + int(s.ref) + ' ' + s.refName;
      t += '; ' + s.nrem + ' satellite' + (s.nrem === 1 ? '' : 's') + ' subtracted, ' + int(s.removed) + ' particles';
      if (s.other > 0) t += '; ' + int(s.other) + ' FoF members unbound';
      if (s.out > 0) t += ', ' + int(s.out) + ' of them outside r₂₀₀c and added to the denominator';
      return t + ')';
    }
    function readout(p) {
      var c = share(p.cdm, st.T, st.ap), w = share(p.wdm, st.T, st.ap), r = w.share / c.share;
      var depth = meta.mhm / st.T, dtxt = fmt(depth, depth < 20 ? 1 : 0), est = st.ap === 'fof' ? 'exclusive ÷ FoF mass (whole group)' :
        'exclusive ÷ inclusive bound mass: bound particles in r₂₀₀c plus the outer parts of subtracted satellites centred inside it';
      var tail = r > 1.0005 ? ': the warm twin’s share kept as its own central is larger by ' + pct(r - 1) + '.' :
                 r < 0.9995 ? ': the cold twin’s share is larger by ' + pct(1 / r - 1) + '.' : ': no difference for this pair.';
      read.innerHTML = 'Pair ' + (st.pair + 1) + ' · n<sub>thr</sub> = <b>' + st.T + '</b> particles (depth N<sub>hm</sub>/n<sub>thr</sub> = ' + dtxt + ') · ' + est +
        '<br>' + line('CDM', 'cdm', c) + '<br>' + line('WDM', 'wdm', w) +
        '<br>Double ratio of the shares <b>r = ' + fmt(r) + '</b>' + tail +
        ' <span style="color:var(--ink-3)">Shares, not masses: the twins have ' + int(p.cdm.nfof) + ' and ' + int(p.wdm.nfof) + ' FoF particles.</span>';
      bars.innerHTML = '<p class="ctl-label" style="margin:0 0 .2rem">Share of ' + (st.ap === 'fof' ? 'FoF mass' : 'inclusive bound mass (r₂₀₀c)') + '</p>' +
        ['cdm', 'wdm'].map(function (m) {
          var s = m === 'cdm' ? c : w;
          return '<div class="hbar"><span class="hl" style="color:var(--' + m + ')">' + m.toUpperCase() + '</span><span class="ht"><i style="width:' + (100 * s.share).toFixed(2) + '%;background:var(--' + m + ')"></i><i class="cut" style="width:' + (100 * s.removed / s.ref).toFixed(2) + '%"></i><i class="unb" style="width:' + (100 * s.other / s.ref).toFixed(2) + '%"></i></span><span class="hv">' + pct(s.share) + '</span></div>';
        }).join('') + '<div class="keyline" style="margin-top:.2rem"><span><i style="background:#FF5D8F"></i>subtracted</span><span><i class="unbsw"></i>unbound</span></div>';
      out.textContent = 'n_thr = ' + st.T + ' · depth ' + dtxt;
      depthIn.setAttribute('aria-valuetext', 'n_thr = ' + st.T + ' particles, depth ' + dtxt);
    }
    function fromSlider() {
      if (!meta) return;
      st.T = Math.round(20 * Math.pow(30, depthIn.value / 1000)); setFill(depthIn);
      press($('anatDepthQuick'), 'data-t', st.T); build();
    }
    depthIn.addEventListener('input', fromSlider);
    seg($('anatDepthQuick'), 'data-t', function (t) {
      if (!meta) return;
      st.T = +t; depthIn.value = Math.round(1000 * Math.log(st.T / 20) / Math.log(30)); setFill(depthIn); build();
    });
    seg($('anatModel'), 'data-m', function (m) { st.model = m; v.dist = dist0(); if (meta) build(); });
    seg($('anatAp'), 'data-ap', function (a) { st.ap = a; if (meta) build(); });
    $('anatPair').addEventListener('change', function (e) { st.pair = +e.target.value; if (meta) build(); });
    function load() { loadHalos().then(function (m) {
      meta = m;
      var srt = m.pairs.map(function (p) { return p.lr_native; }).sort(function (a, b) { return a - b; });
      $('anatPair').innerHTML = m.pairs.map(function (p, i) {
        var tags = [];
        if (i === 0) tags.push('most massive');
        if (p.lr_native === srt[srt.length - 1]) tags.push('strongest bias, a tail pair');
        if (!p.cdm.sats.length && !p.wdm.sats.length) tags.push('no satellites');
        if (Math.abs(Math.exp(p.lr_native) - 1.076) < 0.002) tags.push('near the seed-42 median');
        return '<option value="' + i + '">Pair ' + (i + 1) + ' · r = ' + fmt(Math.exp(p.lr_native)) + (tags.length ? ' · ' + tags.join(', ') : '') + '</option>';
      }).join('');
      hint.textContent = coarse ? 'Real particles · seed 42' : 'Drag · +/− zoom · R resets';
      v.dist = dist0(); setFill(depthIn); build();
    }).catch(function () { hint.textContent = 'Could not load the halo data.'; read.textContent = FAIL; }); }
    v.start(load);
  }

  // ------------------------------------------------------------------ B: AHF unbinding
  function initAhf() {
    var host = $('ahf3View'); if (!host) return;
    var st = { pair: 0, vt: '15', twin: 'cdm', color: 'ahf', focus: false }, meta = null, P = null, CC = {}, n = 0, scale = 1, mix = 0, timer = 0, obj = null;
    var read = $('ahf3Read'), hint = $('ahf3Hint'), tag = $('ahf3Tag');
    var v = View({ host: host, canvas: $('ahf3Canvas'), zin: $('ahf3In'), zout: $('ahf3Out'), spin: $('ahf3Spin'), gate: $('ahf3Gate'),
                   yaw: 0.9, pitch: 0.25, dist: 3.0, minDist: 0.7, draw: draw, tick: tick, animating: function () { return mix !== target(); },
                   reset: function () { frame(); v.yaw = 0.9; v.pitch = 0.25; v.request(); } });
    var sp = Splat(v), Cmix = null;
    function target() { return st.vt === '15' ? 0 : 1; }
    function tick(dt) {
      var t = target(); if (mix === t) return false;
      var step = RM.matches ? 1 : dt * 1.4; mix = t > mix ? Math.min(t, mix + step) : Math.max(t, mix - step);
      return true;
    }
    function frame() {
      if (st.focus && obj) { v.pan = [obj.pos[0] * scale, obj.pos[1] * scale, obj.pos[2] * scale]; v.dist = 1.25; }
      else { v.pan = [0, 0, 0]; v.dist = 3.0; }
    }
    // colours at one VescTune setting (V = 15 or 10). Subhalo membership is AHF's own (flag bits 3/4).
    function colours(b, V) {
      var C = new Float32Array(3 * n), wgt = 0.32 * Math.max(0.6, b.wt) * (coarse ? 1.6 : 1) * (v.dpr < 1.2 ? 1.3 : 1);
      for (var i = 0; i < n; i++) {
        var f = b.flag[i], L = b.lab[i], inR = (f & 1) !== 0;
        var s15 = (f & 8) !== 0, s10 = (f & 16) !== 0, inSub = V === 15 ? s15 : s10, shed = s15 && !s10;
        var col, w;
        if (shed && V === 10) {                                        // faint trace of what came off
          col = st.color === 'own' ? (L === 0 ? COL.own : L === 65535 ? COL.unb : COL.sat) : COL.shell; w = wgt * (st.focus ? 1.6 : 0.8);
        } else if (inSub || shed) {
          if (st.color === 'own') { col = L === 0 ? COL.own : L === 65535 ? COL.unb : COL.sat; w = wgt * (st.focus ? 7 : 3.6); }
          else { col = shed ? COL.shell : COL.cut; w = wgt * (st.focus ? 7 : 3.6); }
        } else { col = L === 65535 ? COL.unb : COL[st.twin]; w = wgt * (inR ? 0.6 : 0.15) * (st.focus ? 0.45 : 1); }
        C[3 * i] = col[0] * w; C[3 * i + 1] = col[1] * w; C[3 * i + 2] = col[2] * w;
      }
      return C;
    }
    function build() {
      var p = meta.pairs[st.pair], b = p[st.twin];
      scale = 1 / (b.r200c * 1.45);
      n = b.n_draw; P = new Float32Array(3 * n);
      for (var i = 0; i < 3 * n; i++) P[i] = b.xyz[i] * scale;
      CC = { a: colours(b, 15), b: colours(b, 10) }; Cmix = new Float32Array(3 * n); lastMix = -1; lastTag = '';
      obj = (b.ahf15 && b.ahf15.subs.filter(function (x) { return x.owner === 'central'; })[0]) || (b.ahf15 && b.ahf15.subs[0]) || null;
      var fb = $('ahf3Focus'); fb.disabled = !obj;
      if (!obj && st.focus) { st.focus = false; fb.setAttribute('aria-pressed', 'false'); fb.textContent = 'Zoom to the object'; }
      frame(); readout(p); v.request();
    }
    var lastMix = -1, lastTag = '';
    function draw() {
      if (!P) return;
      var a = CC.a, b = CC.b, t = mix;
      if (t !== lastMix) { for (var i = 0; i < Cmix.length; i++) Cmix[i] = a[i] + (b[i] - a[i]) * t; lastMix = t; }
      sp.begin(); sp.points(P, Cmix, n); sp.end();
      var c = meta.pairs[st.pair][st.twin];
      sphere(v, [0, 0, 0], c.r200c * scale, HEX[st.twin], 'r₂₀₀c', false);
      c.sats.forEach(function (s) { if (s.cin) ring(v, [s.pos[0] * scale, s.pos[1] * scale, s.pos[2] * scale], 3 + 1.1 * Math.cbrt(s.n), HEX.sat, 1.5); });
      var tg = st.twin.toUpperCase() + ' · VescTune ' + (mix < 0.01 ? '1.5' : mix > 0.99 ? '1.0' : '1.5 → 1.0');
      if (tg !== lastTag) { tag.textContent = tg; tag.style.color = mix < 0.5 ? HEX.shell : HEX.cut; lastTag = tg; }
    }
    function ownerTxt(o) { return o === 'central' ? 'mostly our central' : o === 'sat_cin' ? 'mostly one of our satellites centred inside r₂₀₀c' : o === 'sat_cout' ? 'mostly one of our satellites centred outside r₂₀₀c' : 'other'; }
    function counts(b) {
      var k = { s15: 0, shed: 0, shedC: 0, shedU: 0, shedS: 0, hostDrop: 0 };
      for (var i = 0; i < b.n_draw; i++) {
        var f = b.flag[i], L = b.lab[i], s15 = (f & 8) !== 0, s10 = (f & 16) !== 0;
        if (s15) k.s15++;
        if (s15 && !s10) { k.shed++; if (L === 0) k.shedC++; else if (L === 65535) k.shedU++; else k.shedS++; }
        if (s10 && (f & 2) && !(f & 4)) k.hostDrop++;                  // still in the subhalo, no longer subtracted from the host
      }
      return k;
    }
    function readout(p) {
      var tw = st.twin, b = p[tw], A = b['ahf' + st.vt];
      if (!A) { read.innerHTML = '<p class="readout">AHF found no host for this halo.</p>'; return; }
      var k = counts(b), V = st.vt === '15' ? '1.5' : '1.0';
      var oc = share(p.cdm, 20, 'r200c'), ow = share(p.wdm, 20, 'r200c');
      var aC = p.cdm['ahf' + st.vt], aW = p.wdm['ahf' + st.vt];
      var rA = ((aW.host_n - aW.host_sub) / aW.host_n) / ((aC.host_n - aC.host_sub) / aC.host_n);
      var lst = A.subs.map(function (s) { return '<li><b>' + int(s.n) + '</b> particles (' + int(s.n_host) + ' inside the host): ' + ownerTxt(s.owner) + '</li>'; }).join('');
      var h = '<p class="readout" style="margin:0">' + tw.toUpperCase() + ' halo of pair ' + (st.pair + 1) + ', VescTune <b>' + V + '</b>. ';
      if (k.s15) {
        h += 'From 1.5 to 1.0, AHF\'s subhaloes here lose <b>' + int(k.shed) + '</b> of ' + int(k.s15) + ' FoF-member particles: <b>' + int(k.shedC) + '</b> belong to our central, ' + int(k.shedU) + ' are unbound FoF members, ' + int(k.shedS) + ' belong to our satellites. ';
        if (k.hostDrop) h += 'Separately, ' + int(k.hostDrop) + ' particles stay in a subhalo but leave AHF\'s host (host ' + int(b.ahf15.host_n) + ' → ' + int(b.ahf10.host_n) + ' particles), so AHF no longer counts them as subtracted. ';
      } else h += 'AHF finds no subhalo of 20 or more particles in this host. ';
      var ours = tw === 'cdm' ? oc : ow;
      h += '<br>Subtracted from the host: AHF <b>' + int(A.host_sub) + '</b> of ' + int(A.host_n) + '; ours (whole satellites centred inside r₂₀₀c) <b>' + int(ours.removed) + '</b>' + (ours.out > 0 ? ' (' + int(ours.removed - ours.out) + ' inside r₂₀₀c)' : '') + '.' +
        '<br>Pair double ratio inside r₂₀₀c: AHF <b>' + fmt(rA) + '</b> at ' + V + ', ours <b>' + fmt(ow.share / oc.share) + '</b>' +
        (p.wdm.ahf15 && p.wdm.ahf15.host_sub > 0 && tw === 'cdm' ? ' (the warm twin also loses most of a large AHF subhalo here, ' + int(p.wdm.ahf15.host_sub) + ' → ' + int(p.wdm.ahf10.host_sub) + ' subtracted particles, a larger share of its host than in CDM, so AHF\'s ratio rises at 1.0 instead of falling; switch to WDM to see it)' : '') + '.</p>';
      read.innerHTML = h + (lst ? '<ul class="mini">' + lst + '</ul>' : '');
    }
    function setVt(x) {
      st.vt = x; press($('ahf3Vt'), 'data-vt', x);
      if (meta) readout(meta.pairs[st.pair]); v.request();
    }
    seg($('ahf3Vt'), 'data-vt', function (x) { stopAuto(); setVt(x); });
    seg($('ahf3Twin'), 'data-tw', function (x) { st.twin = x; if (meta) build(); });
    seg($('ahf3Color'), 'data-c', function (x) { st.color = x; if (meta) build(); });
    $('ahf3Focus').addEventListener('click', function () {
      if (!meta) return;
      st.focus = !st.focus; this.setAttribute('aria-pressed', String(st.focus));
      this.textContent = st.focus ? 'Show the whole halo' : 'Zoom to the object'; build();
    });
    var play = $('ahf3Play');
    function stopAuto() { if (timer) { clearInterval(timer); timer = 0; play.setAttribute('aria-pressed', 'false'); read.setAttribute('aria-live', 'polite'); } }
    play.addEventListener('click', function () {
      if (!meta) return;
      if (timer) { stopAuto(); return; }
      play.setAttribute('aria-pressed', 'true'); read.setAttribute('aria-live', 'off');
      setVt(st.vt === '15' ? '10' : '15');
      timer = setInterval(function () {
        if (!v.visible || document.hidden) return;
        setVt(st.vt === '15' ? '10' : '15');
      }, 2600);
    });
    $('ahf3Pair').addEventListener('change', function (e) { st.pair = +e.target.value; if (meta) build(); });
    function load() { loadHalos().then(function (m) {
      meta = m;
      var cen = function (i) { return m.pairs[i].cdm.ahf15.subs.filter(function (x) { return x.owner === 'central'; })[0]; };
      var warm = function (i) { return m.pairs[i].wdm.ahf15 && m.pairs[i].wdm.ahf15.host_sub > 0 ? 1 : 0; };
      var idx = m.pairs.map(function (p, i) { return i; }).filter(function (i) { return m.pairs[i].n_ahf_central_15 > 0; })
        .sort(function (a, b) { return (warm(a) - warm(b)) || (cen(b).n - cen(a).n); });     // clean CDM-only cases first
      $('ahf3Pair').innerHTML = idx.map(function (i) {
        return '<option value="' + i + '">Pair ' + (i + 1) + ' · AHF object of ' + int(cen(i).n) + ' particles at 1.5' + (warm(i) ? ' · warm twin has one too' : '') + '</option>';
      }).join('');
      st.pair = idx[0];
      hint.textContent = coarse ? 'Seed 42' : 'Drag · +/− zoom · R resets';
      build();
    }).catch(function () { hint.textContent = 'Could not load the halo data.'; read.textContent = FAIL; }); }
    // five-seed summary bars
    function summary() { loadConcepts().then(function (d) {
      var a = d.ahf, rows = [
        ['Share of AHF\'s subtracted CDM mass in subhaloes dominated by our central', a['15'].cdm.owner.central.inhost / a['15'].cdm.ahf_sub, a['10'].cdm.owner.central.inhost / a['10'].cdm.ahf_sub, null, 1, function (x) { return pct(x, 0); }],
        ['AHF\'s subtracted CDM mass inside r₂₀₀c, in units of ours', a['15'].cdm.ahf_sub / a['15'].cdm.sf_sub, a['10'].cdm.ahf_sub / a['10'].cdm.sf_sub, 1, 2, function (x) { return fmt(x, 2) + '×'; }],
        ['Mean bias inside r₂₀₀c, exp⟨ln r⟩ − 1, all direct AHF subhaloes (ours: +2.4% to +2.6%)', a.pairs.ahf15.mean - 1, a.pairs.ahf10.mean - 1, 0.0245, 0.05, function (x) { return '+' + pct(x); }]];
      $('ahf3Sum').innerHTML = rows.map(function (r) {
        var mx = r[4], tick = r[3] != null ? '<b class="ref" style="left:' + (100 * r[3] / mx) + '%" title="ours"></b>' : '';
        return '<div class="cmp"><p>' + r[0] + '</p>' +
          '<div class="hbar"><span class="hl">1.5</span><span class="ht"><i style="width:' + (100 * r[1] / mx) + '%;background:var(--wdm)"></i>' + tick + '</span><span class="hv">' + r[5](r[1]) + '</span></div>' +
          '<div class="hbar"><span class="hl">1.0</span><span class="ht"><i style="width:' + (100 * r[2] / mx) + '%;background:var(--depth)"></i>' + tick + '</span><span class="hv">' + r[5](r[2]) + '</span></div></div>';
      }).join('') + '<p class="cap" style="margin-top:.5rem">Five seeds, M<sub>hm</sub> = 3000, 120 pairs. The black tick marks ours. The 1.0 match is a net balance, not the same particles: AHF still subtracts ' + int(a['10'].cdm.ahf_only_central) + ' particles of our centrals, and its tighter hosts drop some satellite particles we subtract. Counting only AHF subhaloes centred inside r₂₀₀c (Table 8’s estimator), the means are 1.034 and 1.024. CDM subhaloes dominated by our central: ' +
        a['15'].cdm.owner.central.n + ' at VescTune 1.5, ' + a['10'].cdm.owner.central.n + ' at 1.0 (all ' + a['10'].wdm.owner.central.n + ' warm ones remain); dominated by one of our satellites centred inside r₂₀₀c: ' + a['15'].cdm.owner.sat_cin.n + ' → ' + a['10'].cdm.owner.sat_cin.n + '.</p>';
    }).catch(function () { $('ahf3Sum').textContent = FAIL; }); }
    v.start(function () { load(); summary(); });
  }

  // ------------------------------------------------------------------ C: convergence, 2D dot-and-interval chart
  function initConv() {
    var box = $('convChart'); if (!box) return;
    var st = { m: '3000', stat: 'median', mode: 'val' }, D = null;
    var VARS = [['production', 'Production', 'Production'], ['eps/2', 'ε / 2', 'ε / 2'], ['eta/2', 'η and step cap / 2', 'η, step / 2'], ['mesh 4n', 'PM mesh 4n', 'mesh 4n'], ['n256', '256³, 8× mass res.', '256³']];
    var ORIG43 = { median: 1.080, d15: 1.036 };    // seed 43's original production run at M_hm = 3000 (paper Sections 4.2 and 6.1)
    var read = $('convRead');
    function val(variant, seed) {
      if (variant === 'n256') { if (st.m !== '3000') return null; var q = D.n256[seed]; return q && q[st.stat]; }
      var t = D.triad[st.m][variant]; return t && t[seed] && t[seed][st.stat];
    }
    function draw() {
      if (!D) return;
      var W = Math.max(300, box.clientWidth), narrow = W < 560, L = narrow ? 86 : 170, R = 16, rowH = 46, top = 44;
      var rows = VARS.filter(function (va) { return va[0] !== 'n256' || st.m === '3000'; });
      var H = top + rows.length * rowH + 52;
      var prod = { '42': val('production', '42'), '43': val('production', '43') };
      var pts = [];
      rows.forEach(function (va, i) {
        ['42', '43'].forEach(function (s) {
          var x = val(va[0], s); if (!x || x[0] == null) return;
          pts.push({ row: i, seed: s, var: va, v: x[0], lo: x[1], hi: x[2], d: x[0] - prod[s][0],
                     dl: x[1] != null ? x[1] - prod[s][0] : null, dh: x[2] != null ? x[2] - prod[s][0] : null });
        });
      });
      var orig = st.m === '3000' ? ORIG43[st.stat] : null, showOrig = orig != null, band = st.m === '3000' && st.stat === 'median';
      var xs = [];
      pts.forEach(function (p) {
        if (st.mode === 'val') { xs.push(p.v); if (p.lo != null) xs.push(p.lo, p.hi); }
        else { xs.push(p.d); if (p.dl != null) xs.push(p.dl, p.dh); }
      });
      if (showOrig) xs.push(st.mode === 'val' ? orig : orig - prod['43'][0]);
      var lo, hi;
      if (st.mode === 'val') { lo = Math.min(1, Math.min.apply(null, xs)); hi = Math.max(lo + 0.03, Math.max.apply(null, xs)); }
      else { var mxa = Math.max(band ? 0.035 : 0.01, Math.max.apply(null, xs.map(Math.abs))); lo = -mxa; hi = mxa; }
      var pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
      var X = function (x) { return L + (x - lo) / (hi - lo) * (W - L - R); };
      var Y = function (i) { return top + i * rowH + rowH / 2; };
      var g = ['<svg viewBox="0 0 ' + W + ' ' + H + '" height="' + H + '" role="group" aria-label="Convergence tests: one row per run, one marker per seed">'];
      if (st.mode === 'val') {
        if (lo < 1) g.push('<line class="ref" x1="' + X(1) + '" x2="' + X(1) + '" y1="' + (top - 8) + '" y2="' + (H - 48) + '"></line><text x="' + X(1) + '" y="' + (top - 12) + '" text-anchor="middle">r = 1</text>');
        ['42', '43'].forEach(function (s) {
          if (prod[s]) g.push('<line x1="' + X(prod[s][0]) + '" x2="' + X(prod[s][0]) + '" y1="' + (top - 4) + '" y2="' + (H - 48) + '" stroke="' + (s === '42' ? 'var(--ink)' : 'var(--s2d)') + '" stroke-dasharray="2 4" opacity=".6"></line>');
        });
      } else {
        if (band) g.push('<rect x="' + X(-D.chaos_noise) + '" y="' + (top - 4) + '" width="' + (X(D.chaos_noise) - X(-D.chaos_noise)) + '" height="' + (H - 48 - top + 4) + '" fill="var(--depth-soft)"></rect>' +
          '<text x="' + X(0) + '" y="' + (top - 26) + '" text-anchor="middle" style="fill:var(--depth);font-size:11px">± 0.03 chaos noise</text>');
        g.push('<line class="ref" x1="' + X(0) + '" x2="' + X(0) + '" y1="' + (top - 8) + '" y2="' + (H - 48) + '"></line>');
        g.push('<text x="' + X(0) + '" y="' + (top - 12) + '" text-anchor="middle">production</text>');
      }
      var ticks = [], step = (hi - lo) > 0.12 ? 0.04 : (hi - lo) > 0.05 ? 0.02 : (hi - lo) > 0.02 ? 0.01 : 0.005;
      for (var t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) ticks.push(t);
      g.push('<g class="axis">' + ticks.map(function (t) {
        var lab = st.mode === 'val' ? t.toFixed(step < 0.01 ? 3 : 2) : (t > 0.0005 ? '+' : t < -0.0005 ? '−' : '') + Math.abs(t).toFixed(step < 0.01 ? 3 : 2);
        return '<line x1="' + X(t) + '" x2="' + X(t) + '" y1="' + (H - 48) + '" y2="' + (H - 43) + '"></line><text x="' + X(t) + '" y="' + (H - 28) + '" text-anchor="middle">' + lab + '</text>';
      }).join('') + '<line x1="' + L + '" x2="' + (W - R) + '" y1="' + (H - 48) + '" y2="' + (H - 48) + '"></line></g>' +
        '<text class="lab" x="' + ((L + W - R) / 2) + '" y="' + (H - 8) + '" text-anchor="middle">' + (st.mode === 'val' ? 'excl/FoF double ratio r' : 'r minus the same seed\'s production value') + '</text>');
      rows.forEach(function (va, i) {
        g.push('<g class="grid"><line x1="' + L + '" x2="' + (W - R) + '" y1="' + (Y(i) + rowH / 2) + '" y2="' + (Y(i) + rowH / 2) + '"></line></g>' +
          '<text class="lab" x="' + (L - 10) + '" y="' + (Y(i) + 4) + '" text-anchor="end"' + (va[0] === 'n256' ? ' style="fill:var(--s2d)"' : '') + '>' + (narrow ? va[2] : va[1]) + '</text>');
      });
      pts.forEach(function (p, k) {
        var y = Y(p.row) + (p.seed === '42' ? -8 : 8), cx = X(st.mode === 'val' ? p.v : p.d);
        var a = st.mode === 'val' ? p.lo : p.dl, b = st.mode === 'val' ? p.hi : p.dh;
        var colr = p.seed === '42' ? 'var(--ink)' : 'var(--s2d)';
        var label = p.var[1] + ', seed ' + p.seed + ': ' + fmt(p.v) + (p.lo != null && p.hi != null ? ' [' + fmt(p.lo) + ', ' + fmt(p.hi) + ']' : ' (interval not tabulated)') +
          (p.var[0] !== 'production' ? ', ' + (p.d >= 0 ? '+' : '−') + fmt(Math.abs(p.d)) + ' from this seed\'s production run' : '');
        g.push('<g class="pt" tabindex="0" role="img" aria-label="' + label + '">' +
          (a != null && b != null ? '<line x1="' + X(a) + '" x2="' + X(b) + '" y1="' + y + '" y2="' + y + '" stroke="' + colr + '" stroke-width="1.6"></line>' : '') +
          (p.seed === '42' ? '<circle cx="' + cx + '" cy="' + y + '" r="5.5" fill="' + colr + '"></circle>' :
            '<path d="M' + cx + ' ' + (y - 6.5) + 'L' + (cx + 6.5) + ' ' + y + 'L' + cx + ' ' + (y + 6.5) + 'L' + (cx - 6.5) + ' ' + y + 'Z" fill="' + colr + '"></path>') +
          '<rect x="' + L + '" y="' + (y - 8) + '" width="' + (W - L - R) + '" height="16" fill="transparent"></rect></g>');
      });
      if (showOrig) {
        var ox = X(st.mode === 'val' ? orig : orig - prod['43'][0]), oy = Y(0) + 8;
        g.push('<g class="pt" tabindex="0" role="img" aria-label="Seed 43, the original production run before the chaos-control rerun: ' + fmt(orig) + '">' +
          '<line x1="' + ox + '" x2="' + ox + '" y1="' + (top - 4) + '" y2="' + (oy - 7) + '" stroke="var(--s2d)" stroke-dasharray="1 2"></line>' +
          '<path d="M' + ox + ' ' + (oy - 6.5) + 'L' + (ox + 6.5) + ' ' + oy + 'L' + ox + ' ' + (oy + 6.5) + 'L' + (ox - 6.5) + ' ' + oy + 'Z" fill="var(--bg-elev)" stroke="var(--s2d)" stroke-width="1.6"></path>' +
          '<text x="' + (ox > W - 140 ? ox - 6 : ox + 6) + '" y="' + (top - 2) + '" text-anchor="' + (ox > W - 140 ? 'end' : 'start') + '" style="font-size:11px;fill:var(--s2d)">seed 43, original run</text></g>');
      }
      g.push('</svg>');
      box.innerHTML = g.join('');
      box.querySelectorAll('.pt').forEach(function (el) {
        var show = function () { read.innerHTML = '<b>' + el.getAttribute('aria-label') + '</b><br>' + summary(pts); };
        el.addEventListener('mouseenter', show); el.addEventListener('focus', show); el.addEventListener('click', show);
        el.addEventListener('mouseleave', function () { read.innerHTML = summary(pts); });
      });
      read.innerHTML = summary(pts);
      $('convLegend').innerHTML = '<span><svg viewBox="0 0 14 14"><circle cx="7" cy="7" r="5" fill="var(--ink)"/></svg>seed 42</span><span><svg viewBox="0 0 14 14"><path d="M7 1L13 7L7 13L1 7Z" fill="var(--s2d)"/></svg>seed 43</span><span>lines: ' + (st.mode === 'val' ? '16–84% bootstrap interval' : 'each run\'s own 16–84% interval, shifted (not an interval on the difference)') + '</span>' +
        (st.mode === 'val' ? '<span>dotted: each seed\'s production value</span>' : '') + (showOrig ? '<span><svg viewBox="0 0 14 14"><path d="M7 1L13 7L7 13L1 7Z" fill="none" stroke="var(--s2d)" stroke-width="1.6"/></svg>seed 43 before its 10⁻⁹ rerun</span>' : '') + (band && st.mode === 'dif' ? '<span>band: ± 0.03, measured on this median only</span>' : '');
    }
    function summary(pts) {
      var name = st.stat === 'median' ? 'excl/FoF median' : st.stat === 'mean' ? 'excl/FoF mean exp⟨ln r⟩' : 'depth-15 excl/FoF median';
      var sp = {};
      pts.forEach(function (p) { if (p.var[0] === 'n256') return; var s = sp[p.seed] || (sp[p.seed] = [9, -9]); s[0] = Math.min(s[0], p.v); s[1] = Math.max(s[1], p.v); });
      var txt = 'M<sub>hm</sub> = ' + st.m + ' (128³ particles) · ' + name + '.';
      Object.keys(sp).forEach(function (s) { txt += ' Seed ' + s + ': the four 128³ runs lie within <b>' + fmt(sp[s][0]) + '–' + fmt(sp[s][1]) + '</b> (spread ' + fmt(sp[s][1] - sp[s][0]) + ').'; });
      txt += st.m === '3000' ? (st.stat === 'median' ? ' Changing seed 43\'s softening by one part in 10⁹ moved this median from 1.080 to 1.049: that is the chaotic noise.' : ' Chaotic noise was measured on the median (0.03); mean shifts move by up to 0.04 between softening reruns.')
                             : ' Chaotic rerun noise was only measured at M<sub>hm</sub> = 3000.';
      if (st.m === '300' && st.stat === 'd15') txt += ' At M<sub>hm</sub> = 300, depth 15 is n<sub>thr</sub> = 20, the native threshold, so these equal the native medians.';
      return txt;
    }
    seg($('convStat'), 'data-st', function (x) { st.stat = x; draw(); });
    seg($('convM'), 'data-m', function (x) { st.m = x; draw(); });
    seg($('convMode'), 'data-mode', function (x) { st.mode = x; draw(); });
    var lastW = 0;
    if ('ResizeObserver' in window) new ResizeObserver(function () { if (box.clientWidth !== lastW) { lastW = box.clientWidth; draw(); } }).observe(box);
    else window.addEventListener('resize', draw);
    loadConcepts().then(function (d) {
      D = d; draw();
      var rows = [], f = function (x) { return x && x[0] != null ? fmt(x[0]) + (x[1] != null && x[2] != null ? ' <span class="small">[' + fmt(x[1]) + ', ' + fmt(x[2]) + ']</span>' : '') : '–'; };
      ['3000', '1000', '300'].forEach(function (m) {
        VARS.forEach(function (va) {
          ['42', '43'].forEach(function (s) {
            var t = va[0] === 'n256' ? (m === '3000' ? d.n256[s] : null) : (d.triad[m][va[0]] || {})[s];
            if (!t) return;
            rows.push('<tr><td>' + (va[0] === 'n256' ? '3000 (24000 own)' : m) + '</td><td>' + va[1] + '</td><td>' + s + '</td><td>' + f(t.median) + '</td><td>' + f(t.mean) + '</td><td>' + f(t.d15) + '</td></tr>');
          });
        });
      });
      $('convTable').innerHTML = '<table class="t" aria-label="Convergence tests, all values"><thead><tr><th>M<sub>hm</sub> (128³ particles)</th><th>Run</th><th>Seed</th><th>Median</th><th>Mean exp⟨ln r⟩</th><th>Depth-15 median</th></tr></thead><tbody>' + rows.join('') + '</tbody></table>';
    }).catch(function () { box.textContent = FAIL; });
  }

  function boot() { initAnatomy(); initAhf(); initConv(); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
})();
