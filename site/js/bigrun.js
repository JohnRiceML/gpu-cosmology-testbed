/* The big run (paper v5.2): the 256^3 / 20 h^-1 Mpc five-seed suite, as it arrives.
     #brMeter     seeds done (per model: 5 at M_hm 3000, 4 at M_hm 300), pooled pairs, pooled mean, the
                  matched-depth (native depth-15) value, and the pooled mean after each seed (SVG, animated once)
     #brBox       3D box of every matched halo of the shown seeds (Canvas 2D orbit camera, additive glow)
     #brSlope     the same halo at 128^3 and at 256^3 (SVG slope chart, synced with the box; roving tabindex)
     #brLadder    depth ladder: double ratio vs finder depth N_hm/n_min at 128^3 and 256^3 (SVG, slider + sweep)
     #brProfile   common-aperture profile: share of the whole-group mean ln(excl/incl) inside R / r200m (SVG)
   Data: assets/bigrun_v52.json (site/tools/make_bigrun_json.py; rerun after each seed).
   Revised after the Gemini panel (gemini_bigrun p2_numbers / p3_site). */
(function () {
  'use strict';
  var RM = window.matchMedia ? matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  var coarse = window.matchMedia && matchMedia('(pointer: coarse) and (hover: none)').matches;
  var $ = function (id) { return document.getElementById(id); };
  var NS = 'http://www.w3.org/2000/svg';
  var fmt = function (x, d) { return x == null || !isFinite(x) ? '–' : x.toFixed(d == null ? 3 : d); };
  var int = function (x) { return Math.round(x).toLocaleString('en-US'); };
  var ex = function (lr) { return lr == null ? null : Math.exp(lr); };
  var key = function (o) { return o ? o.seed + ':' + o.i : ''; };
  // fixed plate colours (plates are dark in both page themes)
  var SEEDCOL = { 42: '#6EB2FF', 44: '#4FD1B8', 45: '#D8F05A', 43: '#B9A2FF', 46: '#FF7FB0' };
  var INK = '#F1F4FA', INK2 = '#B4BFD4', INK3 = '#8391AC', GRID = 'rgba(180,191,212,.13)', WDM = '#FF9E44', CDM = '#6EB2FF', SEL = '#FFD36E';
  var MONO = 'IBM Plex Mono, monospace';
  var FAIL = 'Could not load the data. Serve the site over HTTP (python -m http.server) rather than opening the file directly.';

  var host = $('bigrun');
  if (!host) return;

  var S = { data: null, model: 'wdm3000', seedsOn: {}, sel: null, hover: null, halos: [], full: false,
            profSeen: false, forestSeen: false, forestAnimated: false };

  function el(tag, attrs, parent, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) {
      if (attrs[k] == null) continue;
      if (tag === 'text' && (k === 'fill' || k === 'font-size' || k === 'font-weight' || k === 'font-family')) e.style.setProperty(k, k === 'font-size' ? attrs[k] + 'px' : attrs[k]);
      else e.setAttribute(k, attrs[k]);
    }
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, s, o) {
    o = o || {};
    return el('text', { x: x, y: y, 'text-anchor': o.anchor || 'start', fill: o.fill || INK3, 'font-size': o.size || 11,
      'font-weight': o.weight, 'font-family': o.sans ? null : MONO, class: o.cls }, parent, s);
  }
  var SUP = { '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹', '-': '⁻' };
  function sci(x) { var e = Math.floor(Math.log10(x)); return (x / Math.pow(10, e)).toFixed(2) + '×10' + String(e).split('').map(function (c) { return SUP[c]; }).join(''); }
  // diverging colour for ln ratio: blue (CDM keeps more) - white (equal) - orange/pink (WDM keeps more)
  function divRGB(lr) {
    var t = Math.max(-1, Math.min(1, lr / 0.15)), r, g, b;
    if (t >= 0) { r = 1; g = 0.95 - 0.45 * t; b = 0.9 - 0.62 * t; if (t > 0.7) { b += (t - 0.7) * 0.9; g -= (t - 0.7) * 0.4; } }
    else { t = -t; r = 1 - 0.57 * t; g = 0.95 - 0.25 * t; b = 1; }
    return [Math.round(255 * r), Math.round(255 * g), Math.round(255 * Math.min(1, b))];
  }
  function divCol(lr, a) { if (lr == null) return 'rgba(160,170,190,' + (a == null ? 1 : a) + ')'; var c = divRGB(lr); return 'rgba(' + c.join(',') + ',' + (a == null ? 1 : a) + ')'; }
  // "nice" tick step: the smallest candidate whose pixel spacing is at least minPx
  function niceStep(span, px, minPx, cands) {
    for (var i = 0; i < cands.length; i++) if (cands[i] / span * px >= minPx) return cands[i];
    return cands[cands.length - 1];
  }

  // ------------------------------------------------------------------ orbit view
  function View(o) {
    var cv = o.canvas, box = o.host, ctx = cv.getContext('2d', { alpha: false });
    var v = { yaw: 0.65, pitch: 0.38, dist: 2.9, w: 0, h: 0, dpr: 1, f: 1, cx: 0, cy: 0, ctx: ctx, visible: false,
              spin: false, active: !coarse };
    var pts = new Map(), drag = null, pinch = null, raf = 0, last = 0, moved = 0;
    function resize() {
      var dpr = coarse ? 1 : Math.min(window.devicePixelRatio || 1, 2);
      var w = Math.max(2, Math.round(cv.clientWidth * dpr)), h = Math.max(2, Math.round(cv.clientHeight * dpr));
      if (w !== v.w || h !== v.h) { cv.width = w; cv.height = h; v.w = w; v.h = h; v.dpr = dpr; }
      v.cx = w / 2; v.cy = h / 2; v.f = 0.42 * Math.min(w, h) * 2.9;
    }
    v.project = function (x, y, z, out) {
      z = -z;
      var c = Math.cos(v.yaw), s = Math.sin(v.yaw), cp = Math.cos(v.pitch), sp = Math.sin(v.pitch);
      var x1 = c * x + s * z, z1 = -s * x + c * z;
      var y2 = cp * y + sp * z1, z2 = -sp * y + cp * z1 + v.dist;
      if (z2 < 0.05) return false;
      out[0] = v.cx + v.f * x1 / z2; out[1] = v.cy - v.f * y2 / z2; out[2] = z2;
      return true;
    };
    v.request = function () { if (!raf && v.visible) raf = requestAnimationFrame(frame); };
    function frame(t) {
      raf = 0;
      if (document.hidden) { last = 0; return; }
      var dt = last ? Math.min(0.05, (t - last) / 1000) : 0; last = t;
      if (v.spin && !drag && !pinch) v.yaw += dt * 0.12;
      v.time = t / 1000;
      o.draw(v);
      if (v.visible && v.spin) raf = requestAnimationFrame(frame); else last = 0;     // idle: no loop
    }
    v.zoom = function (k) { v.dist = Math.max(1.3, Math.min(7, v.dist * k)); v.request(); };
    cv.addEventListener('pointerdown', function (e) {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      if (pts.size === 0) moved = 0;                 // a second finger mid-drag does not reset the click guard
      if (!v.active) return;
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      try { cv.setPointerCapture(e.pointerId); } catch (_) {}
      if (pts.size === 2) {
        var a = Array.from(pts.values());
        pinch = { d: Math.max(1, Math.hypot(a[0].x - a[1].x, a[0].y - a[1].y)), dist: v.dist }; drag = null;
        moved = 99; box.classList.remove('dragging');        // a pinch never ends in a pick
      } else if (pts.size === 1) { drag = { x: e.clientX, y: e.clientY, id: e.pointerId }; box.classList.add('dragging'); }
    });
    cv.addEventListener('pointermove', function (e) {
      if (!pts.has(e.pointerId)) { if (o.hover && e.pointerType !== 'touch') o.hover(e); return; }
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinch && pts.size >= 2) {
        var a = Array.from(pts.values()), d = Math.hypot(a[0].x - a[1].x, a[0].y - a[1].y);
        if (d > 0) { v.dist = Math.max(1.3, Math.min(7, pinch.dist * pinch.d / d)); v.request(); }
        return;
      }
      if (!drag || e.pointerId !== drag.id) return;
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      moved += Math.abs(dx) + Math.abs(dy);
      drag.x = e.clientX; drag.y = e.clientY;
      v.yaw -= dx * 0.008; v.pitch = Math.max(-1.45, Math.min(1.45, v.pitch + dy * 0.008));
      v.request();
    });
    function up(e) {
      pts.delete(e.pointerId);
      if (pts.size < 2) pinch = null;
      if (drag && e.pointerId === drag.id) { drag = null; box.classList.remove('dragging'); }
      if (pts.size === 1 && !drag) {                 // lifting one finger of a pinch hands orbiting to the other
        var k = pts.keys().next().value, p = pts.get(k);
        drag = { x: p.x, y: p.y, id: k }; box.classList.add('dragging');
      }
    }
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach(function (t) { cv.addEventListener(t, up); });
    cv.addEventListener('pointerleave', function () { if (o.leave) o.leave(); });
    cv.addEventListener('click', function (e) {
      try { cv.focus({ preventScroll: true }); } catch (_) { cv.focus(); }
      if (moved < 6 && o.pick) o.pick(e);
    });
    cv.addEventListener('wheel', function (e) {
      if (document.activeElement !== cv) return;
      if (Math.abs(e.deltaY) < Math.abs(e.deltaX)) return;
      e.preventDefault(); v.zoom(Math.exp(Math.max(-0.3, Math.min(0.3, e.deltaY * (e.deltaMode ? 0.05 : 0.0015)))));
    }, { passive: false });
    cv.addEventListener('keydown', function (e) {
      var k = e.key, used = true;
      if (k === 'ArrowLeft') v.yaw += 0.12; else if (k === 'ArrowRight') v.yaw -= 0.12;
      else if (k === 'ArrowUp') v.pitch = Math.max(-1.45, v.pitch - 0.1); else if (k === 'ArrowDown') v.pitch = Math.min(1.45, v.pitch + 0.1);
      else if (k === '+' || k === '=') v.zoom(1 / 1.15); else if (k === '-' || k === '_') v.zoom(1.15);
      else if (k === 'r' || k === 'R' || k === '0') { v.yaw = 0.65; v.pitch = 0.38; v.dist = 2.9; }
      else if ((k === 'n' || k === 'N' || k === 'p' || k === 'P') && o.step) o.step(k === 'n' || k === 'N' ? 1 : -1);
      else if (k === 'Escape' && o.clear) o.clear();
      else used = false;
      if (used) { e.preventDefault(); v.request(); }
    });
    if (o.zin) o.zin.addEventListener('click', function () { v.zoom(1 / 1.2); });
    if (o.zout) o.zout.addEventListener('click', function () { v.zoom(1.2); });
    if (o.spin) {
      if (RM.matches) o.spin.checked = false;
      v.spin = o.spin.checked;
      o.spin.addEventListener('change', function () { v.spin = o.spin.checked; v.request(); });
      var rmChange = function () { if (RM.matches) { o.spin.checked = false; v.spin = false; v.request(); } };
      if (RM.addEventListener) RM.addEventListener('change', rmChange); else if (RM.addListener) RM.addListener(rmChange);
    }
    if (o.gate && coarse) {
      o.gate.hidden = false;
      var btn = o.gate.querySelector('button');
      btn.addEventListener('click', function () {
        v.active = !v.active; box.classList.toggle('active', v.active);
        btn.textContent = v.active ? 'Done · back to scrolling' : 'Tap to explore in 3D';
        btn.setAttribute('aria-pressed', String(v.active));
      });
    }
    if ('ResizeObserver' in window) new ResizeObserver(function () { resize(); v.request(); }).observe(cv);
    else window.addEventListener('resize', function () { resize(); v.request(); });
    resize();
    // two observers: the data loads once the whole section (o.loadOn) is near the viewport; the canvas only
    // renders while the box itself is on screen
    v.observe = function (load) {
      if (!('IntersectionObserver' in window)) { v.visible = true; load(); return; }
      var loaded = false;
      new IntersectionObserver(function (es) {
        es.forEach(function (en) { if (en.isIntersecting && !loaded) { loaded = true; load(); } });
      }, { rootMargin: '400px' }).observe(o.loadOn || box);
      new IntersectionObserver(function (es) {
        es.forEach(function (en) { v.visible = en.isIntersecting; if (v.visible) { resize(); v.request(); } });
      }, { rootMargin: '200px' }).observe(box);
    };
    document.addEventListener('visibilitychange', function () { if (!document.hidden) v.request(); });
    return v;
  }

  // ------------------------------------------------------------------ data helpers
  function M() { return S.data.models[S.model]; }
  function runnable(m) { return S.data.order.filter(function (sd) { var b = m.seeds[String(sd)]; return !b || b.status !== 'not run'; }); }
  function seedStatus(s) {
    var b = M().seeds[String(s)];
    if (b && (b.status === 'done' || b.status === 'not run')) return b.status;
    var st = S.data.status || {};
    if (st.stopped) return 'paused';
    if (st.pipeline_done) return 'pending';
    if (st.active) return st.active.seed === s ? 'running' : 'pending';
    // fallback: the pipeline finishes a seed in every model before the next, so the running seed is the first
    // in pipeline order that some model has not finished
    var order = S.data.order, models = Object.keys(S.data.models);
    for (var i = 0; i < order.length; i++) {
      var open = models.some(function (mk) { var bb = S.data.models[mk].seeds[String(order[i])]; return !bb || (bb.status !== 'done' && bb.status !== 'not run'); });
      if (open) return order[i] === s ? 'running' : 'pending';
    }
    return 'pending';
  }
  function collect() {
    var out = [];
    proj = []; S.hover = null;
    if (!S.data) { S.halos = out; return out; }
    S.data.order.forEach(function (s) {
      var b = M().seeds[String(s)];
      if (!b || b.status !== 'done' || !S.seedsOn[s]) return;
      b.halos.forEach(function (h, i) { if (h.lr != null) out.push({ seed: s, i: i, h: h, mp: b.mp }); });
    });
    S.halos = out;
    if (S.sel) S.sel = out.find(function (o) { return o.seed === S.sel.seed && o.i === S.sel.i; }) || null;
    return out;
  }
  function byKey(k) { return S.halos.find(function (o) { return key(o) === k; }) || null; }

  // ------------------------------------------------------------------ 3D box
  var V, P = [0, 0, 0], proj = [];
  function drawBox(v) {
    var ctx = v.ctx, w = v.w, h = v.h, h0 = v.h, L = S.data ? S.data.box : 20, dpr = v.dpr;
    ctx.globalCompositeOperation = 'source-over';
    var bg = ctx.createRadialGradient(w * 0.5, h * 0.45, 0, w * 0.5, h * 0.5, Math.max(w, h) * 0.75);
    bg.addColorStop(0, '#0B1222'); bg.addColorStop(1, '#04060B');
    ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
    // cube edges, faded with depth relative to the camera distance (stays readable at any zoom)
    var c = [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]];
    var E = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
    var q = c.map(function (p) { var o = [0, 0, 0]; v.project(p[0] * 0.5, p[1] * 0.5, p[2] * 0.5, o); return o; });
    ctx.lineWidth = 1 * dpr;
    E.forEach(function (e) {
      var a = q[e[0]], b = q[e[1]], z = (a[2] + b[2]) / 2;
      ctx.strokeStyle = 'rgba(140,170,220,' + Math.max(0.08, Math.min(0.46, 0.26 - 0.22 * (z - v.dist))).toFixed(3) + ')';
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    });
    // scale label on the bottom edge that is lowest on screen (never across the halo cloud)
    var bottom = [[0, 1], [4, 5], [0, 4], [1, 5]].reduce(function (best, e) {
      var my = (q[e[0]][1] + q[e[1]][1]) / 2; return !best || my > best.my ? { e: e, my: my } : best;
    }, null).e;
    ctx.fillStyle = 'rgba(214,222,238,.78)'; ctx.font = '500 ' + (11 * dpr) + 'px "IBM Plex Mono", monospace';
    var mx = (q[bottom[0]][0] + q[bottom[1]][0]) / 2, my = (q[bottom[0]][1] + q[bottom[1]][1]) / 2;
    ctx.textAlign = 'center'; ctx.fillText(L + ' h⁻¹Mpc', Math.max(50 * dpr, Math.min(w - 50 * dpr, mx)), Math.min(h - 6 * dpr, my + 18 * dpr)); ctx.textAlign = 'left';
    if (!S.data) return;
    // halos, sorted back to front, additive glow (dimmed when there are many, so dense regions do not saturate)
    proj = [];
    S.halos.forEach(function (o) {
      var p = o.h.pos;
      if (!v.project(p[0] / L - 0.5, p[2] / L - 0.5, -(p[1] / L - 0.5), P)) return;
      proj.push({ o: o, x: P[0], y: P[1], z: P[2] });
    });
    proj.sort(function (a, b) { return b.z - a.z; });
    var t = v.time || 0, tw = !RM.matches && v.spin, kA = Math.max(0.35, Math.min(1, Math.sqrt(80 / Math.max(1, proj.length))));
    ctx.globalCompositeOperation = 'lighter';
    proj.forEach(function (p, k) {
      var o = p.o, h = o.h, r0 = Math.cbrt(Math.sqrt(h.fc * h.fw) / 60000) * 9 * Math.min(w, h0) / 560 * (2.9 / p.z);
      var pulse = tw ? 1 + 0.08 * Math.sin(t * 2.1 + k * 1.7) : 1;
      var r = r0 * 3.2 * pulse, hi = (o === S.sel || o === S.hover), a = hi ? 1 : kA;
      var g = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, r);
      g.addColorStop(0, divCol(h.lr, (hi ? 0.95 : 0.8) * a)); g.addColorStop(0.22, divCol(h.lr, (hi ? 0.55 : 0.35) * a)); g.addColorStop(1, divCol(h.lr, 0));
      ctx.fillStyle = g; ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 6.2832); ctx.fill();
      ctx.fillStyle = 'rgba(255,255,255,' + (0.85 * a).toFixed(3) + ')'; ctx.beginPath(); ctx.arc(p.x, p.y, Math.max(1.2 * dpr, r0 * 0.38), 0, 6.2832); ctx.fill();
      p.r = Math.max(8 * dpr, r0 * 1.4);
    });
    ctx.globalCompositeOperation = 'source-over';
    // hover ring (dashed) and selection ring + seed tag (flipped to the left near the right edge)
    [S.hover, S.sel].forEach(function (o, j) {
      if (!o) return;
      var p = proj.find(function (q) { return q.o === o; }); if (!p) return;
      ctx.strokeStyle = j ? '#FFFFFF' : 'rgba(255,255,255,.6)'; ctx.lineWidth = (j ? 2 : 1.2) * dpr;
      ctx.setLineDash(j ? [] : [3 * dpr, 3 * dpr]);
      ctx.beginPath(); ctx.arc(p.x, p.y, p.r + 4 * dpr, 0, 6.2832); ctx.stroke(); ctx.setLineDash([]);
      if (j) {
        var right = p.x > w * 0.72;
        ctx.fillStyle = SEEDCOL[o.seed] || INK; ctx.font = '500 ' + (11 * dpr) + 'px "IBM Plex Mono", monospace';
        ctx.textAlign = right ? 'right' : 'left';
        ctx.fillText('seed ' + o.seed + ' · #' + (o.i + 1), right ? p.x - p.r - 8 * dpr : p.x + p.r + 8 * dpr, p.y - 6 * dpr);
        ctx.textAlign = 'left';
      }
    });
  }
  function nearest(e) {
    var cv = $('brCanvas'), r = cv.getBoundingClientRect();
    if (!r.width || !r.height) return null;
    var x = (e.clientX - r.left) * V.w / r.width, y = (e.clientY - r.top) * V.h / r.height;
    var pad = (e.pointerType === 'touch' ? 22 : 14) * V.dpr, best = null, bd = 1e9;
    for (var i = proj.length - 1; i >= 0; i--) {             // front-most halo whose core is under the pointer
      var p = proj[i]; if (Math.hypot(p.x - x, p.y - y) < p.r) return p.o;
    }
    for (var j = 0; j < proj.length; j++) {                    // else the nearest one within the touch pad
      var pj = proj[j], d = Math.hypot(pj.x - x, pj.y - y);
      if (d < Math.max(pj.r, pad) && d < bd) { bd = d; best = pj.o; }
    }
    return best;
  }

  // ------------------------------------------------------------------ readout card
  function spotlights() {
    var hs = S.halos; if (!hs.length) return [];
    var both = hs.filter(function (o) { return o.h.lr128 != null; });
    var out = [['Most massive', hs.slice().sort(function (a, b) { return b.h.fc - a.h.fc; })[0]],
               ['Strongest bias', hs.slice().sort(function (a, b) { return b.h.lr - a.h.lr; })[0]]];
    if (both.length) out.push(['Biggest rise, 128³ → 256³', both.slice().sort(function (a, b) { return (b.h.lr - b.h.lr128) - (a.h.lr - a.h.lr128); })[0]]);
    var cold = hs.filter(function (o) { return o.h.lr < 0; });
    if (cold.length) out.push(['A cold-wins halo (blue)', cold.sort(function (a, b) { return a.h.lr - b.h.lr; })[0]]);
    return out;
  }
  function card() {
    var o = S.sel, c = $('brCard');
    if (!o) {
      var hs = S.halos, m = S.data ? M() : null;
      if (!hs.length) {
        c.innerHTML = '<p class="brc-empty">' + (m && m.done.length ? 'No seed is shown. Switch a seed on below the box.' :
          'This model’s first 256³ seed is still running; its haloes appear here when it finishes.') + '</p>';
        return;
      }
      var warm = hs.filter(function (q) { return q.h.lr > 0; }).length;
      c.innerHTML = '<p class="brc-empty"><b>' + hs.length + ' haloes</b> from seed' + (new Set(hs.map(function (q) { return q.seed; })).size > 1 ? 's ' : ' ') +
        Array.from(new Set(hs.map(function (q) { return q.seed; }))).join(', ') + '. ' + warm + ' of them (' + Math.round(100 * warm / hs.length) +
        '%) glow warm: their warm twin keeps a larger share of its own mass.</p>' +
        '<p class="brc-empty" style="margin-top:.5rem">Hover or tap a halo, or press <kbd>N</kbd> in the box to step through them. Or start with:</p>' +
        '<div class="brc-chips" id="brChips"></div>';
      var chips = $('brChips');
      spotlights().forEach(function (sp) {
        var b = document.createElement('button'); b.type = 'button'; b.className = 'brc-chip'; b.textContent = sp[0];
        b.addEventListener('click', function () { select(sp[1], 'chip'); });
        chips.appendChild(b);
      });
      return;
    }
    var h = o.h, mp = o.mp, r256 = ex(h.lr), r128 = ex(h.lr128);
    var html = '<div class="brc-head"><span class="brc-seed" style="--c:' + (SEEDCOL[o.seed] || INK) + '">seed ' + o.seed + '</span>' +
      '<span class="brc-id">halo ' + (o.i + 1) + ' of ' + M().seeds[String(o.seed)].halos.length + '</span>' +
      '<button type="button" class="brc-clear" id="brClear" aria-label="Clear the selection">Clear ×</button></div>' +
      '<dl class="brc-dl">' +
      '<dt><span class="cdm">CDM</span> FoF mass</dt><dd>' + int(h.fc) + ' particles<span class="brc-m">' + sci(h.fc * mp) + ' h⁻¹M☉</span></dd>' +
      '<dt><span class="wdm">WDM</span> FoF mass</dt><dd>' + int(h.fw) + ' particles<span class="brc-m">' + sci(h.fw * mp) + ' h⁻¹M☉</span></dd>' +
      '<dt>Double ratio at 256³</dt><dd><b style="color:' + divCol(h.lr) + '">' + fmt(r256) + '</b></dd>' +
      '<dt>Same halo at 128³</dt><dd>' + (r128 == null ? '<span class="brc-na">no matched 128³ CDM–WDM pair</span>' : '<b>' + fmt(r128) + '</b>' +
        ' <span class="brc-d">(' + (r256 >= r128 ? '+' : '−') + fmt(Math.abs(r256 - r128)) + ')</span>') + '</dd></dl>';
    c.innerHTML = html + '<p class="ctl-label" style="margin:.6rem 0 .2rem">Excl/incl ratio inside R (R in r<sub>200m</sub>)</p><div id="brSpark"></div>';
    $('brClear').addEventListener('click', function () { select(null, 'clear'); try { $('brCanvas').focus({ preventScroll: true }); } catch (_) {} });
    spark($('brSpark'), h.ap);
  }
  function spark(box, ap) {
    var W = Math.max(220, Math.min(520, box.clientWidth || 260)), H = 82, xs = [0.5, 1, 1.5, 2, 2.6], lab = ['0.5', '1', '1.5', '2', 'all'];   // 1:1 pixels, so text never scales up
    var v = ap.filter(function (a) { return a != null; }).map(Math.exp);
    var s = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img',
      'aria-label': 'Excl/incl ratio inside 0.5, 1, 1.5 and 2 r200m and over the whole group: ' + ap.map(function (a) { return a == null ? 'none' : fmt(Math.exp(a)); }).join(', ') }, box);
    if (!v.length) { txt(s, W / 2, H / 2, 'no aperture data', { anchor: 'middle' }); return; }
    var lo = Math.min(1, Math.min.apply(null, v)), hi = Math.max(1, Math.max.apply(null, v)); if (hi - lo < 0.02) hi = lo + 0.02;
    var X = function (x) { return 34 + (x - 0.5) / 2.1 * (W - 52); }, Y = function (y) { return H - 20 - (y - lo) / (hi - lo) * (H - 36); };
    el('line', { x1: 32, x2: W - 6, y1: Y(1), y2: Y(1), stroke: 'rgba(180,191,212,.35)', 'stroke-dasharray': '3 3' }, s);
    txt(s, 28, Y(1) + 4, '1.00', { anchor: 'end', size: 9.5 });
    var d = '';
    ap.forEach(function (a, i) { if (a != null) d += (d ? 'L' : 'M') + X(xs[i]).toFixed(1) + ' ' + Y(Math.exp(a)).toFixed(1); });
    el('path', { d: d, fill: 'none', stroke: WDM, 'stroke-width': 2, 'stroke-linejoin': 'round' }, s);
    ap.forEach(function (a, i) {
      txt(s, X(xs[i]), H - 4, lab[i], { anchor: 'middle', size: 10 });
      if (a == null) return;
      el('circle', { cx: X(xs[i]), cy: Y(Math.exp(a)), r: 3, fill: '#05070C', stroke: WDM, 'stroke-width': 1.6 }, s);
    });
    var lastI = -1; ap.forEach(function (a, i) { if (a != null) lastI = i; });
    if (lastI >= 0) txt(s, X(xs[lastI]) - 6, Math.max(10, Y(Math.exp(ap[lastI])) - 7), fmt(Math.exp(ap[lastI]), 3), { anchor: 'end', fill: INK2, size: 10 });
  }

  // ------------------------------------------------------------------ slope chart
  function slope(focusKey) {
    var box = $('brSlope'); box.textContent = '';
    var W = Math.max(300, box.clientWidth || 560), H = W < 480 ? 360 : 410, narrow = W < 480;
    var hs = S.halos, both = hs.filter(function (o) { return o.h.lr128 != null; });
    var m128 = both.length ? Math.exp(both.reduce(function (a, o) { return a + o.h.lr128; }, 0) / both.length) : null;
    var m256 = both.length ? Math.exp(both.reduce(function (a, o) { return a + o.h.lr; }, 0) / both.length) : null;
    var rose = both.filter(function (o) { return o.h.lr > o.h.lr128; }).length;
    var s = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'group', 'aria-labelledby': 'br-slope-h',
      'aria-describedby': 'brSlopeSum' }, box);
    var sum = $('brSlopeSum');
    if (!hs.length) { txt(s, W / 2, H / 2, 'No finished seed is shown', { anchor: 'middle', sans: true, size: 13 }); if (sum) sum.textContent = ''; return; }
    if (sum) sum.textContent = both.length ? (both.length + ' haloes found at both resolutions; geometric mean double ratio ' + fmt(m128) + ' at 128³ and ' +
      fmt(m256) + ' at 256³; ' + rose + ' of ' + both.length + ' rose. Use the arrow keys to move between haloes, Enter to select, Escape to clear.') : '';
    // y range: the core 2-98% of values (one extreme halo cannot squash the rest), or the full range
    var vals = []; hs.forEach(function (o) { vals.push(o.h.lr); if (o.h.lr128 != null) vals.push(o.h.lr128); });
    vals.sort(function (a, b) { return a - b; });
    var q = function (f) { return vals[Math.min(vals.length - 1, Math.max(0, Math.round(f * (vals.length - 1))))]; };
    var flo = vals[0], fhi = vals[vals.length - 1];
    var lo = S.full ? flo : q(0.02), hi = S.full ? fhi : q(0.98);
    if (m128) { lo = Math.min(lo, Math.log(m128)); hi = Math.max(hi, Math.log(m128)); }
    if (m256) { lo = Math.min(lo, Math.log(m256)); hi = Math.max(hi, Math.log(m256)); }
    lo = Math.min(lo, -0.01); var pad = (hi - lo) * 0.06; lo -= pad; hi += pad;
    var clipped = flo < lo || fhi > hi;
    var top = 46, bot = H - 34, x0 = Math.max(56, W * 0.2), x1 = W - Math.max(44, W * 0.2);
    var Y = function (lr) { return top + (hi - Math.max(lo, Math.min(hi, lr))) / (hi - lo) * (bot - top); };
    // ticks at "nice" ratio values on the log axis
    var rlo = Math.exp(lo), rhi = Math.exp(hi), step = 1;
    // the smallest nice step whose spacing at the top of the range (where log ticks are closest) is >= 24 px
    var cands = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1];
    for (var ci = 0; ci < cands.length; ci++) { step = cands[ci]; if (Math.log((rhi + step) / rhi) / (hi - lo) * (bot - top) >= 24) break; }
    for (var ri = Math.ceil(rlo / step - 1e-9); ri * step <= rhi + 1e-9; ri++) {
      var r = ri * step; if (r <= 0) continue;
      var lr = Math.log(r), one = Math.abs(r - 1) < 1e-9, yy = Y(lr);
      el('line', { x1: x0 - 10, x2: x1 + 10, y1: yy, y2: yy, stroke: one ? 'rgba(180,191,212,.38)' : GRID, 'stroke-dasharray': one ? '4 4' : null }, s);
      txt(s, x0 - 16, yy + 4, r.toFixed(step < 0.1 ? 2 : (step < 1 ? 1 : 0)), { anchor: 'end', fill: one ? INK2 : INK3 });
    }
    // header band: the two pooled means over the haloes shown, and the count
    if (both.length) {
      txt(s, narrow ? 10 : x0, 18, (narrow ? '128³ ' : '128³ mean ') + fmt(m128), { anchor: narrow ? 'start' : 'middle', fill: INK, size: 12, weight: 600 });
      txt(s, narrow ? W - 10 : x1, 18, (narrow ? '256³ ' : '256³ mean ') + fmt(m256), { anchor: narrow ? 'end' : 'middle', fill: INK, size: 12, weight: 600 });
      txt(s, (x0 + x1) / 2, 34, rose + ' of ' + both.length + ' rose', { anchor: 'middle', fill: INK3, size: 11 });
    }
    txt(s, x0, H - 10, '128³', { anchor: 'middle', fill: INK2, size: 13, weight: 600, sans: true });
    txt(s, x1, H - 10, narrow ? '256³' : '256³ · 8× more particles', { anchor: 'middle', fill: INK2, size: 13, weight: 600, sans: true });
    el('line', { x1: x0, x2: x0, y1: top - 6, y2: bot + 4, stroke: 'rgba(180,191,212,.3)' }, s);
    el('line', { x1: x1, x2: x1, y1: top - 6, y2: bot + 4, stroke: 'rgba(180,191,212,.3)' }, s);
    var g = el('g', {}, s), topG = el('g', {}, s);
    // keyboard order: by 256^3 ratio, low to high (ArrowUp = higher)
    var order = hs.slice().sort(function (a, b) { return a.h.lr - b.h.lr; });
    var tabKey = key(S.sel) || focusKey || key(order[order.length - 1]);
    var mark = function (x, yv, lr, c) {                       // clipped endpoint: a small chevron at the edge
      if (lr <= hi && lr >= lo) return;
      var up = lr > hi;
      el('path', { d: 'M' + (x - 5) + ' ' + (yv + (up ? 4 : -4)) + 'L' + x + ' ' + (yv + (up ? -3 : 3)) + 'L' + (x + 5) + ' ' + (yv + (up ? 4 : -4)), fill: 'none', stroke: c, 'stroke-width': 1.6 }, s);
    };
    hs.forEach(function (o) {
      var h = o.h, sel = o === S.sel, hov = o === S.hover, c = sel ? SEL : (SEEDCOL[o.seed] || INK), k = key(o);
      var a = el('g', { class: 'br-sl' + (hov ? ' is-hover' : ''), tabindex: k === tabKey ? 0 : -1, role: 'button', 'data-key': k,
        'aria-pressed': String(sel),
        'aria-label': 'Seed ' + o.seed + ' halo ' + (o.i + 1) + ': 256³ ' + fmt(ex(h.lr)) + (h.lr128 == null ? ', no matched 128³ pair' : ', 128³ ' + fmt(ex(h.lr128))) }, g);
      var dim = S.sel && !sel;
      if (h.lr128 != null) {
        el('line', { class: 'br-sl-line', x1: x0, y1: Y(h.lr128), x2: x1, y2: Y(h.lr), stroke: c, 'stroke-width': sel ? 3 : 1.4, 'stroke-opacity': sel ? 1 : (dim ? 0.3 : 0.6) }, a);
        el('circle', { cx: x0, cy: Y(h.lr128), r: sel ? 5 : 3.2, fill: c, 'fill-opacity': dim ? 0.45 : 1 }, a);
        // hit target: the segment itself, not its bounding box
        el('line', { x1: x0, y1: Y(h.lr128), x2: x1, y2: Y(h.lr), stroke: 'transparent', 'stroke-width': 12, 'pointer-events': 'stroke' }, a);
        el('circle', { cx: x0, cy: Y(h.lr128), r: 9, fill: 'transparent' }, a);
      }
      el('circle', { cx: x1, cy: Y(h.lr), r: sel ? 5.5 : 3.6, fill: h.lr128 == null ? '#05070C' : c, stroke: c, 'stroke-width': 1.6, 'fill-opacity': dim ? 0.45 : 1, 'stroke-opacity': dim ? 0.5 : 1 }, a);
      el('circle', { cx: x1, cy: Y(h.lr), r: 9, fill: 'transparent' }, a);
      mark(x1, Y(h.lr), h.lr, c); if (h.lr128 != null) mark(x0, Y(h.lr128), h.lr128, c);
      a.addEventListener('mouseenter', function () { setHover(o, 'slope'); });
      a.addEventListener('mouseleave', function () { setHover(null, 'slope'); });
      a.addEventListener('focus', function () { setHover(o, 'slope'); });
      a.addEventListener('blur', function () { setHover(null, 'slope'); });
      a.addEventListener('click', function () { select(o, 'slope'); });
      a.addEventListener('keydown', function (e) {
        var i = order.indexOf(o), n = order.length, to = null;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(o, 'slope'); return; }
        if (e.key === 'Escape') { e.preventDefault(); select(null, 'slope', k); return; }
        if (e.key === 'ArrowUp' || e.key === 'ArrowRight') to = order[Math.min(n - 1, i + 1)];
        else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') to = order[Math.max(0, i - 1)];
        else if (e.key === 'Home') to = order[0]; else if (e.key === 'End') to = order[n - 1];
        if (!to) return;
        e.preventDefault();
        var cur = box.querySelector('[data-key="' + k + '"]'), nx = box.querySelector('[data-key="' + key(to) + '"]');
        if (cur) cur.setAttribute('tabindex', '-1');
        if (nx) { nx.setAttribute('tabindex', '0'); nx.focus({ preventScroll: true }); }
      });
      if (sel || hov) topG.appendChild(a);
    });
    // pooled same-halo geometric means over the haloes shown (matches the toggles)
    if (both.length) {
      el('line', { x1: x0, y1: Y(Math.log(m128)), x2: x1, y2: Y(Math.log(m256)), stroke: '#FFFFFF', 'stroke-width': 3.2, 'stroke-linecap': 'round', 'pointer-events': 'none' }, s);
      el('circle', { cx: x0, cy: Y(Math.log(m128)), r: 4.5, fill: '#FFFFFF', 'pointer-events': 'none' }, s);
      el('circle', { cx: x1, cy: Y(Math.log(m256)), r: 4.5, fill: '#FFFFFF', 'pointer-events': 'none' }, s);
    }
    var tg = $('brFull');
    if (tg) { tg.hidden = !clipped && !S.full; tg.setAttribute('aria-pressed', String(S.full)); tg.textContent = S.full ? 'Core range' : 'Full range'; }
    if (focusKey) { var f = box.querySelector('[data-key="' + focusKey + '"]'); if (f) { f.setAttribute('tabindex', '0'); f.focus({ preventScroll: true }); } }
  }
  // hover sync between the box and the slope chart, without rebuilding the chart
  function setHover(o, src) {
    if (S.hover === o) return;
    S.hover = o; V.request();
    var box = $('brSlope');
    Array.prototype.forEach.call(box.querySelectorAll('.br-sl.is-hover'), function (x) { x.classList.remove('is-hover'); });
    if (o) { var e = box.querySelector('[data-key="' + key(o) + '"]'); if (e) { e.classList.add('is-hover'); if (src === 'box' && e.parentNode) e.parentNode.appendChild(e); } }
  }

  // ------------------------------------------------------------------ aperture profile
  function shares(list) {      // mean ln at each radius / mean ln whole, over haloes finite at all five points
    var sum = [0, 0, 0, 0, 0], n = 0;
    list.forEach(function (o) {
      var ap = o.h ? o.h.ap : o.ap;
      if (ap.some(function (a) { return a == null; })) return;
      ap.forEach(function (a, i) { sum[i] += a; }); n++;
    });
    if (!n || !sum[4]) return null;
    return { n: n, share: sum.map(function (v) { return v / sum[4]; }), mean: sum.map(function (v) { return Math.exp(v / n); }) };
  }
  function profile(animate) {
    var box = $('brProfile'); box.textContent = '';
    var W = Math.max(300, box.clientWidth || 560), H = 310, narrow = W < 480;
    var ref = (S.data.ref128 || {})[S.model], refAp = ref && ref.aperture;
    var pooled = shares(S.halos);
    var per = [];
    S.data.order.forEach(function (sd) {
      var b = M().seeds[String(sd)];
      if (!b || b.status !== 'done' || !S.seedsOn[sd]) return;
      var r = shares(b.halos.map(function (h) { return { ap: h.ap }; })); if (r) per.push([sd, r]);
    });
    var shown = per.map(function (p) { return p[0]; });
    var s = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Share of the whole-group mean ln(excl/incl) inside R, against R in units of r200m. ' +
      (pooled ? '256³ (seeds ' + shown.join(', ') + '): ' + pooled.share.slice(0, 4).map(function (v) { return Math.round(v * 100) + '%'; }).join(', ') + ' at 0.5, 1, 1.5 and 2 r200m. ' : '') +
      (refAp ? '128³ five seeds: ' + refAp.share.slice(0, 4).map(function (v) { return Math.round(v * 100) + '%'; }).join(', ') + '.' : '') }, box);
    if (!pooled) { txt(s, W / 2, H / 2, 'No finished seed is shown', { anchor: 'middle', sans: true, size: 13 }); return; }
    var all = pooled.share.slice(); per.forEach(function (p) { all = all.concat(p[1].share); }); if (refAp) all = all.concat(refAp.share.filter(function (v) { return v != null; }));
    var vmin = Math.min(0, Math.min.apply(null, all)), vmax = Math.max(1.1, Math.max.apply(null, all) + 0.05);
    var xs = [0.5, 1, 1.5, 2], xF = W - 34, X = function (x) { return 58 + (x - 0.5) / 1.5 * (xF - 58 - 44); };
    var top = narrow ? 64 : 46, bot = H - 40, Y = function (v) { return top + (vmax - v) / (vmax - vmin) * (bot - top); };
    for (var t = Math.ceil(vmin * 4) / 4; t <= vmax + 1e-9; t += 0.25) {
      var one = Math.abs(t - 1) < 1e-9;
      el('line', { x1: 52, x2: xF + 12, y1: Y(t), y2: Y(t), stroke: one ? 'rgba(180,191,212,.35)' : GRID, 'stroke-dasharray': one ? '4 4' : null }, s);
      txt(s, 46, Y(t) + 4, Math.round(t * 100) + '%', { anchor: 'end' });
    }
    xs.forEach(function (x) { txt(s, X(x), H - 22, x + '', { anchor: 'middle' }); });
    txt(s, xF, H - 22, 'all', { anchor: 'middle' });
    txt(s, (X(0.5) + X(2)) / 2, H - 4, 'aperture radius R / r200m', { anchor: 'middle', fill: INK2, size: 12, sans: true });
    var line = function (sh, attrs) {
      var d = '';
      sh.forEach(function (v, i) { if (v != null) d += (d ? 'L' : 'M') + (i < 4 ? X(xs[i]) : xF).toFixed(1) + ' ' + Y(v).toFixed(1); });
      return el('path', Object.assign({ d: d, fill: 'none', 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, attrs), s);
    };
    if (refAp) line(refAp.share, { stroke: CDM, 'stroke-width': 2.4, 'stroke-dasharray': '6 5' });
    per.forEach(function (p) { line(p[1].share, { stroke: SEEDCOL[p[0]], 'stroke-width': 1.4, 'stroke-opacity': 0.55 }); });
    var path = line(pooled.share, { stroke: WDM, 'stroke-width': 3.2 });
    if (animate && !RM.matches && path.getTotalLength) {
      var L = path.getTotalLength(); path.style.strokeDasharray = L; path.style.strokeDashoffset = L;
      path.getBoundingClientRect(); path.style.transition = 'stroke-dashoffset 1.4s cubic-bezier(.22,1,.36,1)'; path.style.strokeDashoffset = 0;
    }
    pooled.share.forEach(function (v, i) {
      var cx = i < 4 ? X(xs[i]) : xF;
      el('circle', { cx: cx, cy: Y(v), r: 4, fill: '#05070C', stroke: WDM, 'stroke-width': 2 }, s);
      if (i < 4) txt(s, cx, Y(v) - 10, Math.round(v * 100) + '%', { anchor: 'middle', fill: INK });
    });
    // legend, top left (no floating labels on the curves)
    var lg = el('g', {}, s), lx = 58, ly = 16, item = function (dash, col, w, op, label) {
      el('line', { x1: lx, x2: lx + 22, y1: ly - 4, y2: ly - 4, stroke: col, 'stroke-width': w, 'stroke-dasharray': dash, 'stroke-opacity': op }, lg);
      var t = txt(lg, lx + 28, ly, label, { fill: col === WDM ? WDM : (col === CDM ? CDM : INK3), size: 11, sans: true });
      var wdt = (t.getComputedTextLength ? t.getComputedTextLength() : label.length * 6) + 46;
      if (narrow) { ly += 16; } else { lx += wdt; }
    };
    item(null, WDM, 3, 1, '256³, ' + (shown.length > 1 ? 'seeds ' + shown.join('+') + ' pooled' : 'seed ' + shown[0]));
    if (refAp) item('6 5', CDM, 2.4, 1, '128³, five seeds');
    if (per.length > 1) item(null, INK3, 1.4, 0.8, 'single seeds');
  }

  // ------------------------------------------------------------------ progress meter
  function meter(animate) {
    var m = M(), cu = m.cumulative, last = cu[cu.length - 1], order = S.data.order, run = runnable(m), st = S.data.status || {};
    var pips = $('brPips'); pips.textContent = '';
    order.forEach(function (sd) {
      var stt = seedStatus(sd), d = document.createElement('div');
      d.className = 'br-pip ' + stt.replace(' ', '-'); d.style.setProperty('--c', SEEDCOL[sd]); d.setAttribute('role', 'listitem');
      var label = stt === 'done' ? (m.seeds[String(sd)].n_pairs + ' pairs') : (stt === 'running' && st.active ? 'running · ' + st.active.step : stt);
      d.innerHTML = '<span class="br-pip-dot" aria-hidden="true"></span><span class="br-pip-s">seed ' + sd + '</span><span class="br-pip-st">' + label + '</span>';
      pips.appendChild(d);
    });
    $('brMhm').textContent = m.mhm;
    var nDone = m.done.length, nTot = run.length || 1;
    $('brSeedsN').textContent = nDone + ' / ' + nTot;
    $('brBar').style.setProperty('--p', (nDone / nTot * 100).toFixed(1) + '%');
    countTo($('brPairs'), last && last.field ? last.field.n : 0);
    var one = nDone === 1;
    $('brMeanLbl').textContent = one ? 'Mean double ratio (seed ' + m.done[0] + ')' : 'Pooled mean double ratio';
    $('brMean').textContent = last && last.field ? fmt(last.field.mean) : '–';
    $('brMeanCI').textContent = last && last.field ? '[' + fmt(last.field.mean_lo) + ', ' + fmt(last.field.mean_hi) + '] · 128³: ' + fmt(ref128('field', 'mean')) : '';
    var dp = last && last.depth15;
    $('brD15').textContent = dp ? fmt(dp.mean) : '–';
    $('brD15CI').textContent = dp ? '[' + fmt(dp.mean_lo) + ', ' + fmt(dp.mean_hi) + '] · 128³: ' + fmt(ref128('depth15', 'mean')) : 'after the first seed’s reruns';
    // live note under the chart
    var note = nDone === nTot ? 'Complete: all ' + nTot + ' seeds (' + m.done.join(', ') + ').' + (st.updated ? ' Finished ' + st.updated + '.' : '')
                              : nDone + ' of ' + nTot + ' seeds in so far' + (nDone ? ' (' + m.done.join(', ') + ')' : '') + '. ';
    if (nDone === nTot) { /* done */ }
    else if (st.stopped) note += 'The run is paused; the page will update when it resumes.';
    else if (st.active) note += 'Seed ' + st.active.seed + ' is running now (' + st.active.step + ', since ' + st.active.since + '); each seed takes about 2.5 hours.';
    else note += 'The page updates as the remaining seeds finish.';
    if (S.model === 'wdm300') note += ' M_hm 300 has four seeds: there is no 256³ M_hm 300 run of seed 42.';
    $('brLiveNote').textContent = note;
    // forest of the pooled mean after each seed, with the 128^3 five-seed band
    var box = $('brForest'); box.textContent = '';
    var W = Math.max(300, box.clientWidth || 560), narrow = W < 480, rows = nTot, H = 64 + rows * 34;
    var ref = ref128obj('field');
    var vals = [1]; cu.forEach(function (c) { if (c.field) vals.push(c.field.mean_lo, c.field.mean_hi); }); if (ref) vals.push(ref.mean_lo, ref.mean_hi);
    var lo = Math.min.apply(null, vals) - 0.01, hi = Math.max.apply(null, vals) + 0.01;
    var xl = narrow ? 64 : 120, xr = narrow ? 74 : 130, X = function (v) { return xl + (v - lo) / (hi - lo) * (W - xl - xr); };
    var s = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Pooled mean double ratio and its 16–84% interval after each seed: ' +
      cu.map(function (c, i) { return (i + 1) + (i ? ' seeds ' : ' seed ') + (c.field ? fmt(c.field.mean) + ' [' + fmt(c.field.mean_lo) + ', ' + fmt(c.field.mean_hi) + ']' : 'none'); }).join('; ') +
      (ref ? '. 128³ five seeds: ' + fmt(ref.mean) + '.' : '') }, box);
    var yB = 14 + rows * 34;
    if (ref) {
      el('rect', { x: X(ref.mean_lo), y: 10, width: X(ref.mean_hi) - X(ref.mean_lo), height: yB - 10, fill: 'rgba(110,178,255,.12)' }, s);
      el('line', { x1: X(ref.mean), x2: X(ref.mean), y1: 10, y2: yB, stroke: CDM, 'stroke-dasharray': '5 4', 'stroke-width': 1.6 }, s);
    }
    // x axis with ticks
    el('line', { x1: xl, x2: W - xr, y1: yB, y2: yB, stroke: 'rgba(180,191,212,.3)' }, s);
    var stp = niceStep(hi - lo, W - xl - xr, 56, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]);
    for (var ti = Math.ceil(lo / stp - 1e-9); ti * stp <= hi + 1e-9; ti++) {
      var tv = ti * stp;                                  // integer steps: no floating drift in the labels
      el('line', { x1: X(tv), x2: X(tv), y1: yB, y2: yB + 4, stroke: 'rgba(180,191,212,.45)' }, s);
      txt(s, X(tv), yB + 16, tv.toFixed(stp < 0.01 ? 3 : 2), { anchor: 'middle', fill: Math.abs(tv - 1) < 1e-9 ? INK2 : INK3, size: 10.5 });
    }
    if (lo < 1 && hi > 1) el('line', { x1: X(1), x2: X(1), y1: 10, y2: yB, stroke: 'rgba(180,191,212,.35)' }, s);
    if (ref) txt(s, X(ref.mean), yB + 32, '128³ five seeds ' + fmt(ref.mean), { anchor: 'middle', fill: CDM, sans: true });
    for (var i = 0; i < rows; i++) {
      var y = 30 + i * 34, c = cu[i];
      txt(s, 10, y + 4, (i + 1) + (i ? ' seeds' : ' seed') + (c || narrow ? '' : ' · to come'), { fill: c ? INK2 : INK3, size: 12, sans: true });
      if (!c || !c.field) { el('line', { x1: xl, x2: W - xr, y1: y, y2: y, stroke: GRID, 'stroke-dasharray': '2 6' }, s); continue; }
      var ln = el('line', { x1: X(c.field.mean_lo), x2: X(c.field.mean_hi), y1: y, y2: y, stroke: WDM, 'stroke-width': 3, 'stroke-linecap': 'round' }, s);
      var dot = el('circle', { cx: X(c.field.mean), cy: y, r: 5.5, fill: '#05070C', stroke: WDM, 'stroke-width': 2.4 }, s);
      txt(s, X(c.field.mean_hi) + 8, y + 4, fmt(c.field.mean) + (narrow ? '' : ' · n ' + c.field.n), { fill: INK });
      if (animate && !RM.matches) {
        ln.style.transformBox = 'fill-box'; ln.style.transformOrigin = 'center'; ln.style.animation = 'brGrow .9s ' + (0.15 * i) + 's both cubic-bezier(.22,1,.36,1)';
        dot.style.animation = 'brFade .6s ' + (0.15 * i + 0.3) + 's both ease-out';
      }
    }
  }
  // ------------------------------------------------------------------ depth ladder (#brLadder)
  // mean double ratio against finder depth N_hm / n_min (log x) at 128^3 (native n_min sweep) and 256^3 (native
  // reruns + production). The slider reads both curves at one depth (log-linear interpolation of the pooled means).
  var LD = { t: 1, play: 0, seen: false, drawn: false };
  var BIG = '#B99CFF';                      // 384^3/L40 big-box run
  function ladData() { var L = (S.data.ladder || {})[S.model]; if (L) L.r384 = L.r384 || []; return L && (L.r128.length || L.r256.length) ? L : null; }
  function ladRange(L) {
    var ds = L.r128.concat(L.r256, L.r384).map(function (p) { return p.depth; });
    return [Math.log10(Math.min.apply(null, ds)) - 0.25, Math.log10(Math.max.apply(null, ds)) + 0.25];
  }
  function interp(pts, ld) {               // pooled mean at log-depth ld, only inside the sampled range
    if (!pts.length) return null;
    var xs = pts.map(function (p) { return Math.log10(p.depth); });
    if (ld < xs[0] - 1e-9 || ld > xs[xs.length - 1] + 1e-9) return null;
    for (var i = 0; i < pts.length - 1; i++) if (ld <= xs[i + 1]) {
      var f = (ld - xs[i]) / ((xs[i + 1] - xs[i]) || 1);
      return Math.exp((1 - f) * Math.log(pts[i].mean) + f * Math.log(pts[i + 1].mean));
    }
    return pts[pts.length - 1].mean;
  }
  function ladder(animate) {
    var box = $('brLadder'); if (!box || !S.data) return;
    var L = ladData(); box.textContent = '';
    if (!L) { box.innerHTML = '<p class="cap" style="padding:1rem">No depth sweep for this model.</p>'; return; }
    var W = Math.max(300, box.clientWidth || 640), narrow = W < 560, H = narrow ? 300 : 340;
    var vals = [1];
    L.r128.concat(L.r256, L.r384).forEach(function (p) { vals.push(p.mean_lo, p.mean_hi); for (var k in (p.per_seed || {})) vals.push(p.per_seed[k].mean); });
    vals = vals.filter(function (v) { return v != null && isFinite(v); });
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals), pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
    var xr = ladRange(L), xl = 58, xR = W - 22, top = 20, bot = H - 46;
    var X = function (d) { return xl + (Math.log10(d) - xr[0]) / (xr[1] - xr[0]) * (xR - xl); };
    var Y = function (v) { return top + (hi - v) / (hi - lo) * (bot - top); };
    var desc = 'Double ratio against finder depth. 128³: ' + L.r128.map(function (p) { return 'depth ' + fmt(p.depth, p.depth < 10 ? 1 : 0) + ' ' + fmt(p.mean); }).join(', ') +
      '. 256³: ' + L.r256.map(function (p) { return 'depth ' + fmt(p.depth, 0) + ' ' + fmt(p.mean) + ' [' + fmt(p.mean_lo) + ', ' + fmt(p.mean_hi) + ']'; }).join(', ') + '.' +
      (L.r384.length ? ' 384³ big box: ' + L.r384.map(function (p) { return 'depth ' + fmt(p.depth, 0) + ' ' + fmt(p.mean) + ' [' + fmt(p.mean_lo) + ', ' + fmt(p.mean_hi) + ']'; }).join(', ') + '.' : '');
    var s = el('svg', { viewBox: '0 0 ' + W + ' ' + H, width: '100%', role: 'img', 'aria-label': desc }, box);
    // grid
    var stp = niceStep(hi - lo, bot - top, 34, [0.005, 0.01, 0.02, 0.025, 0.05, 0.1]);
    for (var ti = Math.ceil(lo / stp - 1e-9); ti * stp <= hi + 1e-9; ti++) {
      var tv = ti * stp;
      el('line', { x1: xl, x2: xR, y1: Y(tv), y2: Y(tv), stroke: Math.abs(tv - 1) < 1e-9 ? 'rgba(180,191,212,.35)' : GRID }, s);
      txt(s, xl - 8, Y(tv) + 4, tv.toFixed(stp < 0.01 ? 3 : 2), { anchor: 'end', size: 10.5, fill: Math.abs(tv - 1) < 1e-9 ? INK2 : INK3 });
    }
    (narrow ? [0.5, 1, 5, 10, 50, 100, 500, 1000] : [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]).forEach(function (d) {
      var lg = Math.log10(d); if (lg < xr[0] || lg > xr[1]) return;
      el('line', { x1: X(d), x2: X(d), y1: bot, y2: bot + 4, stroke: 'rgba(180,191,212,.45)' }, s);
      txt(s, X(d), bot + 17, String(d), { anchor: 'middle', size: 10.5 });
    });
    txt(s, (xl + xR) / 2, H - 8, 'finder depth  N_hm / n_min  (log)', { anchor: 'middle', size: 11, fill: INK2 });
    // the matched-depth line
    if (Math.log10(15) > xr[0] && Math.log10(15) < xr[1]) {
      el('line', { x1: X(15), x2: X(15), y1: top, y2: bot, stroke: 'rgba(79,209,184,.45)', 'stroke-dasharray': '3 4' }, s);
      txt(s, X(15) + 5, bot - 8, 'matched depth 15', { size: 10.5, fill: '#4FD1B8' });
    }
    // series
    var series = [[L.r128, CDM, '128³'], [L.r256, WDM, '256³'], [L.r384, BIG, '384³ big box']];
    var paths = [];
    series.forEach(function (sr) {
      var pts = sr[0], col = sr[1]; if (!pts.length) return;
      var d = ''; pts.forEach(function (p, i) { d += (i ? 'L' : 'M') + X(p.depth).toFixed(1) + ' ' + Y(p.mean).toFixed(1); });
      var pth = el('path', { d: d, fill: 'none', stroke: col, 'stroke-width': 2.4, 'stroke-linejoin': 'round', class: 'lpath' }, s);
      paths.push(pth);
    });
    // per-seed dots (256^3), then pooled points with intervals
    L.r256.forEach(function (p) {
      Object.keys(p.per_seed || {}).forEach(function (sd, k, arr) {
        var v = p.per_seed[sd].mean; if (v == null) return;
        var dx = (k - (arr.length - 1) / 2) * 5;
        el('circle', { cx: X(p.depth) + dx, cy: Y(v), r: 2.6, fill: SEEDCOL[sd] || INK3, 'fill-opacity': 0.85 }, s);
      });
    });
    var tip = el('g', { 'pointer-events': 'none', opacity: 0 }, null);
    function showTip(p, res) {
      tip.textContent = '';
      var lines = [res + ' · depth ' + fmt(p.depth, p.depth < 10 ? 1 : 0) + ' (n_min ' + p.nmin + ')', 'mean ' + fmt(p.mean) + '  [' + fmt(p.mean_lo) + ', ' + fmt(p.mean_hi) + ']',
                   'median ' + fmt(p.median) + ' · n ' + (p.n == null ? '–' : p.n)];
      var tw = narrow ? 190 : 230, th = 52, tx = Math.min(xR - tw, Math.max(xl, X(p.depth) - tw / 2)), ty = Y(p.mean) > top + 70 ? Y(p.mean) - th - 14 : Y(p.mean) + 14;
      el('rect', { x: tx, y: ty, width: tw, height: th, rx: 6, fill: 'rgba(5,7,12,.92)', stroke: 'rgba(255,255,255,.16)' }, tip);
      lines.forEach(function (l, i) { txt(tip, tx + 9, ty + 16 + i * 14, l, { size: 10.5, fill: i ? INK2 : INK }); });
      tip.setAttribute('opacity', 1);
    }
    function hideTip() { tip.setAttribute('opacity', 0); }
    series.forEach(function (sr) {
      sr[0].forEach(function (p) {
        var g = el('g', { class: 'lp', tabindex: 0, role: 'img', 'aria-label': sr[2] + ', depth ' + fmt(p.depth, p.depth < 10 ? 1 : 0) + ': mean ' + fmt(p.mean) + ', interval ' + fmt(p.mean_lo) + ' to ' + fmt(p.mean_hi) + ', ' + p.n + ' pairs' }, s);
        if (p.mean_lo != null) el('line', { x1: X(p.depth), x2: X(p.depth), y1: Y(p.mean_lo), y2: Y(p.mean_hi), stroke: sr[1], 'stroke-width': 2, 'stroke-opacity': 0.7 }, g);
        el('circle', { cx: X(p.depth), cy: Y(p.mean), r: 5.5, fill: '#05070C', stroke: sr[1], 'stroke-width': 2.4 }, g);
        el('circle', { cx: X(p.depth), cy: Y(p.mean), r: 14, fill: 'transparent' }, g);
        ['mouseenter', 'focus'].forEach(function (t) { g.addEventListener(t, function () { showTip(p, sr[2]); }); });
        ['mouseleave', 'blur'].forEach(function (t) { g.addEventListener(t, hideTip); });
      });
    });
    // production labels
    var prod = function (pts, lab, col, below) {
      var p = pts.find(function (q) { return q.nmin === 20; }); if (!p) return;
      txt(s, X(p.depth), Y(p.mean) + (below ? 22 : -14), lab, { anchor: X(p.depth) > xR - 60 ? 'end' : 'middle', size: 10.5, fill: col, sans: true });
    };
    prod(L.r128, '128³ production', CDM, true); prod(L.r256, '256³ production', WDM, false); prod(L.r384, '384³ production', BIG, false);
    // legend
    var lg = el('g', {}, s), lx = xl + 8, ly = top + 6;
    [[CDM, '128³ · five seeds'], [WDM, '256³ · pooled (dots: seeds)']].concat(L.r384.length ? [[BIG, '384³ · 8× volume, one seed']] : []).forEach(function (it, i) {
      el('line', { x1: lx, x2: lx + 18, y1: ly + i * 16, y2: ly + i * 16, stroke: it[0], 'stroke-width': 2.4 }, lg);
      txt(lg, lx + 24, ly + i * 16 + 4, it[1], { size: 10.5, fill: INK2, sans: true });
    });
    // cursor
    var cur = el('g', { 'pointer-events': 'none' }, s);
    s.appendChild(tip);
    LD.draw = function () {
      cur.textContent = '';
      var ld = xr[0] + 0.25 + LD.t * (xr[1] - xr[0] - 0.5), d = Math.pow(10, ld), x = X(d);
      el('line', { x1: x, x2: x, y1: top, y2: bot, stroke: '#FFD36E', 'stroke-opacity': 0.7 }, cur);
      var a = interp(L.r128, ld), b = interp(L.r256, ld), c = interp(L.r384, ld), out = [];
      // "≈" when the cursor sits between sampled depths (a log-linear interpolation, not a measurement)
      var near = function (pts) { return pts.some(function (p) { return Math.abs(Math.log10(p.depth) - ld) < 0.04; }); };
      if (a != null) { el('circle', { cx: x, cy: Y(a), r: 4, fill: CDM }, cur); out.push('128³ ' + (near(L.r128) ? '' : '≈') + fmt(a)); }
      if (b != null) { el('circle', { cx: x, cy: Y(b), r: 4, fill: WDM }, cur); out.push('256³ ' + (near(L.r256) ? '' : '≈') + fmt(b)); }
      if (c != null) { el('circle', { cx: x, cy: Y(c), r: 4, fill: BIG }, cur); out.push('384³ ' + (near(L.r384) ? '' : '≈') + fmt(c)); }
      var rg = $('brDepth'); rg.style.setProperty('--p', (LD.t * 100).toFixed(1) + '%');
      $('brDepthOut').textContent = 'depth ' + (d < 10 ? d.toFixed(1) : Math.round(d)) + (out.length ? ' · ' + out.join(' · ') : ' · outside the sweeps');
    };
    LD.draw();
    // draw-on: the curves trace themselves the first time the chart is seen
    if (animate && !RM.matches) paths.forEach(function (p) {
      var n = p.getTotalLength(); p.style.strokeDasharray = n; p.style.strokeDashoffset = n;
      p.getBoundingClientRect(); requestAnimationFrame(function () { p.style.strokeDashoffset = 0; });
    });
  }
  (function ladderControls() {
    var r = $('brDepth'), pb = $('brPlay'); if (!r) return;
    r.addEventListener('input', function () { stopPlay(); LD.t = r.value / 1000; if (LD.draw) LD.draw(); });
    function stopPlay() { if (LD.play) { cancelAnimationFrame(LD.play); LD.play = 0; } pb.setAttribute('aria-pressed', 'false'); pb.textContent = 'Sweep the depth'; }
    pb.addEventListener('click', function () {
      if (LD.play) { stopPlay(); return; }
      if (RM.matches) { LD.t = LD.t > 0.5 ? 0 : 1; r.value = LD.t * 1000; if (LD.draw) LD.draw(); return; }
      pb.setAttribute('aria-pressed', 'true'); pb.textContent = 'Stop';
      var t0 = performance.now(), from = LD.t > 0.98 ? 0 : LD.t;
      (function step(t) {
        var k = Math.min(1, (t - t0) / 5200); LD.t = from + (1 - from) * (0.5 - 0.5 * Math.cos(Math.PI * k));
        r.value = Math.round(LD.t * 1000); if (LD.draw) LD.draw();
        if (k < 1 && !document.hidden) LD.play = requestAnimationFrame(step); else stopPlay();
      })(t0);
    });
  })();

  function ref128obj(k) { var r = (S.data.ref128 || {})[S.model]; return r && r[k] ? r[k] : null; }
  function ref128(k, f) { var r = ref128obj(k); return r ? r[f] : null; }
  function countTo(e, n) {
    var from = +e.dataset.v || 0; e.dataset.v = n;
    if (e._raf) { cancelAnimationFrame(e._raf); e._raf = 0; }
    if (RM.matches || from === n) { e.textContent = int(n); return; }
    var t0 = performance.now();
    (function tick(t) { var k = Math.min(1, (t - t0) / 900), q = 1 - Math.pow(1 - k, 3); e.textContent = int(from + (n - from) * q); e._raf = k < 1 ? requestAnimationFrame(tick) : 0; })(t0);
  }

  // ------------------------------------------------------------------ wiring
  // select(o, src): o = null clears. Clicking the selected halo again (box, slope, chip) toggles it off.
  function select(o, src, focusKey) {
    if (o && o === S.sel && (src === 'box' || src === 'slope' || src === 'chip')) o = null;
    var prev = S.sel; S.sel = o;
    card();
    slope(src === 'slope' ? (o ? key(o) : (focusKey || key(prev))) : null);
    V.request();
    if (src === 'init') return;
    var r = $('brRead');
    r.textContent = o ? 'Seed ' + o.seed + ', halo ' + (o.i + 1) + ': double ratio ' + fmt(ex(o.h.lr)) + ' at 256³' +
      (o.h.lr128 == null ? '; no matched 128³ pair.' : ', ' + fmt(ex(o.h.lr128)) + ' for the same halo at 128³.') : 'Selection cleared.';
  }
  function seedButtons() {
    var g = $('brSeeds'), a = document.activeElement, fs = a && g.contains(a) ? a.dataset.s : null;
    g.textContent = '';
    S.data.order.forEach(function (sd) {
      var st = seedStatus(sd), b = document.createElement('button');
      b.type = 'button'; b.dataset.s = sd; b.disabled = st !== 'done';
      b.setAttribute('aria-pressed', String(st === 'done' && !!S.seedsOn[sd]));
      b.innerHTML = '<i style="background:' + SEEDCOL[sd] + '"></i>' + sd + (st === 'done' ? '' : '<span class="sub">' + st + '</span>');
      b.addEventListener('click', function () { S.seedsOn[sd] = !S.seedsOn[sd]; refresh(false); });
      g.appendChild(b);
    });
    if (fs) { var f = g.querySelector('[data-s="' + fs + '"]'); if (f) f.focus({ preventScroll: true }); }      // keep keyboard focus
  }
  // ------------------------------------------------------------------ 384^3/L40 big-box cards (#br384)
  function big384() {
    var box = $('br384'), B = S.data && S.data.n384; if (!box) return;
    if (!B || !B.models) { box.innerHTML = '<p class="cap">The 384³ run has not reported yet.</p>'; return; }
    var esc = function (t) { return String(t).replace(/[&<>]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]; }); };
    var ci = function (r) { return r && r.mean != null ? fmt(r.mean) + ' <span class="br-ci">[' + fmt(r.mean_lo) + ', ' + fmt(r.mean_hi) + ']</span>' : '–'; };
    var html = '';
    ['wdm3000', 'wdm1000', 'wdm300'].forEach(function (m) {
      var b = B.models[m]; if (!b) return;
      var sh = b.same && b.same.r384 && b.same.r256 ? fmt(b.same.r256.mean) + ' → ' + fmt(b.same.r384.mean) + ' <span class="br-ci">(' + b.same.n + ')</span>' : '–';
      html += '<div class="br-384-card"><h4>M<sub>hm</sub> ' + esc(b.mhm) + '</h4>' +
        '<span class="ctl-label">Full-depth mean · ' + esc(b.n_pairs) + ' pairs</span><span class="br-big wdm">' + fmt(b.field && b.field.mean) + '</span>' +
        '<span class="br-ci">[' + fmt(b.field && b.field.mean_lo) + ', ' + fmt(b.field && b.field.mean_hi) + '] · median ' + fmt(b.field && b.field.median) + '</span>' +
        '<dl><dt>N<sub>hm</sub> (particles)</dt><dd>' + Math.round(b.nhm) + '</dd>' +
        '<dt>Depth 15</dt><dd>' + ci(b.depth15) + '</dd><dt>Depth 5</dt><dd>' + ci(b.depth5) + '</dd>' +
        '<dt>Same haloes 256³ → 384³</dt><dd>' + sh + '</dd>' +
        '<dt>M200c / FoF (median)</dt><dd>' + fmt(b.m200c && b.m200c.median) + '</dd>' +
        '<dt>Satellites in both runs</dt><dd>' + (b.sats_n == null ? '–' : esc(b.sats_n)) + '</dd></dl></div>';
    });
    box.innerHTML = html;
  }
  function refresh(withMeter, animateMeter) {
    if (!S.data) return;
    collect(); seedButtons(); card(); slope(); profile(false); ladder(false); big384();
    if (withMeter) meter(animateMeter);
    V.request();
    var n = S.halos.length, m = M();
    $('brHint').textContent = n ? (coarse ? n + ' haloes · tap one' : n + ' haloes · drag · +/− · N next') : (m.done.length ? 'No seed shown' : 'First seed still running');
  }

  var lastW = 0;
  function onResize() {
    var w = host.clientWidth; if (!S.data || Math.abs(w - lastW) < 8) return; lastW = w;
    slope(); profile(false); meter(false); ladder(false);
  }
  if ('ResizeObserver' in window) new ResizeObserver(onResize).observe(host); else window.addEventListener('resize', onResize);

  V = View({ host: $('brBoxHost'), canvas: $('brCanvas'), zin: $('brIn'), zout: $('brOut'), spin: $('brSpin'), gate: $('brGate'), loadOn: host,
    draw: drawBox,
    hover: function (e) { var o = nearest(e); if (o !== S.hover) { e.target.style.cursor = o ? 'pointer' : ''; setHover(o, 'box'); } },
    leave: function () { if (S.hover) setHover(null, 'box'); },
    pick: function (e) { var o = nearest(e); if (o) select(o, 'box'); else if (S.sel) select(null, 'box'); },
    clear: function () { if (S.sel) select(null, 'key'); },
    step: function (d) {
      var n = S.halos.length; if (!n) return;
      var i = S.halos.indexOf(S.sel), ni = i < 0 ? (d > 0 ? 0 : n - 1) : (i + d + n) % n;
      select(S.halos[ni], 'key');
    } });

  $('brModel').addEventListener('click', function (e) {
    var b = e.target.closest('button'); if (!b || b.dataset.m === S.model) return;
    S.model = b.dataset.m; S.sel = null;
    Array.prototype.forEach.call(this.querySelectorAll('button'), function (x) { x.setAttribute('aria-pressed', String(x === b)); });
    refresh(true, S.forestSeen);
  });
  var full = $('brFull');
  if (full) full.addEventListener('click', function () { S.full = !S.full; slope(); });

  // animate the profile and the forest once each, when it first comes into view
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es, ob) {
      es.forEach(function (en) { if (en.isIntersecting && !S.profSeen) { S.profSeen = true; if (S.data) profile(true); ob.disconnect(); } });
    }, { threshold: 0.35 }).observe($('brProfile'));
    new IntersectionObserver(function (es, ob) {
      es.forEach(function (en) { if (en.isIntersecting && !S.forestSeen) { S.forestSeen = true; if (S.data) { meter(true); S.forestAnimated = true; } ob.disconnect(); } });
    }, { threshold: 0.35 }).observe($('brForest'));
    new IntersectionObserver(function (es, ob) {
      es.forEach(function (en) { if (en.isIntersecting && !LD.seen) { LD.seen = true; if (S.data) ladder(true); ob.disconnect(); } });
    }, { threshold: 0.35 }).observe($('brLadder'));
  } else { S.profSeen = S.forestSeen = LD.seen = true; }

  V.observe(function () {
    fetch('assets/bigrun_v52.json', { cache: 'no-cache' }).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(function (d) {
      S.data = d;
      d.order.forEach(function (s) { S.seedsOn[s] = true; });
      Object.keys(d.models).forEach(function (m) {                        // label models with no finished seed yet
        var b = $('brModel').querySelector('[data-m="' + m + '"]');
        if (b && !d.models[m].done.length && !b.querySelector('.sub')) b.insertAdjacentHTML('beforeend', '<span class="sub">running</span>');
      });
      lastW = host.clientWidth;
      refresh(true, S.forestSeen && !S.forestAnimated);
      if (S.forestSeen) S.forestAnimated = true;
      if (S.profSeen) profile(true);
      if (LD.seen) ladder(true);
    }).catch(function () { $('brHint').textContent = FAIL; $('brCard').innerHTML = '<p class="err">' + FAIL + '</p>'; });
  });
})();
