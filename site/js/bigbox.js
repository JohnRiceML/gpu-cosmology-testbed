/* Big-box renders (384^3 / L40, a = 1): hero banner, slice explorer with matched-pair rings, twin close-ups.
   Data: assets/bb/bigbox.json and the images made by tools/render_bigbox.py. */
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var clamp = function (v, a, b) { return Math.max(a, Math.min(b, v)); };
  var LBL = { wdm3000: '3000', wdm1000: '1000', wdm300: '300' };

  // ratio -> colour (blue: cold keeps more, white: equal, orange -> pink: warm keeps more)
  function mix(a, b, t) { return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]; }
  function rc(r) {
    var l = Math.log(r), c;
    if (l >= 0) {
      var t = clamp(l / Math.log(1.25), 0, 1);
      c = t < 0.5 ? mix([255, 255, 255], [255, 158, 68], t / 0.5) : mix([255, 158, 68], [255, 79, 160], (t - 0.5) / 0.5);
    } else {
      c = mix([255, 255, 255], [62, 139, 255], clamp(-l / -Math.log(0.85), 0, 1));
    }
    return 'rgb(' + c.map(Math.round).join(',') + ')';
  }
  function sci(m) {
    var e = Math.floor(Math.log10(m)), f = m / Math.pow(10, e);
    return f.toFixed(1) + '×10' + String(e).split('').map(function (d) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d] || '⁻'; }).join('');
  }
  var fmt = function (v, d) { return (+v).toFixed(d == null ? 3 : d); };
  var int = function (v) { return Math.round(v).toLocaleString('en-US'); };

  // ---------- divider helper (shared by banner, explorer, close-ups)
  function setDiv(top, div, s) {
    var p = (s * 100).toFixed(2) + '%';
    top.style.clipPath = 'inset(0 0 0 ' + p + ')';
    top.style.webkitClipPath = 'inset(0 0 0 ' + p + ')';
    div.style.left = p;
  }

  // ---------- hero banner
  (function banner() {
    var view = $('hbView'), top = $('hbTop'), div = $('hbDiv');
    if (!view) return;
    var s = 0.5, user = 0, visible = true, t0 = performance.now();
    setDiv(top, div, s);
    function sx(e) { var r = view.getBoundingClientRect(); return clamp((e.clientX - r.left) / r.width, 0.02, 0.98); }
    view.addEventListener('pointermove', function (e) { if (e.pointerType === 'mouse' || e.buttons) { user = performance.now(); s = sx(e); setDiv(top, div, s); } });
    view.addEventListener('pointerdown', function (e) { user = performance.now(); s = sx(e); setDiv(top, div, s); });
    if ('IntersectionObserver' in window) new IntersectionObserver(function (en) { visible = en[0].isIntersecting; }).observe(view);
    if (reduce) return;
    (function loop(now) {
      if (visible && now - user > 2500) {
        var target = 0.5 + 0.3 * Math.sin((now - t0) / 16000 * 2 * Math.PI);
        s += (target - s) * 0.04;
        setDiv(top, div, s);
      }
      requestAnimationFrame(loop);
    })(t0);
  })();

  // ---------- data
  var D = null, model = 'wdm3000';
  var view = $('bbView');
  if (!view) return;
  fetch('assets/bb/bigbox.json').then(function (r) { return r.json(); }).then(function (d) { D = d; init(); })
    .catch(function () { $('bbCuts').innerHTML = '<p class="cap">The big-box data could not be loaded.</p>'; });

  // ---------- explorer
  var worlds = view.querySelectorAll('.bb-world'), top = $('bbTop'), div = $('bbDiv'), svg = $('bbSvg'), tip = $('bbTip');
  var st = { z: 1, tx: 0, ty: 0, s: 0.5 }, blinkT = null, hi = false;
  // swap to the 4096 px render once zoomed in (preloaded, so nothing flashes)
  function slabSrc(img, m) {
    var url = 'assets/bb/slab_' + m + (hi ? '_4k' : '') + '.jpg';
    if (!hi) { img.src = url; return; }
    var pre = new Image(); pre.onload = function () { if (img === $('bbImgC') || m === model) img.src = url; }; pre.src = url;
  }
  function apply() {
    st.z = clamp(st.z, 1, 10);
    st.tx = clamp(st.tx, 1 - st.z, 0); st.ty = clamp(st.ty, 1 - st.z, 0);
    var W = view.clientWidth, H = view.clientHeight;
    var tr = 'translate(' + (st.tx * W) + 'px,' + (st.ty * H) + 'px) scale(' + st.z + ')';
    for (var i = 0; i < worlds.length; i++) worlds[i].style.transform = tr;
    if (!blinkT) setDiv(top, div, st.s);
    view.classList.toggle('zoomed', st.z > 1.001);
    var u = 1000 / (W * st.z); // one screen pixel in SVG units
    svg.style.setProperty('--sw', (1.7 * u).toFixed(3)); svg.style.setProperty('--dr', (3.4 * u).toFixed(3));
    if (!hi && st.z > 1.5) { hi = true; slabSrc($('bbImgC'), 'cdm'); slabSrc($('bbImgW'), model); }
    // scale bar: pick a round length near 22% of the view
    var mpcPerView = D ? D.box / st.z : 40, want = mpcPerView * 0.22, opts = [0.25, 0.5, 1, 2, 5, 10], L = opts[0];
    for (var k = 0; k < opts.length; k++) if (opts[k] <= want) L = opts[k];
    $('bbSbar').style.width = Math.round(L / mpcPerView * view.clientWidth) + 'px';
    $('bbSbarT').textContent = L + ' h⁻¹Mpc';
  }
  function zoomAt(f, fx, fy) {
    var z1 = clamp(st.z * f, 1, 10), wx = (fx - st.tx) / st.z, wy = (fy - st.ty) / st.z;
    st.tx = fx - wx * z1; st.ty = fy - wy * z1; st.z = z1; apply();
  }
  function rel(e) { var r = view.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; }

  var ptrs = {}, mode = null, last = null, moved = 0, pinch0 = null;
  view.addEventListener('pointerdown', function (e) {
    if (e.target.closest('.zoomb')) return;
    if (e.target.classList && e.target.classList.contains('hit')) { moved = 0; return; } // ring: let its click through
    ptrs[e.pointerId] = rel(e);
    var ids = Object.keys(ptrs);
    if (ids.length === 2) {
      var a = ptrs[ids[0]], b = ptrs[ids[1]];
      pinch0 = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), z: st.z }; mode = 'pinch'; return;
    }
    var p = ptrs[e.pointerId]; moved = 0; last = p;
    var nearDiv = Math.abs(p[0] - st.s) * view.clientWidth < 26;
    mode = (st.z > 1.001 && !nearDiv) ? 'pan' : 'div';
    if (mode === 'div' && !blinkT && e.pointerType !== 'touch') { st.s = clamp(p[0], 0, 1); apply(); }
    if (mode === 'pan') view.classList.add('dragging');
    try { view.setPointerCapture(e.pointerId); } catch (err) {}
  });
  view.addEventListener('pointermove', function (e) {
    if (!(e.pointerId in ptrs)) return;
    var p = rel(e); ptrs[e.pointerId] = p;
    if (mode === 'pinch') {
      var ids = Object.keys(ptrs); if (ids.length < 2) return;
      var a = ptrs[ids[0]], b = ptrs[ids[1]], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      zoomAt(pinch0.z * d / pinch0.d / st.z, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); return;
    }
    moved += Math.abs(p[0] - last[0]) + Math.abs(p[1] - last[1]);
    if (mode === 'pan') { st.tx += p[0] - last[0]; st.ty += p[1] - last[1]; apply(); }
    else if (mode === 'div' && !blinkT) { st.s = clamp(p[0], 0, 1); apply(); }
    last = p;
  });
  function up(e) { delete ptrs[e.pointerId]; if (!Object.keys(ptrs).length) { mode = null; view.classList.remove('dragging'); } }
  view.addEventListener('pointerup', up); view.addEventListener('pointercancel', up);
  view.addEventListener('wheel', function (e) {
    if (st.z <= 1.001 && !e.ctrlKey && !e.metaKey && e.deltaY > 0) return; // let the page scroll past
    e.preventDefault();
    var p = rel(e); zoomAt(Math.exp(-e.deltaY * 0.0018), p[0], p[1]);
  }, { passive: false });
  view.addEventListener('keydown', function (e) {
    var k = e.key, h = 0.08 / st.z;
    if (k === 'ArrowLeft' || k === 'ArrowRight') { st.s = clamp(st.s + (k === 'ArrowLeft' ? -0.05 : 0.05), 0, 1); }
    else if (k === '+' || k === '=') zoomAt(1.4, 0.5, 0.5);
    else if (k === '-' || k === '_') zoomAt(1 / 1.4, 0.5, 0.5);
    else if (k === 'a' || k === 'A') st.tx += h * st.z; else if (k === 'd' || k === 'D') st.tx -= h * st.z;
    else if (k === 'w' || k === 'W') st.ty += h * st.z; else if (k === 's' || k === 'S') st.ty -= h * st.z;
    else if (k === '0') { st.z = 1; st.tx = st.ty = 0; }
    else return;
    e.preventDefault(); apply();
  });
  $('bbIn').addEventListener('click', function () { zoomAt(1.6, 0.5, 0.5); });
  $('bbOut').addEventListener('click', function () { zoomAt(1 / 1.6, 0.5, 0.5); });
  $('bbReset').addEventListener('click', function () { st.z = 1; st.tx = st.ty = 0; st.s = 0.5; apply(); });
  window.addEventListener('resize', apply);

  $('bbBlink').addEventListener('click', function () {
    var on = !blinkT; this.setAttribute('aria-pressed', on);
    view.classList.toggle('blink', on);
    if (on) {
      top.style.clipPath = top.style.webkitClipPath = 'none';
      var vis = true; top.style.opacity = 1;
      blinkT = setInterval(function () { vis = !vis; top.style.opacity = vis ? 1 : 0; }, reduce ? 2000 : 1300);
    } else { clearInterval(blinkT); blinkT = null; top.style.opacity = 1; apply(); }
  });

  // ---------- rings
  var NS = 'http://www.w3.org/2000/svg';
  function showTip(m, i, cx, cy) {
    var mp = D.mp_msun_h, fof = m[4];
    var cut = cutFor(i);
    tip.innerHTML = '<b>' + fmt(m[5]) + '</b> <span class="k">double ratio</span><br>' +
      '<span class="k">FoF mass</span> ' + sci(fof * mp) + ' h⁻¹M☉<br>' +
      '<span class="k">particles</span> ' + int(fof) + '<br>' +
      '<span class="k">r₂₀₀c</span> ' + fmt(m[3]) + ' h⁻¹Mpc<br>' +
      '<span class="k">depth in slice</span> ' + (m[2] >= 0 ? '+' : '') + fmt(m[2], 2) + ' h⁻¹Mpc' +
      (cut ? '<br><span style="color:#FFB877">● close-up below: ' + cut.label.toLowerCase() + '</span>' : '');
    tip.hidden = false;
    var W = view.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
    tip.style.left = clamp(cx + 14, 8, W - tw - 8) + 'px';
    tip.style.top = clamp(cy - th - 10, 8, view.clientHeight - th - 8) + 'px';
  }
  function cutFor(i) {
    if (model !== 'wdm3000') return null;
    for (var k = 0; k < D.cuts.length; k++) if (D.cuts[k].pair === i) return D.cuts[k];
    return null;
  }
  function rings() {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var M = D.markers[model], half = D.slab.width / 2, inS = [], s = 1000 / D.box;
    M.forEach(function (m, i) { if (Math.abs(m[2]) < half) inS.push(i); });
    if ($('bbRings').checked) {
      inS.forEach(function (i) {
        var m = M[i], cx = m[0] * s, cy = (D.box - m[1]) * s, r = Math.max(2 * m[3] * s, 4.5);
        var g = document.createElementNS(NS, 'g');
        var hit = document.createElementNS(NS, 'circle');
        hit.setAttribute('cx', cx); hit.setAttribute('cy', cy); hit.setAttribute('r', r + 6); hit.setAttribute('class', 'hit');
        var c = document.createElementNS(NS, 'circle');
        c.setAttribute('cx', cx); c.setAttribute('cy', cy); c.setAttribute('r', r);
        c.setAttribute('fill', 'none'); c.setAttribute('stroke', rc(m[5])); c.style.strokeWidth = 'var(--sw)'; c.style.pointerEvents = 'none';
        c.style.filter = 'drop-shadow(0 0 2px rgba(0,0,0,.9))';
        g.appendChild(hit); g.appendChild(c);
        var cut = cutFor(i);
        if (cut) {
          var dot = document.createElementNS(NS, 'circle');
          dot.setAttribute('cx', cx); dot.setAttribute('cy', cy - r); dot.style.r = 'var(--dr)'; dot.setAttribute('r', 3.2);
          dot.setAttribute('fill', '#FFB877'); dot.style.pointerEvents = 'none';
          g.appendChild(dot);
        }
        hit.addEventListener('pointerenter', function (e) { var p = rel(e); showTip(m, i, p[0] * view.clientWidth, p[1] * view.clientHeight); });
        hit.addEventListener('pointerleave', function () { tip.hidden = true; });
        hit.addEventListener('click', function (e) {
          if (moved > 0.01) return;
          var p = rel(e); showTip(m, i, p[0] * view.clientWidth, p[1] * view.clientHeight);
          if (cut) { var el = $('bbCut' + cut.k); el.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'center' }); el.classList.add('flash'); setTimeout(function () { el.classList.remove('flash'); }, 1800); }
        });
        svg.appendChild(g);
      });
    }
    // KPIs
    var gm = function (ix) { var t = 0; ix.forEach(function (i) { t += Math.log(M[i][5]); }); return Math.exp(t / ix.length); };
    var all = M.map(function (_, i) { return i; });
    $('bbN').textContent = inS.length;
    $('bbNall').innerHTML = 'of ' + M.length + ' matched pairs at M<sub>hm</sub> ' + LBL[model];
    $('bbMean').textContent = inS.length ? fmt(gm(inS)) : '–';
    $('bbMeanAll').textContent = 'all ' + M.length + ' pairs in the box: ' + fmt(gm(all));
    var upN = inS.filter(function (i) { return M[i][5] > 1; }).length;
    $('bbUp').textContent = inS.length ? Math.round(100 * upN / inS.length) + '%' : '–';
  }
  $('bbRings').addEventListener('change', function () { tip.hidden = true; rings(); });
  view.addEventListener('pointerleave', function () { tip.hidden = true; });

  var seg = $('bbModel');
  seg.addEventListener('click', function (e) {
    var b = e.target.closest('button'); if (!b) return;
    model = b.getAttribute('data-m');
    [].forEach.call(seg.querySelectorAll('button'), function (x) { x.setAttribute('aria-pressed', x === b); });
    if (hi) { $('bbImgW').src = 'assets/bb/slab_' + model + '.jpg'; } slabSrc($('bbImgW'), model);
    $('bbTagW').innerHTML = 'WDM · M<sub>hm</sub> ' + LBL[model];
    tip.hidden = true; rings();
  });

  // ---------- close-ups
  function cuts() {
    var host = $('bbCuts'), mp = D.mp_msun_h, W = D.cut.width;
    host.innerHTML = '';
    D.cuts.forEach(function (c) {
      var card = document.createElement('article');
      card.className = 'bb-cut'; card.id = 'bbCut' + c.k;
      var rr = c.r200c / W * 100; // radius as % of width
      var bar = function (f) { return clamp((f - 0.6) / 0.4, 0, 1) * 100; };
      card.innerHTML =
        '<div class="plate" role="img" aria-label="' + c.label + ': cold halo left of the divider, warm twin right. Double ratio ' + fmt(c.ratio) + '.">' +
        '<img src="assets/bb/cut_' + c.k + '_cdm.jpg" alt="" loading="lazy" decoding="async" draggable="false">' +
        '<img class="w" src="assets/bb/cut_' + c.k + '_wdm3000.jpg" alt="" loading="lazy" decoding="async" draggable="false">' +
        '<span class="r200" style="left:' + (50 - rr) + '%;top:' + (50 - rr) + '%;width:' + 2 * rr + '%;height:' + 2 * rr + '%"></span>' +
        '<div class="bb-div"><i></i></div>' +
        '<span class="bb-tag l">CDM</span><span class="bb-tag r">WDM</span></div>' +
        '<div class="body"><h4><span>' + c.label + '</span><b>' + fmt(c.ratio) + '</b></h4>' +
        '<div class="bars"><span class="cdm">CDM</span><i class="c"><em style="width:' + bar(c.frac_cdm) + '%"></em></i><span>' + fmt(c.frac_cdm) + '</span>' +
        '<span class="wdm">WDM</span><i class="w"><em style="width:' + bar(c.frac_wdm) + '%"></em></i><span>' + fmt(c.frac_wdm) + '</span></div>' +
        (c.frac_cdm < 0.6 ? '<p class="meta"><b>An outlier:</b> half of the cold FoF group is bound to other objects (most likely a neighbour the FoF linking joined to it), so the cold twin keeps only half its group and the ratio nearly doubles. The median is built to shrug off pairs like this.</p>' : '') + (c.frac_wdm < 0.6 ? '<p class="meta"><b>The mirror case:</b> here the warm FoF group is the one that has joined a second bound object, so the warm twin keeps only half its group and the ratio falls well below 1. Pairs like this pull the mean down, never up.</p>' : '') + '<p class="meta">Exclusive share of the FoF group (bars from 0.6 to 1). FoF mass ' + sci(c.fof_cdm * mp) + ' (CDM) and ' + sci(c.fof_wdm * mp) + ' h⁻¹M☉ (WDM); the dashed circle is r<sub>200c</sub> = ' + fmt(c.r200c) + ' h⁻¹Mpc.</p></div>';
      host.appendChild(card);
      var plate = card.querySelector('.plate'), w = card.querySelector('.w'), d = card.querySelector('.bb-div');
      var set = function (e) { var r = plate.getBoundingClientRect(); setDiv(w, d, clamp((e.clientX - r.left) / r.width, 0, 1)); };
      plate.addEventListener('pointermove', function (e) { if (e.pointerType === 'mouse' || e.buttons) set(e); });
      plate.addEventListener('pointerdown', set);
      plate.addEventListener('pointerleave', function (e) { if (e.pointerType === 'mouse') setDiv(w, d, 0.5); });
      setDiv(w, d, 0.5);
    });
  }

  function init() { apply(); rings(); cuts(); }
})();
