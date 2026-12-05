/* Power-spectrum growth explorer (384^3 / L40, seed 42, a = 0.0156 to 1).
   Data: assets/bb/pk384.json. Two linked SVG charts: Delta^2(k) and P_wdm / P_cdm. */
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var stage = $('pk-stage');
  if (!stage) return;

  var host1 = $('pk-chart1'), host2 = $('pk-chart2'), leg1 = $('pk-leg1'), leg2 = $('pk-leg2');
  var modelSeg = $('pk-model');
  var aEl = $('pk-a'), zEl = $('pk-z'), tEl = $('pk-t'), snapEl = $('pk-snap');
  var prevBtn = $('pk-prev'), nextBtn = $('pk-next');
  var playBtn = $('pk-play'), playIcon = $('pk-play-icon'), scrub = $('pk-scrub');
  var readEl = $('pk-readout');

  var NS = 'http://www.w3.org/2000/svg';
  var RM = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  var clamp = function (v, lo, hi) { return Math.max(lo, Math.min(hi, v)); };

  // Cosmology (SPEC.md: flat LambdaCDM, Om=0.3, OL=0.7, h=0.7, 1/H0=9.778/h Gyr)
  var OM = 0.3, OL = 0.7, H_INV_GYR = 9.778 / 0.7;
  var INV_2PI2 = 1 / (2 * Math.PI * Math.PI);
  var MODELS = ['wdm300', 'wdm1000', 'wdm3000'];
  var META = {
    wdm3000: { label: 'M_hm 3000', html: 'M<sub>hm</sub> 3000', short: '3000', color: 'var(--pk-w3000)' },
    wdm1000: { label: 'M_hm 1000', html: 'M<sub>hm</sub> 1000', short: '1000', color: 'var(--pk-w1000)' },
    wdm300:  { label: 'M_hm 300',  html: 'M<sub>hm</sub> 300',  short: '300',  color: 'var(--pk-w300)' }
  };

  // Fixed plot bounds across all 33 snapshots
  var KMIN = 0.14, KMAX = 22;
  var LOG_KMIN = Math.log10(KMIN), LOG_KSPAN = Math.log10(KMAX) - LOG_KMIN;
  var Y1MIN = 1e-6, Y1MAX = 3000;
  var LOG_Y1MIN = Math.log10(Y1MIN), LOG_Y1SPAN = Math.log10(Y1MAX) - LOG_Y1MIN;
  var Y2MIN = 0, Y2MAX = 1.1, Y2SPAN = Y2MAX - Y2MIN;
  var X_MAJ = [0.2, 0.5, 1, 2, 5, 10, 20];
  var X_MIN = [0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 3, 4, 6, 7, 8, 9, 15];
  var Y1_EXPS = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3];
  var Y2_TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  var D = null, model = 'wdm3000', snapIdx = 32;
  var hoverIdx = null, pinned = false;
  var playing = false, rafId = 0, stepTimer = 0, visible = true;
  var c1 = null, c2 = null;

  function cosmicTimeGyr(a) {
    var x = Math.sqrt(OL / OM) * Math.pow(a, 1.5);
    var asinhX = Math.asinh ? Math.asinh(x) : Math.log(x + Math.sqrt(x * x + 1));
    return (2 / (3 * Math.sqrt(OL))) * H_INV_GYR * asinhX;
  }

  function delta2(k, p) { return k * k * k * p * INV_2PI2; }

  function sci(m) {
    if (!(m > 0)) return '0';
    var e = Math.floor(Math.log10(m)), f = m / Math.pow(10, e);
    if (f >= 9.95) { f /= 10; e += 1; }
    var sup = String(e).split('').map(function (c) { return c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]; }).join('');
    return f.toFixed(1) + '×10' + sup;
  }

  function fmtPow(v) {
    if (!(v > 0)) return '0';
    if (v >= 100) return v.toFixed(0);
    if (v >= 10) return v.toFixed(1);
    if (v >= 0.01) return v.toPrecision(3);
    return sci(v);
  }

  function fmtRat(r) {
    if (r <= 0) return '0';
    if (r < 0.001) return sci(r);
    if (r < 0.01) return r.toFixed(4);
    return r.toFixed(3);
  }

  function fmtK(k) { return k < 1 ? k.toFixed(3) : k < 10 ? k.toFixed(2) : k.toFixed(1); }
  function fmtLam(lam) { return lam >= 10 ? lam.toFixed(1) : lam.toFixed(2); }
  function fmtA(a) { return a < 0.1 ? a.toFixed(4) : a.toFixed(3); }
  function fmtT(t) { return (t < 0.1 ? t.toFixed(3) : t.toFixed(2)) + ' Gyr'; }

  function expLabel(e) {
    if (e === 0) return '1';
    if (e === 1) return '10';
    var sup = String(e).split('').map(function (c) { return c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]; }).join('');
    return '10' + sup;
  }

  function el(tag, attrs, parent) {
    var node = document.createElementNS(NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) { node.setAttribute(k, String(attrs[k])); });
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function sx(g, k) { return g.padL + (Math.log10(k) - LOG_KMIN) / LOG_KSPAN * g.pw; }
  function sy1(g, d2) { return g.padT + (1 - (Math.log10(Math.max(d2, 1e-25)) - LOG_Y1MIN) / LOG_Y1SPAN) * g.ph; }
  function sy2(g, r) { return g.padT + (1 - (r - Y2MIN) / Y2SPAN) * g.ph; }

  function linePath(xs, ys) {
    var d = '';
    for (var i = 0; i < xs.length; i++) {
      d += (i === 0 ? 'M' : 'L') + xs[i].toFixed(1) + ',' + ys[i].toFixed(1);
    }
    return d;
  }

  function measureBox(host) {
    var w = Math.max(260, Math.floor(host.clientWidth) || 500);
    var narrow = w < 400;
    var h = Math.round(w * (narrow ? 0.84 : 0.72));
    var padL = narrow ? 48 : 56, padR = narrow ? 10 : 14, padT = 12, padB = narrow ? 34 : 38;
    return { w: w, h: h, padL: padL, padR: padR, padT: padT, padB: padB, pw: w - padL - padR, ph: h - padT - padB, narrow: narrow };
  }

  function buildAxes(svg, g, clipId) {
    var defs = el('defs', null, svg);
    var cp = el('clipPath', { id: clipId }, defs);
    el('rect', { x: g.padL, y: g.padT, width: g.pw, height: g.ph }, cp);

    var grid = el('g', { class: 'grid', 'aria-hidden': 'true' }, svg);
    X_MAJ.forEach(function (kv) {
      var x = sx(g, kv).toFixed(1);
      el('line', { x1: x, y1: g.padT, x2: x, y2: g.padT + g.ph }, grid);
    });
    return grid;
  }

  function finishXAxis(svg, g, axisG) {
    X_MAJ.forEach(function (kv) {
      var x = sx(g, kv).toFixed(1);
      el('line', { x1: x, y1: g.padT + g.ph, x2: x, y2: g.padT + g.ph + 5 }, axisG);
      var t = el('text', { x: x, y: g.padT + g.ph + 17, 'text-anchor': 'middle' }, axisG);
      t.textContent = String(kv);
    });
    X_MIN.forEach(function (kv) {
      var x = sx(g, kv).toFixed(1);
      el('line', { x1: x, y1: g.padT + g.ph, x2: x, y2: g.padT + g.ph + 3 }, axisG);
    });
    var xlab = el('text', { x: (g.padL + g.pw / 2).toFixed(1), y: g.h - 5, 'text-anchor': 'middle', class: 'lab' }, svg);
    xlab.textContent = 'k [h Mpc⁻¹]';
    // subtle frame top & right
    el('rect', { x: g.padL, y: g.padT, width: g.pw, height: g.ph, fill: 'none', stroke: 'var(--border)', 'stroke-width': 1 }, svg);
    el('line', { x1: g.padL, y1: g.padT + g.ph, x2: g.padL + g.pw, y2: g.padT + g.ph, stroke: 'var(--border-ui)', 'stroke-width': 1 }, axisG);
    el('line', { x1: g.padL, y1: g.padT, x2: g.padL, y2: g.padT + g.ph, stroke: 'var(--border-ui)', 'stroke-width': 1 }, axisG);
  }

  function buildChart1() {
    var g = measureBox(host1);
    host1.innerHTML = '';
    var svg = el('svg', {
      viewBox: '0 0 ' + g.w + ' ' + g.h,
      tabindex: 0,
      role: 'img',
      'aria-label': 'Dimensionless power spectrum Delta squared of k versus wavenumber k on log-log axes, comparing CDM and the selected WDM model against linear theory and shot noise. Use Left and Right arrow keys to inspect wavenumbers.'
    }, host1);
    var grid = buildAxes(svg, g, 'pk-clip1');
    var axis = el('g', { class: 'axis', 'aria-hidden': 'true' }, svg);

    Y1_EXPS.forEach(function (e) {
      var y = sy1(g, Math.pow(10, e)).toFixed(1);
      el('line', { x1: g.padL, y1: y, x2: g.padL + g.pw, y2: y }, grid);
      el('line', { x1: g.padL - 4, y1: y, x2: g.padL, y2: y }, axis);
      var lbl = el('text', { x: g.padL - 7, y: (+y + 4).toFixed(1), 'text-anchor': 'end' }, axis);
      lbl.textContent = expLabel(e);
    });
    finishXAxis(svg, g, axis);

    var yLab = el('text', {
      x: 13,
      y: (g.padT + g.ph / 2).toFixed(1),
      transform: 'rotate(-90 13 ' + (g.padT + g.ph / 2).toFixed(1) + ')',
      'text-anchor': 'middle',
      class: 'lab'
    }, svg);
    yLab.textContent = 'Δ²(k) = k³P / (2π²)';

    var dataG = el('g', { 'clip-path': 'url(#pk-clip1)' }, svg);
    var shot = D.cdm.shot;
    var x0 = sx(g, KMIN), x1 = sx(g, KMAX);
    var y2s0 = sy1(g, delta2(KMIN, 2 * shot)), y2s1 = sy1(g, delta2(KMAX, 2 * shot));
    var yBot = g.padT + g.ph;
    el('path', {
      d: 'M' + x0.toFixed(1) + ',' + y2s0.toFixed(1) +
         'L' + x1.toFixed(1) + ',' + y2s1.toFixed(1) +
         'L' + x1.toFixed(1) + ',' + yBot.toFixed(1) +
         'L' + x0.toFixed(1) + ',' + yBot.toFixed(1) + 'Z',
      fill: 'var(--ink-3)',
      'fill-opacity': '0.13'
    }, dataG);
    el('line', {
      x1: x0.toFixed(1), y1: y2s0.toFixed(1), x2: x1.toFixed(1), y2: y2s1.toFixed(1),
      stroke: 'var(--ink-3)', 'stroke-opacity': '0.32', 'stroke-width': 1, 'stroke-dasharray': '3 3'
    }, dataG);
    el('line', {
      x1: x0.toFixed(1), y1: sy1(g, delta2(KMIN, shot)).toFixed(1),
      x2: x1.toFixed(1), y2: sy1(g, delta2(KMAX, shot)).toFixed(1),
      stroke: 'var(--ink-3)', 'stroke-opacity': '0.82', 'stroke-width': 1.3, 'stroke-dasharray': '1.5 3.5'
    }, dataG);
    var sLab = el('text', { x: (g.padL + g.pw - 6).toFixed(1), y: (yBot - 7).toFixed(1), 'text-anchor': 'end', class: 'pk-sublab' }, dataG);
    sLab.textContent = 'P < 2× shot';

    var cdmLin = el('path', { fill: 'none', stroke: 'var(--cdm)', 'stroke-width': 1.6, 'stroke-dasharray': '5 4', opacity: 0.85 }, dataG);
    var wdmLin = el('path', { fill: 'none', stroke: META[model].color, 'stroke-width': 1.6, 'stroke-dasharray': '5 4', opacity: 0.9 }, dataG);
    var cdmMeas = el('path', { fill: 'none', stroke: 'var(--cdm)', 'stroke-width': 2.6, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, dataG);
    var wdmMeas = el('path', { fill: 'none', stroke: META[model].color, 'stroke-width': 2.0, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, dataG);

    var xhair = el('line', { y1: g.padT, y2: yBot, class: 'pk-xhair', hidden: 'hidden' }, svg);
    var dotC = el('circle', { r: 4, fill: 'var(--cdm)', stroke: 'var(--bg)', 'stroke-width': 1.5, 'pointer-events': 'none', hidden: 'hidden' }, dataG);
    var dotW = el('circle', { r: 4, fill: META[model].color, stroke: 'var(--bg)', 'stroke-width': 1.5, 'pointer-events': 'none', hidden: 'hidden' }, dataG);
    var hit = el('rect', { x: g.padL, y: g.padT, width: g.pw, height: g.ph, class: 'pk-hit' }, svg);

    c1 = { svg: svg, g: g, cdmLin: cdmLin, wdmLin: wdmLin, cdmMeas: cdmMeas, wdmMeas: wdmMeas, xhair: xhair, dotC: dotC, dotW: dotW };
    bindChartEvents(svg, g, hit);
  }

  function buildChart2() {
    var g = measureBox(host2);
    host2.innerHTML = '';
    var svg = el('svg', {
      viewBox: '0 0 ' + g.w + ' ' + g.h,
      tabindex: 0,
      role: 'img',
      'aria-label': 'Ratio of warm to cold dark matter power spectrum versus wavenumber k for M_hm 3000, 1000, and 300, showing measured nonlinear and linear-theory curves. Use Left and Right arrow keys to inspect wavenumbers.'
    }, host2);
    var grid = buildAxes(svg, g, 'pk-clip2');
    var axis = el('g', { class: 'axis', 'aria-hidden': 'true' }, svg);

    Y2_TICKS.forEach(function (v) {
      var y = sy2(g, v).toFixed(1);
      el('line', { x1: g.padL, y1: y, x2: g.padL + g.pw, y2: y, class: v === 1 ? 'ref' : '' }, grid);
      el('line', { x1: g.padL - 4, y1: y, x2: g.padL, y2: y }, axis);
      var lbl = el('text', { x: g.padL - 7, y: (+y + 4).toFixed(1), 'text-anchor': 'end' }, axis);
      lbl.textContent = v.toFixed(1);
    });
    finishXAxis(svg, g, axis);

    var yLab = el('text', {
      x: 14,
      y: (g.padT + g.ph / 2).toFixed(1),
      transform: 'rotate(-90 14 ' + (g.padT + g.ph / 2).toFixed(1) + ')',
      'text-anchor': 'middle',
      class: 'lab'
    }, svg);
    yLab.appendChild(document.createTextNode('P'));
    var t1 = el('tspan', { dy: 3, 'font-size': 9 }, yLab); t1.textContent = 'wdm';
    var t2 = el('tspan', { dy: -3 }, yLab); t2.textContent = ' / P';
    var t3 = el('tspan', { dy: 3, 'font-size': 9 }, yLab); t3.textContent = 'cdm';

    var dataG = el('g', { 'clip-path': 'url(#pk-clip2)' }, svg);
    var linG = el('g', null, dataG);
    var measG = el('g', null, dataG);
    var linPaths = {}, measPaths = {}, dots = {};

    MODELS.forEach(function (m) {
      var col = META[m].color;
      linPaths[m] = el('path', { fill: 'none', stroke: col, 'stroke-dasharray': '5 4' }, linG);
      measPaths[m] = el('path', { fill: 'none', stroke: col, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, measG);
    });

    var xhair = el('line', { y1: g.padT, y2: g.padT + g.ph, class: 'pk-xhair', hidden: 'hidden' }, svg);
    MODELS.forEach(function (m) {
      dots[m] = el('circle', { r: 4, fill: META[m].color, stroke: 'var(--bg)', 'stroke-width': 1.5, 'pointer-events': 'none', hidden: 'hidden' }, dataG);
    });
    var hit = el('rect', { x: g.padL, y: g.padT, width: g.pw, height: g.ph, class: 'pk-hit' }, svg);

    c2 = { svg: svg, g: g, linG: linG, measG: measG, linPaths: linPaths, measPaths: measPaths, xhair: xhair, dots: dots };
    bindChartEvents(svg, g, hit);
  }

  function kIndexAt(svg, g, clientX) {
    var rect = svg.getBoundingClientRect();
    if (!rect.width) return 0;
    var xSvg = clamp((clientX - rect.left) / rect.width * g.w, g.padL, g.padL + g.pw);
    var t = (xSvg - g.padL) / g.pw;
    var kTarget = KMIN * Math.pow(KMAX / KMIN, t);
    var kArr = D.cdm.k, best = 0, bestDist = Infinity;
    for (var i = 0; i < kArr.length; i++) {
      var d = Math.abs(Math.log(kArr[i] / kTarget));
      if (d < bestDist) { bestDist = d; best = i; }
    }
    return best;
  }

  function bindChartEvents(svg, g, hit) {
    hit.addEventListener('pointermove', function (e) {
      if (!D) return;
      if (e.pointerType === 'mouse' || e.buttons) {
        hoverIdx = kIndexAt(svg, g, e.clientX);
        if (e.pointerType === 'mouse') pinned = false;
        else pinned = true;
        renderOverlay();
        updateReadout();
      }
    });
    hit.addEventListener('pointerdown', function (e) {
      if (!D) return;
      hoverIdx = kIndexAt(svg, g, e.clientX);
      if (e.pointerType !== 'mouse') pinned = true;
      else pinned = false;
      renderOverlay();
      updateReadout();
    });
    hit.addEventListener('pointerleave', function (e) {
      if (!D || e.pointerType !== 'mouse' || pinned) return;
      hoverIdx = null;
      renderOverlay();
      updateReadout();
    });
    svg.addEventListener('keydown', function (e) {
      if (!D) return;
      var k = e.key, n = D.cdm.k.length;
      if (k === 'ArrowRight') { hoverIdx = hoverIdx === null ? 0 : Math.min(n - 1, hoverIdx + 1); pinned = true; }
      else if (k === 'ArrowLeft') { hoverIdx = hoverIdx === null ? n - 1 : Math.max(0, hoverIdx - 1); pinned = true; }
      else if (k === 'Home') { hoverIdx = 0; pinned = true; }
      else if (k === 'End') { hoverIdx = n - 1; pinned = true; }
      else if (k === 'Escape') { hoverIdx = null; pinned = false; }
      else if (k === ' ') { e.preventDefault(); togglePlay(); return; }
      else return;
      e.preventDefault();
      renderOverlay();
      updateReadout();
    });
  }

  function setHidden(node, hide) {
    if (hide) node.setAttribute('hidden', 'hidden');
    else node.removeAttribute('hidden');
  }

  function renderLegends() {
    var meta = META[model];
    leg1.innerHTML =
      '<span class="pk-leg-item"><svg viewBox="0 0 18 12"><line x1="1" y1="6" x2="17" y2="6" stroke="var(--cdm)" stroke-width="2.5"/></svg>CDM</span>' +
      '<span class="pk-leg-item pk-leg-active"><svg viewBox="0 0 18 12"><line x1="1" y1="6" x2="17" y2="6" stroke="' + meta.color + '" stroke-width="2.3"/></svg>WDM · ' + meta.html + '</span>' +
      '<span class="pk-leg-item"><svg viewBox="0 0 18 12"><line x1="1" y1="6" x2="17" y2="6" stroke="var(--ink-2)" stroke-width="1.6" stroke-dasharray="4 3"/></svg>linear</span>' +
      '<span class="pk-leg-item"><svg viewBox="0 0 18 12"><line x1="1" y1="6" x2="17" y2="6" stroke="var(--ink-3)" stroke-width="1.5" stroke-dasharray="1.5 3"/></svg>shot noise</span>' +
      '<span class="pk-leg-item"><svg viewBox="0 0 14 12"><rect x="1" y="1" width="12" height="10" rx="2" fill="var(--ink-3)" fill-opacity="0.24"/></svg>P &lt; 2× shot</span>';

    leg2.innerHTML =
      MODELS.slice().reverse().map(function (m) {
        var mm = META[m], active = m === model;
        return '<span class="pk-leg-item' + (active ? ' pk-leg-active' : '') + '"><svg viewBox="0 0 18 12"><line x1="1" y1="6" x2="17" y2="6" stroke="' + mm.color + '" stroke-width="' + (active ? 2.6 : 1.8) + '"/></svg>' + mm.html + '</span>';
      }).join('') +
      '<span class="pk-leg-item"><svg viewBox="0 0 18 12"><line x1="1" y1="6" x2="17" y2="6" stroke="var(--ink-2)" stroke-width="1.6" stroke-dasharray="4 3"/></svg>linear</span>';
  }

  function renderCurves() {
    if (!D || !c1 || !c2) return;
    var k = D.cdm.k, cSnap = D.cdm.snaps[snapIdx], wSnap = D[model].snaps[snapIdx];
    var a = cSnap.a, z = 1 / a - 1, t = cosmicTimeGyr(a);

    aEl.textContent = fmtA(a);
    zEl.textContent = z.toFixed(2);
    tEl.textContent = fmtT(t);
    snapEl.textContent = (snapIdx + 1) + ' / ' + D.cdm.snaps.length;
    scrub.value = snapIdx;
    scrub.style.setProperty('--p', (snapIdx / (D.cdm.snaps.length - 1) * 100).toFixed(2) + '%');
    prevBtn.setAttribute('aria-disabled', snapIdx === 0 ? 'true' : 'false');
    nextBtn.setAttribute('aria-disabled', snapIdx === D.cdm.snaps.length - 1 ? 'true' : 'false');

    var xs1 = [], xs2 = [], yCmeas = [], yClin = [], yWmeas = [], yWlin = [];
    for (var i = 0; i < k.length; i++) {
      xs1.push(sx(c1.g, k[i]));
      xs2.push(sx(c2.g, k[i]));
      yCmeas.push(sy1(c1.g, delta2(k[i], cSnap.p[i])));
      yClin.push(sy1(c1.g, delta2(k[i], cSnap.lin[i])));
      yWmeas.push(sy1(c1.g, delta2(k[i], wSnap.p[i])));
      yWlin.push(sy1(c1.g, delta2(k[i], wSnap.lin[i])));
    }
    var col = META[model].color;
    c1.cdmLin.setAttribute('d', linePath(xs1, yClin));
    c1.wdmLin.setAttribute('d', linePath(xs1, yWlin));
    c1.wdmLin.setAttribute('stroke', col);
    c1.cdmMeas.setAttribute('d', linePath(xs1, yCmeas));
    c1.wdmMeas.setAttribute('d', linePath(xs1, yWmeas));
    c1.wdmMeas.setAttribute('stroke', col);

    MODELS.forEach(function (m) {
      var ms = D[m].snaps[snapIdx], yrM = [], yrL = [], active = m === model;
      for (var j = 0; j < k.length; j++) {
        yrM.push(sy2(c2.g, ms.p[j] / cSnap.p[j]));
        yrL.push(sy2(c2.g, ms.lin[j] / cSnap.lin[j]));
      }
      c2.linPaths[m].setAttribute('d', linePath(xs2, yrL));
      c2.linPaths[m].setAttribute('stroke-width', active ? '1.8' : '1.35');
      c2.linPaths[m].setAttribute('opacity', active ? '0.92' : '0.62');
      c2.measPaths[m].setAttribute('d', linePath(xs2, yrM));
      c2.measPaths[m].setAttribute('stroke-width', active ? '2.7' : '1.75');
      c2.measPaths[m].setAttribute('opacity', active ? '1' : '0.84');
    });
    // Ensure active model draws cleanly on top
    c2.linG.appendChild(c2.linPaths[model]);
    c2.measG.appendChild(c2.measPaths[model]);

    renderLegends();
    renderOverlay();
    updateReadout();
  }

  function renderOverlay() {
    if (!D || !c1 || !c2) return;
    if (hoverIdx === null) {
      setHidden(c1.xhair, true); setHidden(c1.dotC, true); setHidden(c1.dotW, true);
      setHidden(c2.xhair, true);
      MODELS.forEach(function (m) { setHidden(c2.dots[m], true); });
      return;
    }
    var i = hoverIdx, kv = D.cdm.k[i], cSnap = D.cdm.snaps[snapIdx], wSnap = D[model].snaps[snapIdx];
    var x1 = sx(c1.g, kv).toFixed(1), x2 = sx(c2.g, kv).toFixed(1);

    c1.xhair.setAttribute('x1', x1); c1.xhair.setAttribute('x2', x1); setHidden(c1.xhair, false);
    var d2C = delta2(kv, cSnap.p[i]), d2W = delta2(kv, wSnap.p[i]);
    if (d2C >= Y1MIN && d2C <= Y1MAX) {
      c1.dotC.setAttribute('cx', x1); c1.dotC.setAttribute('cy', sy1(c1.g, d2C).toFixed(1)); setHidden(c1.dotC, false);
    } else setHidden(c1.dotC, true);

    c1.dotW.setAttribute('fill', META[model].color);
    if (d2W >= Y1MIN && d2W <= Y1MAX) {
      c1.dotW.setAttribute('cx', x1); c1.dotW.setAttribute('cy', sy1(c1.g, d2W).toFixed(1)); setHidden(c1.dotW, false);
    } else setHidden(c1.dotW, true);

    c2.xhair.setAttribute('x1', x2); c2.xhair.setAttribute('x2', x2); setHidden(c2.xhair, false);
    MODELS.forEach(function (m) {
      var r = D[m].snaps[snapIdx].p[i] / cSnap.p[i], dot = c2.dots[m];
      if (r >= Y2MIN && r <= Y2MAX) {
        dot.setAttribute('cx', x2);
        dot.setAttribute('cy', sy2(c2.g, r).toFixed(1));
        dot.setAttribute('r', m === model ? '4.6' : '3.6');
        setHidden(dot, false);
      } else {
        setHidden(dot, true);
      }
    });
  }

  function updateReadout() {
    if (!D) return;
    var cSnap = D.cdm.snaps[snapIdx], a = cSnap.a, z = 1 / a - 1, t = cosmicTimeGyr(a);
    if (hoverIdx === null) {
      readEl.innerHTML =
        '<b>a = ' + fmtA(a) + '</b> · z = ' + z.toFixed(2) + ' · ' + fmtT(t) +
        ' · Chart 1: <b>' + META[model].html + '</b> · ' +
        '<span class="pk-rk">Hover or tap either chart to inspect k, scale 2π/k, Δ²(k) and P<sub>wdm</sub>/P<sub>cdm</sub>.</span>';
      return;
    }
    var i = hoverIdx, kv = D.cdm.k[i], lam = 2 * Math.PI / kv;
    var wSnap = D[model].snaps[snapIdx], shot2 = 2 * D.cdm.shot;
    var lowShot = cSnap.p[i] < shot2 || wSnap.p[i] < shot2;
    var r3000 = D.wdm3000.snaps[snapIdx].p[i] / cSnap.p[i], r3000L = D.wdm3000.snaps[snapIdx].lin[i] / cSnap.lin[i];
    var r1000 = D.wdm1000.snaps[snapIdx].p[i] / cSnap.p[i], r1000L = D.wdm1000.snaps[snapIdx].lin[i] / cSnap.lin[i];
    var r300  = D.wdm300.snaps[snapIdx].p[i]  / cSnap.p[i], r300L  = D.wdm300.snaps[snapIdx].lin[i]  / cSnap.lin[i];

    readEl.innerHTML =
      '<div class="pk-rtop">' +
        '<span><span class="pk-rk">k</span> <b>' + fmtK(kv) + '</b> h/Mpc</span>' +
        '<span><span class="pk-rk">scale 2π/k</span> <b>' + fmtLam(lam) + '</b> h⁻¹Mpc</span>' +
        (lowShot ? '<span class="pk-shot-flag">P &lt; 2× shot</span>' : '') +
        (pinned ? '<button type="button" class="pk-clear" id="pk-clear">Clear</button>' : '') +
      '</div>' +
      '<div class="pk-rgrid">' +
        '<div class="pk-rrow">' +
          '<span class="cdm">Δ² CDM <b>' + fmtPow(delta2(kv, cSnap.p[i])) + '</b> <span class="pk-rk">(lin ' + fmtPow(delta2(kv, cSnap.lin[i])) + ')</span></span>' +
          '<span style="color:' + META[model].color + '">' + META[model].html + ' <b>' + fmtPow(delta2(kv, wSnap.p[i])) + '</b> <span class="pk-rk">(lin ' + fmtPow(delta2(kv, wSnap.lin[i])) + ')</span></span>' +
        '</div>' +
        '<div class="pk-rrow">' +
          '<span class="pk-rk">P<sub>wdm</sub>/P<sub>cdm</sub>:</span>' +
          '<span style="color:var(--pk-w3000)">3000 <b>' + fmtRat(r3000) + '</b> <span class="pk-rk">(lin ' + fmtRat(r3000L) + ')</span></span>' +
          '<span style="color:var(--pk-w1000)">1000 <b>' + fmtRat(r1000) + '</b> <span class="pk-rk">(lin ' + fmtRat(r1000L) + ')</span></span>' +
          '<span style="color:var(--pk-w300)">300 <b>' + fmtRat(r300) + '</b> <span class="pk-rk">(lin ' + fmtRat(r300L) + ')</span></span>' +
        '</div>' +
      '</div>';
  }

  function setPlayUI(on) {
    playBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
    playBtn.setAttribute('aria-label', on ? 'Pause time evolution' : 'Play time evolution');
    playIcon.innerHTML = on
      ? '<rect x="6.5" y="5.5" width="4" height="13" rx="1"/><rect x="13.5" y="5.5" width="4" height="13" rx="1"/>'
      : '<path d="M8 5.5v13l11-6.5z"/>';
    readEl.setAttribute('aria-live', on ? 'off' : 'polite');
  }

  function stopPlay() {
    if (!playing) return;
    playing = false;
    cancelAnimationFrame(rafId);
    rafId = 0;
    clearTimeout(stepTimer);
    stepTimer = 0;
    setPlayUI(false);
    updateReadout();
  }

  function startPlay() {
    if (!D || !visible) return;
    if (snapIdx >= D.cdm.snaps.length - 1) {
      snapIdx = 0;
      renderCurves();
    }
    playing = true;
    setPlayUI(true);
    var last = performance.now();
    var stepDelay = function (idx) {
      if (RM.matches) return 450;
      return idx === 0 ? 520 : 210;
    };
    function tick(now) {
      if (!playing || !visible || document.hidden) { stopPlay(); return; }
      if (now - last >= stepDelay(snapIdx)) {
        last = now;
        if (snapIdx < D.cdm.snaps.length - 1) {
          snapIdx += 1;
          renderCurves();
        }
        if (snapIdx >= D.cdm.snaps.length - 1) {
          stopPlay();
          return;
        }
      }
      rafId = requestAnimationFrame(tick);
    }
    rafId = requestAnimationFrame(tick);
  }

  function togglePlay() {
    if (playing) stopPlay(); else startPlay();
  }

  // Controls
  modelSeg.addEventListener('click', function (e) {
    var b = e.target.closest('button'); if (!b) return;
    var next = b.getAttribute('data-m');
    if (!META[next] || next === model) return;
    model = next;
    [].forEach.call(modelSeg.querySelectorAll('button'), function (x) { x.setAttribute('aria-pressed', x === b); });
    if (D) renderCurves();
  });

  scrub.addEventListener('input', function () {
    stopPlay();
    if (!D) return;
    snapIdx = clamp(+scrub.value, 0, D.cdm.snaps.length - 1);
    renderCurves();
  });

  prevBtn.addEventListener('click', function () {
    stopPlay();
    if (!D || snapIdx <= 0) return;
    snapIdx -= 1;
    renderCurves();
  });

  nextBtn.addEventListener('click', function () {
    stopPlay();
    if (!D || snapIdx >= D.cdm.snaps.length - 1) return;
    snapIdx += 1;
    renderCurves();
  });

  playBtn.addEventListener('click', togglePlay);

  readEl.addEventListener('click', function (e) {
    if (e.target.closest('#pk-clear')) {
      hoverIdx = null; pinned = false;
      renderOverlay(); updateReadout();
    }
  });

  var lastW1 = 0, lastW2 = 0;
  function layout() {
    if (!D) return;
    var w1 = Math.floor(host1.clientWidth), w2 = Math.floor(host2.clientWidth);
    if (!w1 && !w2) return;
    if (w1 !== lastW1 || !c1) { lastW1 = w1; buildChart1(); }
    if (w2 !== lastW2 || !c2) { lastW2 = w2; buildChart2(); }
    renderCurves();
  }

  if ('ResizeObserver' in window) {
    new ResizeObserver(layout).observe(stage);
  } else {
    window.addEventListener('resize', layout);
  }

  function load() {
    fetch('assets/bb/pk384.json')
      .then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(function (d) {
        D = d;
        snapIdx = D.cdm.snaps.length - 1;
        scrub.max = D.cdm.snaps.length - 1;
        buildChart1();
        buildChart2();
        lastW1 = Math.floor(host1.clientWidth);
        lastW2 = Math.floor(host2.clientWidth);
        renderCurves();
      })
      .catch(function () {
        var msg = '<p class="err">The power-spectrum data could not be loaded.</p>';
        host1.innerHTML = msg; host2.innerHTML = msg;
        readEl.textContent = 'Power-spectrum data unavailable.';
      });
  }

  if ('IntersectionObserver' in window) {
    var started = false;
    new IntersectionObserver(function (es) {
      if (es[0].isIntersecting && !started) { started = true; load(); }
    }, { rootMargin: '500px 0px' }).observe(stage);
    new IntersectionObserver(function (es) {
      visible = es[0].isIntersecting;
      if (!visible) stopPlay();
    }, { threshold: 0.05 }).observe(stage);
  } else {
    load();
  }

  document.addEventListener('visibilitychange', function () {
    if (document.hidden) stopPlay();
  });
})();