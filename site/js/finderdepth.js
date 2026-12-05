/* Be the halo finder: interactive post-hoc threshold explorer on 6 matched 384^3/L40 pairs (M_hm 3000, a = 1).
   Data: assets/bb/depth384.json and close-up images assets/bb/cut_<k>_cdm.jpg, cut_<k>_wdm3000.jpg. */
(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };
  var stage = $('fd-stage');
  if (!stage) return;

  var NS = 'http://www.w3.org/2000/svg';
  var NHM = 10125;
  var THR_MIN = 20;
  var THR_MAX = 2000;
  var SVG_SIZE = 640;
  var PULL_FRAC = 0.48;
  var TICKS = [20, 50, 100, 200, 500, 2000];
  var PIPE_THRS = [500, 200, 100, 50, 20];
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var clamp = function (v, a, b) { return Math.max(a, Math.min(b, v)); };
  var fmt = function (v, d) { return (+v).toFixed(d == null ? 4 : d); };
  var intFmt = function (v) { return Math.round(v).toLocaleString('en-US'); };
  var fmtDepth = function (d) { return d >= 100 ? d.toFixed(0) : d >= 10 ? d.toFixed(1) : d.toFixed(2); };
  function sci(m) {
    if (m <= 0) return '0';
    var e = Math.floor(Math.log10(m)), f = m / Math.pow(10, e);
    var sup = String(e).split('').map(function (c) { return c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]; }).join('');
    return f.toFixed(2) + '×10' + sup;
  }
  function el(tag, attrs, text) {
    var n = document.createElementNS(NS, tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (text != null) n.textContent = text;
    return n;
  }
  function uToThr(u) { return clamp(Math.round(THR_MIN * Math.pow(THR_MAX / THR_MIN, u / 1000)), THR_MIN, THR_MAX); }
  function thrToU(t) { return clamp(Math.round(1000 * Math.log(t / THR_MIN) / Math.log(THR_MAX / THR_MIN)), 0, 1000); }

  var D = null;
  var curIdx = 0;
  var nThr = THR_MIN;
  var started = false;
  var visible = true;
  var rafId = 0;
  var lastT = 0;
  var liveTimer = 0;

  var models = {
    cdm: {
      plate: $('fd-plate-cdm'), img: $('fd-img-cdm'), svg: $('fd-svg-cdm'),
      badge: $('fd-badge-cdm'), tip: $('fd-tip-cdm'), scaleBar: $('fd-scale-c'),
      bar: $('fd-bar-cdm'), shareEl: $('fd-share-cdm'), cntEl: $('fd-cnt-cdm'),
      color: '#9CCBFF', name: 'CDM', sats: [], cen: [320, 320], pulse: null, pulseV: 0
    },
    wdm: {
      plate: $('fd-plate-wdm'), img: $('fd-img-wdm'), svg: $('fd-svg-wdm'),
      badge: $('fd-badge-wdm'), tip: $('fd-tip-wdm'), scaleBar: $('fd-scale-w'),
      bar: $('fd-bar-wdm'), shareEl: $('fd-share-wdm'), cntEl: $('fd-cnt-wdm'),
      color: '#FFB877', name: 'WDM', sats: [], cen: [320, 320], pulse: null, pulseV: 0
    }
  };

  var pairsHost = $('fd-pairs');
  var slider = $('fd-thr');
  var thrOut = $('fd-thr-out');
  var depthOut = $('fd-depth-out');
  var ticksHost = $('fd-ticks');
  var ratioEl = $('fd-ratio');
  var ratioDeltaEl = $('fd-ratio-delta');
  var formulaEl = $('fd-formula');
  var sparkHost = $('fd-spark');
  var sparkCurEl = $('fd-spark-cur');
  var liveEl = $('fd-live');

  var sparkState = null;

  // ---------- threshold math
  function modelStats(m, thr) {
    var added = 0, seen = 0, total = m.sats.length;
    for (var i = 0; i < total; i++) {
      var nb = m.sats[i][3];
      if (nb < thr) added += nb;
      else seen++;
    }
    var excl = m.excl + added;
    var sub = m.incl - excl;
    return {
      excl: excl, added: added, sub: sub,
      share: excl / m.n_fof,
      seen: seen, merged: total - seen, total: total
    };
  }
  function pairRatio(pair, thr) {
    var c = modelStats(pair.cdm, thr), w = modelStats(pair.wdm, thr);
    return { c: c, w: w, r: w.share / c.share };
  }

  // ---------- plate SVG construction
  function toX(dx) { return (dx / D.cut_width + 0.5) * SVG_SIZE; }
  function toY(dy) { return (0.5 - dy / D.cut_width) * SVG_SIZE; }
  function toR(mpc) { return (mpc / D.cut_width) * SVG_SIZE; }

  function showTip(key, sat, cx, cy) {
    var M = models[key], tip = M.tip, mp = D.mp_msun_h;
    var isSub = sat.nb >= nThr;
    var dist = Math.hypot(sat.dx - sat.cDx, sat.dy - sat.cDy);
    tip.innerHTML =
      '<b style="color:' + (isSub ? '#5DF2D6' : '#B4BFD4') + '">' +
      (isSub ? 'Subtracted (≥ n_thr)' : 'Merged into central (< n_thr)') + '</b><br>' +
      '<span class="fd-tk">bound particles</span> ' + intFmt(sat.nb) + '<br>' +
      '<span class="fd-tk">subhalo mass</span> ' + sci(sat.nb * mp) + ' h⁻¹M☉<br>' +
      '<span class="fd-tk">offset from central</span> ' + dist.toFixed(2) + ' h⁻¹Mpc';
    tip.hidden = false;
    var pw = M.plate.clientWidth, ph = M.plate.clientHeight;
    var px = cx / SVG_SIZE * pw, py = cy / SVG_SIZE * ph;
    var tw = tip.offsetWidth, th = tip.offsetHeight;
    tip.style.left = clamp(px + 12, 8, pw - tw - 8) + 'px';
    tip.style.top = clamp(py - th - 10, 8, ph - th - 8) + 'px';
  }
  function hideTips() { models.cdm.tip.hidden = true; models.wdm.tip.hidden = true; }

  function buildPlate(key, pair) {
    var M = models[key];
    var m = pair[key];
    var svg = M.svg;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    M.tip.hidden = true;

    var half = D.cut_width / 2;
    var cx0 = toX(m.central[0]), cy0 = toY(m.central[1]), r200 = toR(m.r200c);
    M.cen = [cx0, cy0];
    M.pulseV = 0;

    var gWake = el('g');
    var gRef = el('g');
    var gSats = el('g');
    var gLbls = el('g');
    var gHits = el('g');
    svg.appendChild(gWake);
    svg.appendChild(gRef);
    svg.appendChild(gSats);
    svg.appendChild(gLbls);
    svg.appendChild(gHits);

    // r200c dashed circle + label around this model's central
    gRef.appendChild(el('circle', {
      cx: cx0.toFixed(2), cy: cy0.toFixed(2), r: r200.toFixed(2),
      fill: 'none', stroke: 'rgba(241,244,250,0.68)', 'stroke-width': 1.6, 'stroke-dasharray': '6 5'
    }));
    var r2y = clamp(cy0 - r200 - 6, 42, SVG_SIZE - 20);
    gRef.appendChild(el('text', {
      x: cx0.toFixed(2), y: r2y.toFixed(2), 'text-anchor': 'middle', class: 'fd-cen-lbl', opacity: '0.85'
    }, 'r₂₀₀c'));

    // merge pulse halo & central crosshair marker
    M.pulse = el('circle', {
      cx: cx0.toFixed(2), cy: cy0.toFixed(2), r: 10,
      fill: 'none', stroke: M.color, 'stroke-width': 2.2, opacity: 0
    });
    gRef.appendChild(M.pulse);
    var arm = 10, gap = 3.5;
    var crossD = 'M' + (cx0 - arm) + ',' + cy0 + 'H' + (cx0 - gap) +
      'M' + (cx0 + gap) + ',' + cy0 + 'H' + (cx0 + arm) +
      'M' + cx0 + ',' + (cy0 - arm) + 'V' + (cy0 - gap) +
      'M' + cx0 + ',' + (cy0 + gap) + 'V' + (cy0 + arm);
    gRef.appendChild(el('path', { d: crossD, stroke: 'rgba(5,7,12,0.9)', 'stroke-width': 4.2, 'stroke-linecap': 'round' }));
    gRef.appendChild(el('path', { d: crossD, stroke: M.color, 'stroke-width': 2.0, 'stroke-linecap': 'round' }));
    gRef.appendChild(el('circle', { cx: cx0.toFixed(2), cy: cy0.toFixed(2), r: 2.8, fill: M.color, stroke: 'rgba(5,7,12,0.9)', 'stroke-width': 1.5 }));
    gRef.appendChild(el('text', {
      x: cx0.toFixed(2), y: clamp(cy0 + 23, 40, SVG_SIZE - 14).toFixed(2),
      'text-anchor': 'middle', class: 'fd-cen-lbl', style: 'fill:' + M.color
    }, 'central'));

    // satellites inside the 3 Mpc frame, sorted largest-first visually (hits get smallest-on-top)
    var sats = [];
    m.sats.forEach(function (s) {
      var dx = s[0], dy = s[1], nb = s[3];
      if (Math.abs(dx) > half || Math.abs(dy) > half) return;
      sats.push({
        dx: dx, dy: dy, nb: nb, cDx: m.central[0], cDy: m.central[1],
        sx: toX(dx), sy: toY(dy), r: 1.55 * Math.cbrt(nb),
        p: nb >= nThr ? 0 : 1, target: nb >= nThr ? 0 : 1
      });
    });
    sats.sort(function (a, b) { return b.nb - a.nb; });

    sats.forEach(function (sat) {
      sat.wake = el('line', {
        x1: sat.sx.toFixed(2), y1: sat.sy.toFixed(2), x2: sat.sx.toFixed(2), y2: sat.sy.toFixed(2),
        stroke: '#B4BFD4', 'stroke-width': 1.2, 'stroke-dasharray': '3 3', opacity: 0
      });
      sat.caseC = el('circle', {
        cx: sat.sx.toFixed(2), cy: sat.sy.toFixed(2), r: sat.r.toFixed(2),
        fill: 'none', stroke: 'rgba(5,7,12,0.88)', 'stroke-width': 4.4
      });
      sat.ring = el('circle', {
        cx: sat.sx.toFixed(2), cy: sat.sy.toFixed(2), r: sat.r.toFixed(2),
        fill: 'rgba(93,242,214,0.10)', stroke: '#5DF2D6', 'stroke-width': 2.2
      });
      sat.lbl = el('text', { class: 'fd-sub-lbl', visibility: 'hidden' }, 'subtracted');
      sat.hit = el('circle', {
        cx: sat.sx.toFixed(2), cy: sat.sy.toFixed(2), r: Math.max(sat.r + 7, 15).toFixed(2),
        class: 'fd-hit'
      });
      sat.hit.addEventListener('pointerenter', function (e) {
        if (e.pointerType === 'touch') return;
        var cur = satCurPos(M, sat);
        showTip(key, sat, cur[0], cur[1]);
      });
      sat.hit.addEventListener('pointerleave', function (e) {
        if (e.pointerType !== 'touch') M.tip.hidden = true;
      });
      sat.hit.addEventListener('click', function (e) {
        e.stopPropagation();
        var cur = satCurPos(M, sat);
        showTip(key, sat, cur[0], cur[1]);
      });

      gWake.appendChild(sat.wake);
      gSats.appendChild(sat.caseC);
      gSats.appendChild(sat.ring);
      gLbls.appendChild(sat.lbl);
      gHits.appendChild(sat.hit);
    });

    M.sats = sats;
    layoutSubLabels(key);
    paintModelSats(key);
  }

  function satCurPos(M, sat) {
    return [
      sat.sx + (M.cen[0] - sat.sx) * PULL_FRAC * sat.p,
      sat.sy + (M.cen[1] - sat.sy) * PULL_FRAC * sat.p
    ];
  }

  // Place 'subtracted' labels cleanly without colliding with HUD corners, central, or other labels
  function layoutSubLabels(key) {
    var M = models[key], sats = M.sats, cx0 = M.cen[0], cy0 = M.cen[1];
    var LW = 104, LH = 18;
    var placed = [
      [0, 0, 140, 42],                 // top-left tag
      [SVG_SIZE - 165, 0, SVG_SIZE, 42], // top-right badge
      [0, SVG_SIZE - 42, 135, SVG_SIZE], // bottom-left scalebar
      [cx0 - 34, cy0 - 16, cx0 + 34, cy0 + 28] // central label
    ];
    function hitsAny(b) {
      if (b[0] < 8 || b[2] > SVG_SIZE - 8 || b[1] < 36 || b[3] > SVG_SIZE - 10) return true;
      for (var j = 0; j < placed.length; j++) {
        var o = placed[j];
        if (b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1]) return true;
      }
      return false;
    }

    for (var i = 0; i < sats.length; i++) {
      var s = sats[i];
      if (s.target !== 0) { s.lbl.setAttribute('visibility', 'hidden'); continue; }
      var gap = s.r + 6;
      var cands = [
        { x: s.sx + gap, y: s.sy + 5, anc: 'start', box: [s.sx + gap, s.sy - 11, s.sx + gap + LW, s.sy + 7] },
        { x: s.sx, y: s.sy - gap - 2, anc: 'middle', box: [s.sx - LW / 2, s.sy - gap - LH, s.sx + LW / 2, s.sy - gap] },
        { x: s.sx - gap, y: s.sy + 5, anc: 'end', box: [s.sx - gap - LW, s.sy - 11, s.sx - gap, s.sy + 7] },
        { x: s.sx, y: s.sy + gap + 14, anc: 'middle', box: [s.sx - LW / 2, s.sy + gap, s.sx + LW / 2, s.sy + gap + LH] }
      ];
      var chosen = null;
      for (var c = 0; c < cands.length; c++) {
        if (!hitsAny(cands[c].box)) { chosen = cands[c]; break; }
      }
      if (chosen) {
        placed.push(chosen.box);
        s.lbl.setAttribute('x', chosen.x.toFixed(1));
        s.lbl.setAttribute('y', chosen.y.toFixed(1));
        s.lbl.setAttribute('text-anchor', chosen.anc);
        s.lbl.setAttribute('visibility', 'visible');
      } else {
        s.lbl.setAttribute('visibility', 'hidden');
      }
    }
  }

  function paintModelSats(key) {
    var M = models[key], sats = M.sats, cx0 = M.cen[0], cy0 = M.cen[1];
    for (var i = 0; i < sats.length; i++) {
      var s = sats[i], p = s.p;
      var x = s.sx + (cx0 - s.sx) * PULL_FRAC * p;
      var y = s.sy + (cy0 - s.sy) * PULL_FRAC * p;
      var r = Math.max(2.6, s.r * (1 - 0.28 * p));
      var cr = Math.round(93 + (168 - 93) * p);
      var cg = Math.round(242 + (178 - 242) * p);
      var cb = Math.round(214 + (198 - 214) * p);
      var op = 0.96 - 0.70 * p;
      var fillOp = Math.max(0, 0.11 * (1 - p));

      s.caseC.setAttribute('cx', x.toFixed(2));
      s.caseC.setAttribute('cy', y.toFixed(2));
      s.caseC.setAttribute('r', r.toFixed(2));
      s.caseC.setAttribute('opacity', (0.9 * (1 - 0.55 * p)).toFixed(3));

      s.ring.setAttribute('cx', x.toFixed(2));
      s.ring.setAttribute('cy', y.toFixed(2));
      s.ring.setAttribute('r', r.toFixed(2));
      s.ring.setAttribute('stroke', 'rgb(' + cr + ',' + cg + ',' + cb + ')');
      s.ring.setAttribute('stroke-opacity', op.toFixed(3));
      s.ring.setAttribute('stroke-width', (2.2 - 0.7 * p).toFixed(2));
      s.ring.setAttribute('fill', 'rgba(93,242,214,' + fillOp.toFixed(3) + ')');
      if (p > 0.35) s.ring.setAttribute('stroke-dasharray', '4 3');
      else s.ring.removeAttribute('stroke-dasharray');

      s.hit.setAttribute('cx', x.toFixed(2));
      s.hit.setAttribute('cy', y.toFixed(2));

      if (p > 0.01) {
        s.wake.setAttribute('x2', x.toFixed(2));
        s.wake.setAttribute('y2', y.toFixed(2));
        s.wake.setAttribute('opacity', (0.26 * p).toFixed(3));
      } else {
        s.wake.setAttribute('opacity', '0');
      }
    }
    if (M.pulse) {
      if (M.pulseV > 0.01) {
        M.pulse.setAttribute('r', (10 + 26 * (1 - M.pulseV)).toFixed(1));
        M.pulse.setAttribute('opacity', (0.65 * M.pulseV).toFixed(3));
      } else {
        M.pulse.setAttribute('opacity', '0');
      }
    }
  }

  function stepAnim(t) {
    rafId = 0;
    if (!visible) { lastT = 0; return; }
    var dt = lastT ? Math.min(0.05, (t - lastT) / 1000) : 0.016;
    lastT = t;
    var alpha = 1 - Math.exp(-dt * 14);
    var moving = false;

    ['cdm', 'wdm'].forEach(function (key) {
      var M = models[key];
      var sats = M.sats;
      for (var i = 0; i < sats.length; i++) {
        var s = sats[i];
        var d = s.target - s.p;
        if (Math.abs(d) > 0.003) {
          s.p += d * alpha;
          moving = true;
        } else {
          s.p = s.target;
        }
      }
      if (M.pulseV > 0.01) {
        M.pulseV = Math.max(0, M.pulseV - dt * 2.8);
        moving = true;
      } else {
        M.pulseV = 0;
      }
      paintModelSats(key);
    });

    if (moving && !document.hidden) rafId = requestAnimationFrame(stepAnim);
    else lastT = 0;
  }

  function kickoffAnim() {
    if (reduce || !visible) {
      ['cdm', 'wdm'].forEach(function (key) {
        var M = models[key];
        M.sats.forEach(function (s) { s.p = s.target; });
        M.pulseV = 0;
        paintModelSats(key);
      });
      return;
    }
    if (!rafId) rafId = requestAnimationFrame(stepAnim);
  }

  // ---------- sparkline (r vs depth, step function + pipeline ticks)
  function buildSparkline(pair) {
    while (sparkHost.firstChild) sparkHost.removeChild(sparkHost.firstChild);
    var W = 360, H = 152, ML = 44, MR = 14, MT = 16, MB = 30;
    var PW = W - ML - MR, PH = H - MT - MB;
    var dMin = NHM / THR_MAX; // 5.0625
    var dMax = NHM / THR_MIN; // 506.25
    var logSpan = Math.log10(dMax / dMin); // 2

    function xOfD(d) { return ML + (Math.log10(d / dMin) / logSpan) * PW; }

    // exact step breakpoints in (THR_MIN, THR_MAX)
    var breaks = {};
    pair.cdm.sats.concat(pair.wdm.sats).forEach(function (s) {
      if (s[3] > THR_MIN && s[3] < THR_MAX) breaks[s[3]] = true;
    });
    var sortedBreaks = Object.keys(breaks).map(Number).sort(function (a, b) { return b - a; }); // descending n_thr

    var pts = [];
    var rCur = pairRatio(pair, THR_MAX).r;
    pts.push([dMin, rCur]);
    var allR = [rCur, pair.pipeline_native20];
    PIPE_THRS.forEach(function (t) { if (t !== 20 && pair.pipeline_posthoc[t] != null) allR.push(pair.pipeline_posthoc[t]); });

    sortedBreaks.forEach(function (s) {
      var dStep = NHM / (s + 0.5);
      pts.push([dStep, rCur]);
      rCur = pairRatio(pair, s).r;
      pts.push([dStep, rCur]);
      allR.push(rCur);
    });
    pts.push([dMax, pairRatio(pair, THR_MIN).r]);
    allR.push(pairRatio(pair, THR_MIN).r);

    var rMin = Math.min.apply(null, allR), rMax = Math.max.apply(null, allR);
    var includeOne = (rMin >= 0.94 && rMin <= 1.04) || (rMax >= 0.96 && rMax <= 1.06);
    if (includeOne) { rMin = Math.min(rMin, 1); rMax = Math.max(rMax, 1); }
    var span = Math.max(0.035, rMax - rMin);
    var yLo = rMin - span * 0.16, yHi = rMax + span * 0.18;
    function yOfR(r) { return MT + (1 - (r - yLo) / (yHi - yLo)) * PH; }

    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H });

    // horizontal grid ticks (3 lines)
    var gGrid = el('g', { class: 'grid' });
    var yTicks = [yLo + (yHi - yLo) * 0.14, (yLo + yHi) / 2, yHi - (yHi - yLo) * 0.14];
    yTicks.forEach(function (yv) {
      var yy = yOfR(yv);
      gGrid.appendChild(el('line', { x1: ML, y1: yy.toFixed(1), x2: W - MR, y2: yy.toFixed(1) }));
      svg.appendChild(el('text', { x: ML - 6, y: (yy + 3.5).toFixed(1), 'text-anchor': 'end', class: 'fd-sp-lbl' }, fmt(yv, 2)));
    });
    svg.appendChild(gGrid);

    // r = 1 reference line if inside plot
    if (1 >= yLo && 1 <= yHi) {
      var y1 = yOfR(1);
      svg.appendChild(el('line', { x1: ML, y1: y1.toFixed(1), x2: W - MR, y2: y1.toFixed(1), class: 'ref' }));
      svg.appendChild(el('text', { x: W - MR, y: (y1 - 4).toFixed(1), 'text-anchor': 'end', class: 'fd-sp-lbl' }, 'r = 1'));
    }

    // baseline axis
    svg.appendChild(el('line', { x1: ML, y1: MT + PH, x2: W - MR, y2: MT + PH, stroke: 'var(--border-ui)', 'stroke-width': 1 }));

    // step path
    var dStr = pts.map(function (pt, idx) {
      return (idx ? 'L' : 'M') + xOfD(pt[0]).toFixed(1) + ',' + yOfR(pt[1]).toFixed(1);
    }).join('');
    svg.appendChild(el('path', { d: dStr, fill: 'none', stroke: 'var(--s2d)', 'stroke-width': 2.2, 'stroke-linejoin': 'round' }));

    // x-axis ticks at pipeline thresholds (plus shallow end 2000)
    [2000, 500, 200, 100, 50, 20].forEach(function (t) {
      var dep = NHM / t, xx = xOfD(dep);
      svg.appendChild(el('line', { x1: xx.toFixed(1), y1: MT + PH, x2: xx.toFixed(1), y2: MT + PH + 4, stroke: 'var(--border-ui)' }));
      var lbl = t === 2000 ? '5' : fmtDepth(dep);
      var anc = t === 2000 ? 'start' : t === 20 ? 'end' : 'middle';
      svg.appendChild(el('text', { x: xx.toFixed(1), y: MT + PH + 15, 'text-anchor': anc, class: 'fd-sp-lbl' }, lbl));
    });
    svg.appendChild(el('text', { x: ML + PW / 2, y: H - 2, 'text-anchor': 'middle', class: 'fd-sp-axis' }, 'shallow ← depth N_hm / n_thr → deep'));

    // pipeline markers on the curve (clickable)
    PIPE_THRS.forEach(function (t) {
      var val = t === 20 ? pair.pipeline_native20 : pair.pipeline_posthoc[t];
      if (val == null) return;
      var dep = NHM / t, xx = xOfD(dep), yy = yOfR(val);
      var isProd = t === 20;
      var g = el('g', {
        class: 'fd-sp-pt', tabindex: '0', role: 'button',
        'aria-label': (isProd ? 'Production ' : 'Pipeline post-hoc ') + 'n_thr = ' + t + ', depth ' + fmtDepth(dep) + ', r = ' + fmt(val)
      });
      g.appendChild(el('circle', {
        cx: xx.toFixed(1), cy: yy.toFixed(1), r: isProd ? 4.4 : 3.2,
        fill: isProd ? 'var(--wdm)' : 'var(--bg-elev)',
        stroke: isProd ? 'var(--bg-elev)' : 'var(--ink-2)',
        'stroke-width': isProd ? 1.8 : 1.7
      }));
      if (isProd) {
        g.appendChild(el('text', {
          x: (xx - 6).toFixed(1), y: (yy - 8).toFixed(1), 'text-anchor': 'end',
          class: 'fd-sp-lbl', style: 'fill:var(--wdm)'
        }, 'prod'));
      }
      g.appendChild(el('circle', { cx: xx.toFixed(1), cy: yy.toFixed(1), r: 11, fill: 'transparent' }));
      g.appendChild(el('title', null, (isProd ? 'Production' : 'Post-hoc') + ' n_thr=' + t + ' (depth ' + fmtDepth(dep) + '): r = ' + fmt(val)));
      g.addEventListener('click', function () { setThreshold(t, true); });
      g.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setThreshold(t, true); }
      });
      svg.appendChild(g);
    });

    // current riding cursor
    var curGuide = el('line', { x1: ML, y1: MT, x2: ML, y2: MT + PH, stroke: 'var(--depth)', 'stroke-width': 1, 'stroke-dasharray': '3 3', opacity: '0.75' });
    var curHalo = el('circle', { cx: ML, cy: MT, r: 7.5, fill: 'var(--depth)', opacity: '0.24' });
    var curDot = el('circle', { cx: ML, cy: MT, r: 4.8, fill: 'var(--depth)', stroke: 'var(--bg-elev)', 'stroke-width': 2 });
    svg.appendChild(curGuide);
    svg.appendChild(curHalo);
    svg.appendChild(curDot);

    sparkHost.appendChild(svg);
    sparkState = { xOfD: xOfD, yOfR: yOfR, curGuide: curGuide, curHalo: curHalo, curDot: curDot };
    sparkHost.setAttribute('aria-label',
      'Sparkline of double ratio r versus finder depth for ' + pair.label +
      ' (pair ' + pair.pair + '). Production value at n_thr = 20 is ' + fmt(pair.pipeline_native20) + '.');
  }

  function updateSparkCursor(depth, r) {
    if (!sparkState) return;
    var xx = sparkState.xOfD(depth).toFixed(1), yy = sparkState.yOfR(r).toFixed(1);
    sparkState.curGuide.setAttribute('x1', xx);
    sparkState.curGuide.setAttribute('x2', xx);
    sparkState.curHalo.setAttribute('cx', xx);
    sparkState.curHalo.setAttribute('cy', yy);
    sparkState.curDot.setAttribute('cx', xx);
    sparkState.curDot.setAttribute('cy', yy);
    sparkCurEl.textContent = 'depth ' + fmtDepth(depth) + ' · r ' + fmt(r);
  }

  // ---------- UI updates
  function updateNumbers(immediateLive) {
    var pair = D.pairs[curIdx];
    var depth = NHM / nThr;
    var res = pairRatio(pair, nThr);
    var depStr = fmtDepth(depth);

    thrOut.textContent = 'n_thr = ' + intFmt(nThr) + ' particles';
    depthOut.textContent = 'depth = ' + depStr;

    // highlight active tick button
    [].forEach.call(ticksHost.querySelectorAll('button'), function (b) {
      b.setAttribute('aria-pressed', +b.getAttribute('data-t') === nThr);
    });

    // update per-model bars, counts, plate badges & aria-labels
    [['cdm', res.c], ['wdm', res.w]].forEach(function (entry) {
      var key = entry[0], st = entry[1], M = models[key], m = pair[key];
      var pNat = (m.excl / m.n_fof * 100).toFixed(3) + '%';
      var pAdd = (st.added / m.n_fof * 100).toFixed(3) + '%';
      var pSub = (st.sub / m.n_fof * 100).toFixed(3) + '%';
      var pMark = (st.share * 100).toFixed(3) + '%';

      var segs = M.bar.children;
      segs[0].style.width = pNat;
      segs[1].style.width = pAdd;
      segs[2].style.width = pSub;
      segs[3].style.left = pMark;

      M.shareEl.textContent = fmt(st.share) + ' (' + intFmt(st.excl) + ' / ' + intFmt(m.n_fof) + ')';
      M.cntEl.textContent = st.total ? (st.seen + ' / ' + st.total + ' seen · ' + st.merged + ' merged') : '0 satellites';
      M.badge.textContent = st.total ? (st.seen + ' / ' + st.total + ' seen') : '0 satellites';

      M.plate.setAttribute('aria-label',
        M.name + ' 3 by 3 h^-1 Mpc close-up for ' + pair.label + ' (pair ' + pair.pair + '). ' +
        st.seen + ' of ' + st.total + ' satellites are at or above threshold ' + nThr + ' and subtracted; ' +
        st.merged + ' merged into central. Exclusive share ' + fmt(st.share) + '.');
    });

    // double ratio & formula
    ratioEl.textContent = fmt(res.r);
    var delta = res.r - pair.pipeline_native20;
    ratioDeltaEl.textContent = nThr === 20
      ? 'production value'
      : (delta >= 0 ? '+' : '') + delta.toFixed(4) + ' vs prod (' + fmt(pair.pipeline_native20) + ')';
    formulaEl.innerHTML =
      '<span class="wdm">' + fmt(res.w.share) + '</span> / <span class="cdm">' + fmt(res.c.share) + '</span>';

    updateSparkCursor(depth, res.r);

    var liveMsg = pair.label + ' (pair ' + pair.pair + '): threshold ' + nThr +
      ' particles (depth ' + depStr + '). CDM sees ' + res.c.seen + ' of ' + res.c.total +
      ' satellites, share ' + fmt(res.c.share) + '; WDM sees ' + res.w.seen + ' of ' + res.w.total +
      ', share ' + fmt(res.w.share) + '. Double ratio r = ' + fmt(res.r) + '.';
    clearTimeout(liveTimer);
    if (immediateLive) liveEl.textContent = liveMsg;
    else liveTimer = setTimeout(function () { liveEl.textContent = liveMsg; }, 120);
  }

  function setThreshold(val, animate) {
    var next = clamp(Math.round(val), THR_MIN, THR_MAX);
    var changed = next !== nThr;
    nThr = next;

    var u = thrToU(nThr);
    slider.value = u;
    slider.style.setProperty('--p', (u / 10).toFixed(2) + '%');
    slider.setAttribute('aria-valuenow', u);
    slider.setAttribute('aria-valuetext', 'n_thr = ' + nThr + ' particles, depth ' + fmtDepth(NHM / nThr));

    if (changed) {
      ['cdm', 'wdm'].forEach(function (key) {
        var M = models[key], newlyMerged = false;
        M.sats.forEach(function (s) {
          var tgt = s.nb >= nThr ? 0 : 1;
          if (tgt === 1 && s.target === 0) newlyMerged = true;
          s.target = tgt;
        });
        if (newlyMerged) M.pulseV = 1;
        layoutSubLabels(key);
      });
      hideTips();
      if (animate) kickoffAnim();
      else {
        ['cdm', 'wdm'].forEach(function (key) {
          models[key].sats.forEach(function (s) { s.p = s.target; });
          models[key].pulseV = 0;
          paintModelSats(key);
        });
      }
    }
    updateNumbers(!animate);
  }

  function selectPair(idx) {
    curIdx = idx;
    var pair = D.pairs[idx];
    [].forEach.call(pairsHost.querySelectorAll('button'), function (b, i) {
      b.setAttribute('aria-pressed', i === idx);
    });
    models.cdm.img.src = 'assets/bb/cut_' + pair.k + '_cdm.jpg';
    models.wdm.img.src = 'assets/bb/cut_' + pair.k + '_wdm3000.jpg';
    buildPlate('cdm', pair);
    buildPlate('wdm', pair);
    buildSparkline(pair);
    updateNumbers(true);
  }

  // ---------- controls & events
  slider.addEventListener('input', function () {
    var val = uToThr(+slider.value);
    var u = +slider.value;
    nThr = val;
    slider.style.setProperty('--p', (u / 10).toFixed(2) + '%');
    slider.setAttribute('aria-valuenow', u);
    slider.setAttribute('aria-valuetext', 'n_thr = ' + nThr + ' particles, depth ' + fmtDepth(NHM / nThr));
    ['cdm', 'wdm'].forEach(function (key) {
      var M = models[key], newlyMerged = false;
      M.sats.forEach(function (s) {
        var tgt = s.nb >= nThr ? 0 : 1;
        if (tgt === 1 && s.target === 0) newlyMerged = true;
        s.target = tgt;
      });
      if (newlyMerged) M.pulseV = 1;
      layoutSubLabels(key);
    });
    hideTips();
    kickoffAnim();
    updateNumbers(false);
  });

  slider.addEventListener('change', function () { updateNumbers(true); });

  slider.addEventListener('keydown', function (e) {
    var k = e.key, next = null;
    if (k === 'ArrowRight' || k === 'ArrowUp') {
      next = e.shiftKey ? nThr + 1 : Math.max(nThr + 1, uToThr(thrToU(nThr) + 20));
    } else if (k === 'ArrowLeft' || k === 'ArrowDown') {
      next = e.shiftKey ? nThr - 1 : Math.min(nThr - 1, uToThr(thrToU(nThr) - 20));
    } else if (k === 'Home') {
      next = THR_MIN;
    } else if (k === 'End') {
      next = THR_MAX;
    } else if (k === 'PageUp') {
      var stops = [20, 50, 100, 200, 500, 1000, 2000];
      for (var i = 0; i < stops.length; i++) if (stops[i] > nThr) { next = stops[i]; break; }
      if (next == null) next = THR_MAX;
    } else if (k === 'PageDown') {
      var stopsD = [20, 50, 100, 200, 500, 1000, 2000];
      for (var j = stopsD.length - 1; j >= 0; j--) if (stopsD[j] < nThr) { next = stopsD[j]; break; }
      if (next == null) next = THR_MIN;
    } else {
      return;
    }
    e.preventDefault();
    if (D) setThreshold(next, true);
  });

  ['cdm', 'wdm'].forEach(function (key) {
    models[key].plate.addEventListener('click', function () { hideTips(); });
  });

  // ---------- lazy init via IntersectionObserver
  function init(data) {
    D = data;
    var scalePct = (0.5 / D.cut_width * 100).toFixed(3) + '%';
    models.cdm.scaleBar.style.width = scalePct;
    models.wdm.scaleBar.style.width = scalePct;

    // pair selector buttons
    pairsHost.innerHTML = '';
    D.pairs.forEach(function (p, i) {
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.setAttribute('aria-pressed', i === 0);
      btn.innerHTML = p.label + '<span class="sub">#' + p.pair + '</span>';
      btn.addEventListener('click', function () { selectPair(i); });
      pairsHost.appendChild(btn);
    });

    // aligned log ticks below the slider
    ticksHost.innerHTML = '';
    TICKS.forEach(function (t) {
      var pct = (Math.log(t / THR_MIN) / Math.log(THR_MAX / THR_MIN) * 100).toFixed(3) + '%';
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'fd-tick';
      btn.style.left = pct;
      btn.setAttribute('data-t', t);
      btn.setAttribute('aria-pressed', t === nThr);
      btn.setAttribute('aria-label', 'Set threshold to ' + t + ' particles (depth ' + fmtDepth(NHM / t) + ')');
      btn.innerHTML = '<span>' + t + '</span>' + (t === 20 ? '<span class="fd-tick-sub">prod</span>' : '');
      btn.addEventListener('click', function () { setThreshold(t, true); });
      ticksHost.appendChild(btn);
    });

    slider.style.setProperty('--p', '0%');
    selectPair(0);
  }

  function load() {
    fetch('assets/bb/depth384.json')
      .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(init)
      .catch(function () {
        models.cdm.badge.textContent = 'Unavailable';
        models.wdm.badge.textContent = 'Unavailable';
        liveEl.innerHTML = '<span class="fd-err">The finder-depth data could not be loaded.</span>';
      });
  }

  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (entries) {
      if (entries[0].isIntersecting && !started) { started = true; load(); }
    }, { rootMargin: '500px 0px' }).observe(stage);
    new IntersectionObserver(function (entries) {
      visible = entries[0].isIntersecting;
      if (!visible && rafId) { cancelAnimationFrame(rafId); rafId = 0; lastT = 0; }
      else if (visible && D) kickoffAnim();
    }, { threshold: 0.02 }).observe(stage);
  } else {
    started = true;
    load();
  }

  document.addEventListener('visibilitychange', function () {
    if (document.hidden && rafId) { cancelAnimationFrame(rafId); rafId = 0; lastT = 0; }
    else if (!document.hidden && visible && D) kickoffAnim();
  });
})();