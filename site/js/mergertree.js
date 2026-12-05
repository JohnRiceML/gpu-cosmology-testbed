/* Family tree of the biggest matched halo (384^3 / L40, seed 42, pair 2):
   CDM vs WDM (M_hm = 3000) side-by-side merger trees on a shared cosmic-time y-axis,
   with recursive contour-based tidy x-layout, animated growth, live counters and node inspection.
   Data: assets/bb/tree384.json. */
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var stage = $('mt-stage');
  if (!stage) return;

  var clamp = function (v, a, b) { return Math.max(a, Math.min(b, v)); };
  var RM = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  var isReduced = function () { return !!(RM && RM.matches); };

  // Physical constants from SPEC (flat LCDM, 384^3 / L40)
  var MP_DEFAULT = 9.4108e7; // h^-1 M_sun per particle
  var OM = 0.3, OL = 0.7, H = 0.7;
  var INV_H0 = 9.778 / H; // 13.96857 Gyr
  var T_PRE = (2 / (3 * Math.sqrt(OL))) * INV_H0;
  var ASINH_K = Math.sqrt(OL / OM);

  function asinh(x) { return Math.log(x + Math.sqrt(x * x + 1)); }
  function sinh(x) { return 0.5 * (Math.exp(x) - Math.exp(-x)); }
  function ageGyr(a) { return T_PRE * asinh(ASINH_K * Math.pow(a, 1.5)); }
  function scaleFromAge(t) {
    var s = sinh(t / T_PRE) / ASINH_K;
    return s > 0 ? Math.pow(s, 2 / 3) : 0;
  }

  // Formatting helpers
  var SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
  function supStr(n) {
    return String(n).replace(/./g, function (c) { return c === '-' ? '⁻' : (SUP[+c] || c); });
  }
  function sci(m, digits) {
    if (!m || m <= 0 || !isFinite(m)) return '—';
    var e = Math.floor(Math.log10(m));
    var f = m / Math.pow(10, e);
    var d = digits == null ? 2 : digits;
    if (+f.toFixed(d) >= 10) { f /= 10; e += 1; }
    return f.toFixed(d) + '×10' + supStr(e);
  }
  function fmtInt(v) { return Math.round(v).toLocaleString('en-US'); }

  // DOM handles
  var playBtn = $('mt-play'), playIco = $('mt-play-ico');
  var prevBtn = $('mt-prev'), nextBtn = $('mt-next');
  var scrubEl = $('mt-scrub'), tStartEl = $('mt-t-start'), tEndEl = $('mt-t-end');
  var clockEl = $('mt-clock'), speedSeg = $('mt-speed'), readEl = $('mt-readout');
  var ledeCdm = $('mt-lede-cdm'), ledeWdm = $('mt-lede-wdm');

  var PLAY_SVG = '<path d="M8 5.5v13l11-6.5z"/>';
  var PAUSE_SVG = '<rect x="6.5" y="5.5" width="4" height="13" rx="1"/><rect x="13.5" y="5.5" width="4" height="13" rx="1"/>';

  // Model descriptors
  var MODELS = [
    {
      key: 'cdm', label: 'CDM', fullLabel: 'CDM (cold)',
      plate: $('mt-cdm-plate'), canvas: $('mt-cdm-canvas'), tip: $('mt-cdm-tip'),
      elNodes: $('mt-cdm-nodes'), elMerged: $('mt-cdm-merged'), elMass: $('mt-cdm-mass'),
      rgb: [110, 178, 255], lightHex: '#9CCBFF', mainHex: '#6EB2FF', coreHex: '#E0F0FF',
      hover: -1, pinned: -1
    },
    {
      key: 'wdm3000', label: 'WDM', fullLabel: 'WDM (M_hm 3000)',
      plate: $('mt-wdm-plate'), canvas: $('mt-wdm-canvas'), tip: $('mt-wdm-tip'),
      elNodes: $('mt-wdm-nodes'), elMerged: $('mt-wdm-merged'), elMass: $('mt-wdm-mass'),
      rgb: [255, 158, 68], lightHex: '#FFB877', mainHex: '#FF9E44', coreHex: '#FFE7CE',
      hover: -1, pinned: -1
    }
  ];

  // Shared state
  var MP = MP_DEFAULT;
  var aArr = null, tSnap = null, NS = 0, tMin = 0, tMax = 13.47;
  var logMin = Math.log10(20), logMax = Math.log10(55000);
  var tNow = 13.47;
  var loaded = false, visible = false, playing = false, speed = 1;
  var rafId = 0, lastFrameT = 0, dirty = true;
  var BASE_DURATION = 11; // seconds from tMin to tMax at 1x speed
  var EPS = 1e-6;

  function logNorm(nb) {
    var l = Math.log10(Math.max(nb, 20));
    return clamp((l - logMin) / Math.max(0.001, logMax - logMin), 0, 1);
  }

  function halfWidth(nb) {
    return 0.48 + 1.45 * Math.pow(logNorm(nb), 1.1);
  }

  // ---------------------------------------------------------------- tidy tree layout
  // Main branch forms a straight central trunk at x = 0. Side branches are placed left
  // and right using a recursive snapshot-indexed contour layout that prevents node overlap
  // and keeps the tree planar and balanced around the trunk.
  function buildModel(M, raw) {
    var n = raw.n;
    var snap = raw.snap, nb = raw.n_bound, desc = raw.desc, main = raw.main, root = raw.root;
    var children = new Array(n);
    var sideChildren = new Array(n);
    var mainChild = new Int32Array(n);
    var isTrunk = new Uint8Array(n);
    var subSize = new Int32Array(n);
    var minSnap = new Int32Array(n);
    var hw = new Float64Array(n);
    var mod = new Float64Array(n);
    var i, k, u, c;

    for (i = 0; i < n; i++) {
      children[i] = [];
      sideChildren[i] = [];
      mainChild[i] = -1;
      hw[i] = halfWidth(nb[i]);
    }
    for (i = 0; i < n; i++) {
      if (desc[i] >= 0 && desc[i] < n) children[desc[i]].push(i);
    }
    for (u = 0; u < n; u++) {
      var ch = children[u], bestM = -1, bestNb = -1;
      for (k = 0; k < ch.length; k++) {
        c = ch[k];
        if (main[c] === 1 && nb[c] > bestNb) { bestM = c; bestNb = nb[c]; }
      }
      mainChild[u] = bestM;
      for (k = 0; k < ch.length; k++) {
        if (ch[k] !== bestM) sideChildren[u].push(ch[k]);
      }
    }

    // Identify root's main branch
    var trunkNodes = [];
    var cur = root;
    while (cur >= 0) {
      isTrunk[cur] = 1;
      trunkNodes.push(cur);
      cur = mainChild[cur];
    }
    trunkNodes.reverse(); // ascending snapshot order

    // Post-order subtree metrics (tree depth <= NS = 32)
    function measure(node) {
      var sz = 1, ms = snap[node], list = children[node];
      for (var j = 0; j < list.length; j++) {
        var chId = list[j];
        measure(chId);
        sz += subSize[chId];
        if (minSnap[chId] < ms) ms = minSnap[chId];
      }
      subSize[node] = sz;
      minSnap[node] = ms;
    }
    measure(root);

    var INF = 1e9, PAD = 0.28, MIN_SIDE = 1.25;
    function layoutSubtree(node, onTrunk, prefDir) {
      var leftC = new Float64Array(NS);
      var rightC = new Float64Array(NS);
      var s;
      for (s = 0; s < NS; s++) { leftC[s] = INF; rightC[s] = -INF; }
      var wL = 0, wR = 0;
      var su = snap[node];
      var mc = mainChild[node];

      if (mc >= 0) {
        var resM = layoutSubtree(mc, onTrunk, prefDir);
        for (s = 0; s < NS; s++) {
          leftC[s] = resM.leftC[s];
          rightC[s] = resM.rightC[s];
        }
        wL = resM.wL;
        wR = resM.wR;
        mod[mc] = 0;
        if (su - snap[mc] > 1) {
          var mehw = Math.max(0.35, 0.5 * hw[mc]);
          for (var mk = snap[mc] + 1; mk < su; mk++) {
            if (-mehw < leftC[mk]) leftC[mk] = -mehw;
            if (mehw > rightC[mk]) rightC[mk] = mehw;
          }
        }
      }

      if (-hw[node] < leftC[su]) leftC[su] = -hw[node];
      if (hw[node] > rightC[su]) rightC[su] = hw[node];

      // Closest-snapshot and youngest branches tuck inside; deeper/older subtrees sit outside
      var sides = sideChildren[node];
      sides.sort(function (a, b) {
        if (snap[b] !== snap[a]) return snap[b] - snap[a];
        if (minSnap[b] !== minSnap[a]) return minSnap[b] - minSnap[a];
        if (subSize[a] !== subSize[b]) return subSize[a] - subSize[b];
        return a - b;
      });

      for (var idx = 0; idx < sides.length; idx++) {
        var cid = sides[idx];
        var childPref = onTrunk ? (wL <= wR ? -1 : 1) : prefDir;
        var resC = layoutSubtree(cid, false, childPref);
        var cL = resC.leftC, cR = resC.rightC;
        var sc = snap[cid];

        // Reserve vertical channel when edge skips one or more snapshots
        if (su - sc > 1) {
          var ehw = Math.max(0.32, 0.45 * hw[cid]);
          for (var sk = sc + 1; sk < su; sk++) {
            if (-ehw < cL[sk]) cL[sk] = -ehw;
            if (ehw > cR[sk]) cR[sk] = ehw;
          }
        }

        var minOff = Math.max(0.65 * hw[node] + hw[cid] + PAD, MIN_SIDE);
        var dxR = minOff;
        var dxL = -minOff;
        for (s = 0; s < su; s++) {
          if (cL[s] < INF) {
            if (rightC[s] > -INF) {
              var reqR = rightC[s] - cL[s] + PAD;
              if (reqR > dxR) dxR = reqR;
            }
            if (onTrunk) {
              var trR = -cL[s] + PAD;
              if (trR > dxR) dxR = trR;
            }
          }
          if (cR[s] > -INF) {
            if (leftC[s] < INF) {
              var reqL = leftC[s] - cR[s] - PAD;
              if (reqL < dxL) dxL = reqL;
            }
            if (onTrunk) {
              var trL = -cR[s] - PAD;
              if (trL < dxL) dxL = trL;
            }
          }
        }

        var reachR = 0, reachL = 0;
        for (s = 0; s < su; s++) {
          if (cR[s] > -INF) {
            var xr = dxR + cR[s];
            if (xr > reachR) reachR = xr;
          }
          if (cL[s] < INF) {
            var xl = -(dxL + cL[s]);
            if (xl > reachL) reachL = xl;
          }
        }

        var dir;
        if (Math.abs(reachR - reachL) > 0.35) {
          dir = reachL < reachR ? -1 : 1;
        } else if (wL !== wR) {
          dir = wL < wR ? -1 : 1;
        } else {
          dir = onTrunk ? (idx % 2 === 0 ? 1 : -1) : prefDir;
        }

        var dx = dir > 0 ? dxR : dxL;
        mod[cid] = dx;
        if (dir > 0) wR += subSize[cid]; else wL += subSize[cid];

        for (s = 0; s < su; s++) {
          if (cL[s] < INF) {
            var nl = dx + cL[s];
            if (nl < leftC[s]) leftC[s] = nl;
          }
          if (cR[s] > -INF) {
            var nr = dx + cR[s];
            if (nr > rightC[s]) rightC[s] = nr;
          }
        }
      }

      return { leftC: leftC, rightC: rightC, wL: wL, wR: wR };
    }

    layoutSubtree(root, true, 1);

    // Accumulate absolute layout x from root down
    var lx = new Float64Array(n);
    var stack = [root];
    lx[root] = 0;
    while (stack.length) {
      var p = stack.pop();
      var list = children[p];
      for (k = 0; k < list.length; k++) {
        c = list[k];
        lx[c] = lx[p] + mod[c];
        stack.push(c);
      }
    }

    var maxAbsX = 1;
    var firstSnap = NS - 1;
    for (i = 0; i < n; i++) {
      var ext = Math.abs(lx[i]) + hw[i];
      if (ext > maxAbsX) maxAbsX = ext;
      if (snap[i] < firstSnap) firstSnap = snap[i];
    }

    // Pre-sort draw lists once (heavier branches draw over fainter twigs)
    var trunkEdges = [], sideEdges = [], sideNodes = [];
    var totalMergers = 0;
    var mergeAtNode = new Float64Array(n); // earliest/latest merger time into each node for subtle pulse
    for (i = 0; i < n; i++) mergeAtNode[i] = -1;

    for (i = 0; i < n; i++) {
      if (!isTrunk[i]) sideNodes.push(i);
      var d = desc[i];
      if (d >= 0) {
        if (isTrunk[i] && isTrunk[d]) {
          trunkEdges.push(i);
        } else {
          sideEdges.push(i);
        }
        if (main[i] === 0) {
          totalMergers++;
          mergeAtNode[d] = tSnap[snap[d]];
        }
      }
    }
    sideEdges.sort(function (a, b) { return nb[a] - nb[b]; });
    sideNodes.sort(function (a, b) { return nb[a] - nb[b]; });

    M.n = n;
    M.snap = snap;
    M.nb = nb;
    M.desc = desc;
    M.main = main;
    M.root = root;
    M.isTrunk = isTrunk;
    M.trunkNodes = trunkNodes;
    M.trunkEdges = trunkEdges;
    M.sideEdges = sideEdges;
    M.sideNodes = sideNodes;
    M.mergeAtNode = mergeAtNode;
    M.totalMergers = totalMergers;
    M.firstSnap = firstSnap;
    M.lx = lx;
    M.maxAbsX = maxAbsX;
    M.sx = new Float64Array(n);
    M.sy = new Float64Array(n);
    M.sr = new Float64Array(n);
    M.geom = null;
  }

  // ---------------------------------------------------------------- live counters
  function computeStats(M, t) {
    var n = M.n, snap = M.snap, desc = M.desc, main = M.main, nb = M.nb;
    var nodes = 0, merged = 0;
    for (var i = 0; i < n; i++) {
      if (tSnap[snap[i]] <= t + EPS) nodes++;
      var d = desc[i];
      if (d >= 0 && main[i] === 0 && tSnap[snap[d]] <= t + EPS) merged++;
    }

    // Main-trunk (root) mass at time t, log-interpolated between consecutive trunk snapshots
    var tn = M.trunkNodes, rootNb = 0;
    if (tn.length && t + EPS >= tSnap[snap[tn[0]]]) {
      var idx = 0;
      while (idx + 1 < tn.length && tSnap[snap[tn[idx + 1]]] <= t + EPS) idx++;
      var u = tn[idx];
      if (idx + 1 >= tn.length || t >= tMax - EPS) {
        rootNb = nb[u];
      } else {
        var v = tn[idx + 1];
        var t1 = tSnap[snap[u]], t2 = tSnap[snap[v]];
        var f = t2 > t1 ? clamp((t - t1) / (t2 - t1), 0, 1) : 1;
        rootNb = nb[u] * Math.pow(nb[v] / nb[u], f);
      }
    }
    return { nodes: nodes, merged: merged, rootNb: rootNb, rootMass: rootNb * MP };
  }

  function currentSnapIndex(t) {
    var s = 0;
    for (var k = 0; k < NS; k++) {
      if (tSnap[k] <= t + EPS) s = k;
    }
    return s;
  }

  // ---------------------------------------------------------------- canvas geometry & drawing
  function rgba(rgb, a) {
    return 'rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',' + a.toFixed(3) + ')';
  }

  function computeGeom(M) {
    var w = M.plate.clientWidth, h = M.plate.clientHeight;
    if (w < 10 || h < 10) return null;
    var compact = w < 400;
    var padL = compact ? 36 : 46;
    var padR = compact ? 12 : 40;
    var padT = 44;
    var padB = 30;
    var plotW = Math.max(40, w - padL - padR);
    var plotH = Math.max(40, h - padT - padB);
    var cx = padL + plotW * 0.5;
    var availHalf = plotW * 0.48;

    // Keep WDM clearly narrower/sparser than CDM while still legible and easy to tap
    var cdmHalf = MODELS[0].maxAbsX || 1;
    var baseScale = availHalf / cdmHalf;
    var xScale = M.key === 'cdm'
      ? baseScale
      : Math.min(availHalf / (M.maxAbsX || 1), baseScale * 2.0);
    var rScale = clamp(plotW / 440, 0.72, 1);

    var yOf = function (t) {
      return padT + ((t - tMin) / Math.max(1e-6, tMax - tMin)) * plotH;
    };

    var n = M.n, snap = M.snap, nb = M.nb, isTrunk = M.isTrunk, lx = M.lx;
    var sx = M.sx, sy = M.sy, sr = M.sr;
    for (var i = 0; i < n; i++) {
      sx[i] = cx + lx[i] * xScale;
      sy[i] = yOf(tSnap[snap[i]]);
      var mn = logNorm(nb[i]);
      sr[i] = isTrunk[i]
        ? (2.2 + 6.0 * Math.pow(mn, 1.1)) * Math.max(0.84, rScale)
        : (1.55 + 4.9 * Math.pow(mn, 1.15)) * rScale;
    }

    M.geom = { w: w, h: h, padL: padL, padR: padR, padT: padT, padB: padB, plotW: plotW, plotH: plotH, cx: cx, rScale: rScale, compact: compact, yOf: yOf };
    return M.geom;
  }

  // Exact cubic Bezier with cp1=(x1, y1+dy/3), cp2=(x2, y1+2*dy/3) has y(f) = y1 + f*dy
  // linearly in f, so de Casteljau subdivision gives the exact partial curve to yNow.
  function strokeCurve(ctx, x1, y1, x2, y2, yBend, yCut) {
    if (yCut <= y1 + 1e-4) return null;
    var yEnd = Math.min(y2, yCut);
    if (Math.abs(x1 - x2) < 0.05) {
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1, yEnd);
      ctx.stroke();
      return yCut < y2 - 1e-4 ? [x1, yEnd] : null;
    }

    var startY = yBend > y1 + 0.5 ? yBend : y1;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    if (startY > y1 + 0.5) {
      if (yEnd <= startY) {
        ctx.lineTo(x1, yEnd);
        ctx.stroke();
        return yCut < y2 - 1e-4 ? [x1, yEnd] : null;
      }
      ctx.lineTo(x1, startY);
    }

    var dy = y2 - startY;
    var dx = x2 - x1;
    if (yEnd >= y2 - 1e-4 || dy <= 1e-4) {
      ctx.bezierCurveTo(x1, startY + dy / 3, x2, startY + (2 * dy) / 3, x2, y2);
      ctx.stroke();
      return null;
    }

    var f = clamp((yEnd - startY) / dy, 0, 1);
    var q1y = startY + (f * dy) / 3;
    var q2x = x1 + f * f * dx;
    var q2y = startY + (2 * f * dy) / 3;
    var q3x = x1 + (3 * f * f - 2 * f * f * f) * dx;
    var q3y = startY + f * dy;
    ctx.bezierCurveTo(x1, q1y, q2x, q2y, q3x, q3y);
    ctx.stroke();
    return [q3x, q3y];
  }

  function drawModel(M) {
    if (!loaded || !M.n) return;
    var G = computeGeom(M);
    if (!G) return;
    var cv = M.canvas, ctx = cv.getContext('2d');
    if (!ctx) return;

    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var cw = Math.round(G.w * dpr), ch = Math.round(G.h * dpr);
    if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Plate background + subtle glow centered on main trunk
    ctx.fillStyle = '#05070C';
    ctx.fillRect(0, 0, G.w, G.h);
    var bgGrad = ctx.createRadialGradient(G.cx, G.padT + G.plotH * 0.45, 10, G.cx, G.padT + G.plotH * 0.5, Math.max(G.plotW, G.plotH) * 0.65);
    bgGrad.addColorStop(0, rgba(M.rgb, 0.055));
    bgGrad.addColorStop(1, 'rgba(5,7,12,0)');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, G.w, G.h);

    // Vertical cosmic-time gridlines & ticks
    var yOf = G.yOf;
    var plotRight = G.w - G.padR;
    ctx.font = '500 10px "IBM Plex Mono", ui-monospace, monospace';
    ctx.fillStyle = '#7E8CA8';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('Age (Gyr)', 10, 22);
    if (!G.compact) {
      ctx.textAlign = 'right';
      ctx.fillText('z', G.w - 10, 22);
    }

    var gyrTicks = [tMin, 2, 4, 6, 8, 10, 12, tMax];
    var lastY = -100;
    ctx.lineWidth = 1;
    for (var ti = 0; ti < gyrTicks.length; ti++) {
      var tg = gyrTicks[ti];
      if (tg < tMin - 0.01 || tg > tMax + 0.01) continue;
      var ty = Math.round(yOf(tg)) + 0.5;
      var isEnd = ti === 0 || ti === gyrTicks.length - 1;
      ctx.strokeStyle = isEnd ? 'rgba(180,191,212,0.13)' : 'rgba(180,191,212,0.065)';
      ctx.beginPath();
      ctx.moveTo(G.padL, ty);
      ctx.lineTo(plotRight, ty);
      ctx.stroke();
      if (ty - lastY >= 16) {
        ctx.fillStyle = isEnd ? '#9AA8C4' : '#6E7C98';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        var lbl = ti === 0 ? tg.toFixed(1) : (ti === gyrTicks.length - 1 ? tg.toFixed(1) : String(tg));
        ctx.fillText(lbl, G.padL - 6, ty);
        lastY = ty;
      }
    }

    // Redshift ticks on right edge when wide enough
    if (!G.compact) {
      var zTicks = [9, 4, 2, 1, 0.5, 0];
      var lastZY = -100;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      for (var zi = 0; zi < zTicks.length; zi++) {
        var zv = zTicks[zi];
        var ta = ageGyr(1 / (1 + zv));
        if (ta < tMin - 0.05 || ta > tMax + 0.05) continue;
        var zy = yOf(clamp(ta, tMin, tMax));
        if (zy - lastZY >= 16) {
          ctx.fillStyle = (zv === 0 || zv === 9) ? '#8B99B6' : '#5F6D88';
          ctx.fillText(zv === 0 ? '0' : String(zv), plotRight + 6, zy);
          lastZY = zy;
        }
      }
    }

    // WDM early-empty marker (shows when first >=20-particle progenitor resolves)
    if (M.firstSnap > 0) {
      var tFirst = tSnap[M.firstSnap];
      var yFirst = Math.round(yOf(tFirst)) + 0.5;
      ctx.save();
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = 'rgba(255,184,119,0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(G.padL, yFirst);
      ctx.lineTo(plotRight, yFirst);
      ctx.stroke();
      ctx.restore();
      if (tNow < tFirst - EPS) {
        ctx.fillStyle = 'rgba(255,184,119,0.62)';
        ctx.font = '500 11px "IBM Plex Sans", system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        var zFirst = (1 / aArr[M.firstSnap] - 1).toFixed(1);
        ctx.fillText('No haloes ≥ 20 particles yet (first at ' + tFirst.toFixed(2) + ' Gyr, z = ' + zFirst + ')', G.cx, Math.min(yFirst - 14, G.padT + G.plotH * 0.25));
      } else {
        ctx.fillStyle = 'rgba(255,184,119,0.52)';
        ctx.font = '500 10px "IBM Plex Mono", ui-monospace, monospace';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText('first node · ' + tFirst.toFixed(2) + ' Gyr', G.padL + 6, yFirst - 4);
      }
    }

    var yNow = yOf(tNow);
    var snap = M.snap, nb = M.nb, desc = M.desc, sx = M.sx, sy = M.sy, sr = M.sr;
    var tips = []; // active growing tips along yNow
    var i, u, v, t1, t2, yBend, tipPt, mn, lw;

    // 1. Side edges (fainter, log-scaled width, smooth Bezier curves)
    ctx.lineCap = 'round';
    var sEdges = M.sideEdges;
    for (i = 0; i < sEdges.length; i++) {
      v = sEdges[i];
      t1 = tSnap[snap[v]];
      if (t1 > tNow + EPS) continue;
      u = desc[v];
      t2 = tSnap[snap[u]];
      mn = logNorm(nb[v]);
      lw = (0.65 + 2.5 * Math.pow(mn, 1.15)) * Math.max(0.8, G.rScale);
      var eAlpha = 0.28 + 0.40 * Math.pow(mn, 0.85);
      ctx.strokeStyle = rgba(M.rgb, eAlpha);
      ctx.lineWidth = lw;
      yBend = (snap[u] - snap[v] > 1) ? yOf(tSnap[snap[u] - 1]) : sy[v];
      tipPt = strokeCurve(ctx, sx[v], sy[v], sx[u], sy[u], yBend, yNow);
      if (tipPt) {
        var frac = t2 > t1 ? clamp((tNow - t1) / (t2 - t1), 0, 1) : 1;
        tips.push([tipPt[0], tipPt[1], sr[v] * (1 - frac) + Math.min(sr[u], sr[v] * 1.4) * frac, false]);
      }
    }

    // 2. Side nodes (fainter, log-scaled radius)
    var sNodes = M.sideNodes;
    for (i = 0; i < sNodes.length; i++) {
      v = sNodes[i];
      if (tSnap[snap[v]] > tNow + EPS) continue;
      mn = logNorm(nb[v]);
      ctx.fillStyle = rgba(M.rgb, 0.48 + 0.40 * Math.pow(mn, 0.8));
      ctx.beginPath();
      ctx.arc(sx[v], sy[v], sr[v], 0, Math.PI * 2);
      ctx.fill();
    }

    // 3. Main trunk glow + crisp main trunk edges
    var tEdges = M.trunkEdges;
    for (var pass = 0; pass < 2; pass++) {
      for (i = 0; i < tEdges.length; i++) {
        v = tEdges[i];
        t1 = tSnap[snap[v]];
        if (t1 > tNow + EPS) continue;
        u = desc[v];
        t2 = tSnap[snap[u]];
        var avgNb = 0.5 * (nb[v] + nb[u]);
        lw = (1.6 + 4.8 * Math.pow(logNorm(avgNb), 1.1)) * Math.max(0.84, G.rScale);
        ctx.strokeStyle = pass === 0 ? rgba(M.rgb, 0.16) : M.mainHex;
        ctx.lineWidth = pass === 0 ? lw + 5.5 : lw;
        yBend = (snap[u] - snap[v] > 1) ? yOf(tSnap[snap[u] - 1]) : sy[v];
        tipPt = strokeCurve(ctx, sx[v], sy[v], sx[u], sy[u], yBend, yNow);
        if (pass === 1 && tipPt) {
          var tf = t2 > t1 ? clamp((tNow - t1) / (t2 - t1), 0, 1) : 1;
          tips.push([tipPt[0], tipPt[1], sr[v] + (sr[u] - sr[v]) * tf, true]);
        }
      }
    }

    // 4. Main trunk nodes + subtle recent-merger ring during active playback
    var tNodes = M.trunkNodes;
    var doPulse = playing && !isReduced();
    for (i = 0; i < tNodes.length; i++) {
      v = tNodes[i];
      t1 = tSnap[snap[v]];
      if (t1 > tNow + EPS) continue;
      if (doPulse && M.mergeAtNode[v] > 0) {
        var dtM = tNow - M.mergeAtNode[v];
        if (dtM >= 0 && dtM < 0.42) {
          var p = dtM / 0.42;
          ctx.strokeStyle = rgba(M.rgb, (1 - p) * 0.55);
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(sx[v], sy[v], sr[v] + 2 + p * 9, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      ctx.fillStyle = M.mainHex;
      ctx.beginPath();
      ctx.arc(sx[v], sy[v], sr[v], 0, Math.PI * 2);
      ctx.fill();
      if (v === M.root || sr[v] >= 5.2) {
        ctx.fillStyle = M.coreHex;
        ctx.beginPath();
        ctx.arc(sx[v], sy[v], Math.max(1.5, sr[v] * 0.36), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Root label once today is reached
    if (tNow >= tMax - 0.02) {
      ctx.fillStyle = M.lightHex;
      ctx.font = '500 10px "IBM Plex Mono", ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText('root · ' + fmtInt(nb[M.root]) + ' ptcls', sx[M.root], sy[M.root] + sr[M.root] + 6);
    }

    // 5. Active growth frontier (horizontal clock line + growing branch tips)
    if (tNow < tMax - 0.005) {
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(241,244,250,0.34)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(G.padL, Math.round(yNow) + 0.5);
      ctx.lineTo(plotRight, Math.round(yNow) + 0.5);
      ctx.stroke();
      ctx.restore();

      for (i = 0; i < tips.length; i++) {
        var tp = tips[i];
        ctx.fillStyle = tp[3] ? M.coreHex : rgba(M.rgb, 0.92);
        ctx.beginPath();
        ctx.arc(tp[0], tp[1], Math.max(1.8, tp[2]), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 6. Hovered / pinned node highlight + lineage path down to root
    var active = M.pinned >= 0 ? M.pinned : M.hover;
    if (active >= 0 && tSnap[snap[active]] <= tNow + EPS) {
      var cur = active;
      ctx.lineCap = 'round';
      while (cur >= 0 && desc[cur] >= 0) {
        var nxt = desc[cur];
        if (tSnap[snap[cur]] > tNow + EPS) break;
        yBend = (snap[nxt] - snap[cur] > 1) ? yOf(tSnap[snap[nxt] - 1]) : sy[cur];
        ctx.strokeStyle = rgba(M.rgb, 0.45);
        ctx.lineWidth = 5;
        strokeCurve(ctx, sx[cur], sy[cur], sx[nxt], sy[nxt], yBend, yNow);
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1.9;
        strokeCurve(ctx, sx[cur], sy[cur], sx[nxt], sy[nxt], yBend, yNow);
        if (tSnap[snap[nxt]] > tNow + EPS) break;
        cur = nxt;
      }
      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath();
      ctx.arc(sx[active], sy[active], Math.max(2.6, sr[active] + 0.6), 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = M.lightHex;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(sx[active], sy[active], sr[active] + 4, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // ---------------------------------------------------------------- tooltips & hit-testing
  function updateTooltip(M) {
    var idx = M.pinned >= 0 ? M.pinned : M.hover;
    if (!loaded || idx < 0 || tSnap[M.snap[idx]] > tNow + EPS || !M.geom) {
      M.tip.hidden = true;
      return;
    }
    var s = M.snap[idx];
    var age = tSnap[s];
    var a = aArr[s];
    var z = 1 / a - 1;
    var parts = M.nb[idx];
    var mass = parts * MP;
    var role = idx === M.root ? 'Root halo (a = 1)' : (M.isTrunk[idx] ? 'Main trunk' : 'Side branch');
    var d = M.desc[idx];
    var fate = '';
    if (d >= 0) {
      var td = tSnap[M.snap[d]];
      fate = M.main[idx] === 1
        ? 'Continues to ' + td.toFixed(2) + ' Gyr'
        : 'Merges into ' + (M.isTrunk[d] ? 'main trunk' : 'branch') + ' at ' + td.toFixed(2) + ' Gyr';
    }

    M.tip.innerHTML =
      '<div class="mt-tip-h"><span style="color:' + M.lightHex + '">' + M.label + '</span><span>' + role + '</span></div>' +
      '<div><span class="mt-tip-k">Age</span> ' + age.toFixed(2) + ' Gyr <span class="mt-tip-k">· z =</span> ' + z.toFixed(2) + '</div>' +
      '<div><span class="mt-tip-k">Scale</span> a = ' + a.toFixed(3) + ' <span class="mt-tip-k">(snap ' + (s + 1) + '/' + NS + ')</span></div>' +
      '<div><span class="mt-tip-k">n_bound</span> ' + fmtInt(parts) + ' particles</div>' +
      '<div><span class="mt-tip-k">Mass</span> ' + sci(mass, 2) + ' h⁻¹M☉</div>' +
      (fate ? '<div class="mt-tip-m">' + fate + '</div>' : '');
    M.tip.hidden = false;

    var pw = M.plate.clientWidth, ph = M.plate.clientHeight;
    var tw = M.tip.offsetWidth, th = M.tip.offsetHeight;
    var sx = M.sx[idx], sy = M.sy[idx];
    var left = sx + 14;
    if (left + tw > pw - 8) left = sx - tw - 14;
    left = clamp(left, 8, Math.max(8, pw - tw - 8));
    var top = sy - th - 12;
    if (top < 8) top = sy + 14;
    top = clamp(top, 8, Math.max(8, ph - th - 8));
    M.tip.style.left = Math.round(left) + 'px';
    M.tip.style.top = Math.round(top) + 'px';
  }

  function hitTest(M, px, py, hitRad) {
    if (!loaded || !M.n) return -1;
    var best = -1, bestScore = 1e9;
    var n = M.n, snap = M.snap, sx = M.sx, sy = M.sy, sr = M.sr;
    for (var i = 0; i < n; i++) {
      if (tSnap[snap[i]] > tNow + EPS) continue;
      var dx = px - sx[i], dy = py - sy[i];
      var dist = Math.hypot(dx, dy);
      var maxD = hitRad + sr[i];
      if (dist <= maxD) {
        var score = dist - 0.35 * sr[i];
        if (score < bestScore) { bestScore = score; best = i; }
      }
    }
    return best;
  }

  // ---------------------------------------------------------------- UI & rendering
  function updateCountersAndReadout(announce) {
    if (!loaded) return;
    var aNow = tNow >= tMax - EPS ? 1 : (tNow <= tMin + EPS ? aArr[0] : scaleFromAge(tNow));
    var zNow = Math.max(0, 1 / aNow - 1);
    var sIdx = currentSnapIndex(tNow);

    clockEl.textContent = tNow.toFixed(2) + ' Gyr · z = ' + zNow.toFixed(2) + ' · a = ' + aNow.toFixed(3);
    var frac = clamp((tNow - tMin) / Math.max(1e-6, tMax - tMin), 0, 1);
    scrubEl.value = Math.round(frac * 1000);
    scrubEl.style.setProperty('--p', (frac * 100).toFixed(2) + '%');
    scrubEl.setAttribute('aria-valuetext', tNow.toFixed(2) + ' Gyr, redshift ' + zNow.toFixed(2) + ', snapshot ' + (sIdx + 1) + ' of ' + NS);

    var stC = computeStats(MODELS[0], tNow);
    var stW = computeStats(MODELS[1], tNow);
    MODELS[0].elNodes.textContent = fmtInt(stC.nodes);
    MODELS[0].elMerged.textContent = fmtInt(stC.merged);
    MODELS[0].elMass.textContent = stC.rootNb > 0 ? sci(stC.rootMass, 2) : '—';

    MODELS[1].elNodes.textContent = fmtInt(stW.nodes);
    MODELS[1].elMerged.textContent = fmtInt(stW.merged);
    MODELS[1].elMass.textContent = stW.rootNb > 0 ? sci(stW.rootMass, 2) : '—';

    if (announce) {
      var ratioTxt = stW.nodes > 0
        ? ' (' + (stC.nodes / stW.nodes).toFixed(1) + '× as many in CDM)'
        : ' (WDM has no subhaloes ≥ 20 particles yet)';
      var pinTxt = '';
      for (var m = 0; m < MODELS.length; m++) {
        var M = MODELS[m];
        if (M.pinned >= 0 && tSnap[M.snap[M.pinned]] <= tNow + EPS) {
          var p = M.pinned, sp = M.snap[p];
          pinTxt = ' Selected ' + M.label + ' node: age ' + tSnap[sp].toFixed(2) + ' Gyr, ' + fmtInt(M.nb[p]) + ' bound particles, mass ' + sci(M.nb[p] * MP, 2) + ' h⁻¹M☉.';
        }
      }
      readEl.textContent =
        'Age ' + tNow.toFixed(2) + ' Gyr (z = ' + zNow.toFixed(2) + ', snap ' + (sIdx + 1) + '/' + NS + '): ' +
        'CDM ' + fmtInt(stC.nodes) + ' progenitors, ' + fmtInt(stC.merged) + ' branches merged, root ' + (stC.rootNb > 0 ? sci(stC.rootMass, 2) + ' h⁻¹M☉' : 'not yet resolved') + '; ' +
        'WDM ' + fmtInt(stW.nodes) + ' progenitors, ' + fmtInt(stW.merged) + ' branches merged, root ' + (stW.rootNb > 0 ? sci(stW.rootMass, 2) + ' h⁻¹M☉' : 'not yet resolved') +
        ratioTxt + '.' + pinTxt;
    }
  }

  function clearHiddenPins() {
    for (var m = 0; m < MODELS.length; m++) {
      var M = MODELS[m];
      if (M.pinned >= 0 && tSnap[M.snap[M.pinned]] > tNow + EPS) M.pinned = -1;
      if (M.hover >= 0 && tSnap[M.snap[M.hover]] > tNow + EPS) M.hover = -1;
    }
  }

  function renderAll(announce) {
    if (!loaded) return;
    clearHiddenPins();
    updateCountersAndReadout(announce);
    drawModel(MODELS[0]);
    drawModel(MODELS[1]);
    updateTooltip(MODELS[0]);
    updateTooltip(MODELS[1]);
    dirty = false;
  }

  // ---------------------------------------------------------------- playback loop
  function setPlaying(on) {
    if (!loaded && on) return;
    playing = !!on;
    playBtn.setAttribute('aria-pressed', String(playing));
    playBtn.setAttribute('aria-label', playing ? 'Pause merger tree growth' : 'Play merger tree growth');
    playIco.innerHTML = playing ? PAUSE_SVG : PLAY_SVG;
    if (playing) {
      if (tNow >= tMax - 0.01) tNow = tMin;
      lastFrameT = 0;
      scheduleTick();
    } else {
      if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
      lastFrameT = 0;
      renderAll(true);
    }
  }

  function scheduleTick() {
    if (!rafId && visible && !document.hidden) {
      rafId = requestAnimationFrame(frame);
    }
  }

  function frame(now) {
    rafId = 0;
    if (!visible || document.hidden) { lastFrameT = 0; return; }
    if (playing && loaded) {
      var dt = lastFrameT ? Math.min(0.08, (now - lastFrameT) / 1000) : 0;
      lastFrameT = now;
      var rate = (tMax - tMin) / (BASE_DURATION / speed);
      tNow += dt * rate;
      if (tNow >= tMax) {
        tNow = tMax;
        setPlaying(false);
        return;
      }
      renderAll(false);
      scheduleTick();
    } else if (dirty && loaded) {
      renderAll(false);
    }
  }

  function stepSnap(delta) {
    if (!loaded) return;
    if (playing) setPlaying(false);
    var target = 0;
    if (delta < 0) {
      target = 0;
      for (var k = 0; k < NS; k++) {
        if (tSnap[k] < tNow - 1e-4) target = k;
      }
    } else {
      target = NS - 1;
      for (var j = NS - 1; j >= 0; j--) {
        if (tSnap[j] > tNow + 1e-4) target = j;
      }
    }
    tNow = tSnap[target];
    renderAll(true);
  }

  // ---------------------------------------------------------------- controls & interactions
  playBtn.addEventListener('click', function () {
    setPlaying(!playing);
  });
  prevBtn.addEventListener('click', function () { stepSnap(-1); });
  nextBtn.addEventListener('click', function () { stepSnap(1); });

  scrubEl.addEventListener('input', function () {
    if (!loaded) return;
    if (playing) setPlaying(false);
    tNow = tMin + (Number(scrubEl.value) / 1000) * (tMax - tMin);
    renderAll(false);
  });
  scrubEl.addEventListener('change', function () {
    if (!loaded) return;
    tNow = tMin + (Number(scrubEl.value) / 1000) * (tMax - tMin);
    renderAll(true);
  });

  speedSeg.addEventListener('click', function (e) {
    var b = e.target.closest('button');
    if (!b) return;
    speed = parseFloat(b.getAttribute('data-sp')) || 1;
    var btns = speedSeg.querySelectorAll('button');
    for (var i = 0; i < btns.length; i++) btns[i].setAttribute('aria-pressed', String(btns[i] === b));
  });

  function bindCanvas(M, otherM) {
    var cv = M.canvas;
    function pos(e) {
      var r = cv.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    }
    cv.addEventListener('pointermove', function (e) {
      if (!loaded || e.pointerType === 'touch') return;
      var p = pos(e);
      var hit = hitTest(M, p[0], p[1], 13);
      if (hit !== M.hover) {
        M.hover = hit;
        cv.style.cursor = hit >= 0 ? 'pointer' : 'crosshair';
        drawModel(M);
        updateTooltip(M);
      }
    });
    cv.addEventListener('pointerleave', function () {
      if (M.hover !== -1) {
        M.hover = -1;
        cv.style.cursor = 'crosshair';
        drawModel(M);
        updateTooltip(M);
      }
    });
    cv.addEventListener('click', function (e) {
      if (!loaded) return;
      var p = pos(e);
      var isTouch = e.pointerType === 'touch' || (window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
      var hit = hitTest(M, p[0], p[1], isTouch ? 24 : 15);
      if (hit >= 0) {
        M.pinned = M.pinned === hit ? -1 : hit;
        if (M.pinned >= 0 && otherM.pinned >= 0) {
          otherM.pinned = -1;
          drawModel(otherM);
          updateTooltip(otherM);
        }
      } else {
        M.pinned = -1;
      }
      drawModel(M);
      updateTooltip(M);
      updateCountersAndReadout(true);
    });
    cv.addEventListener('keydown', function (e) {
      if (!loaded) return;
      var k = e.key;
      if (k === ' ') { e.preventDefault(); setPlaying(!playing); }
      else if (k === 'ArrowLeft') { e.preventDefault(); stepSnap(-1); }
      else if (k === 'ArrowRight') { e.preventDefault(); stepSnap(1); }
      else if (k === 'Home') { e.preventDefault(); if (playing) setPlaying(false); tNow = tMin; renderAll(true); }
      else if (k === 'End') { e.preventDefault(); if (playing) setPlaying(false); tNow = tMax; renderAll(true); }
      else if (k === 'Escape') {
        if (M.pinned >= 0 || otherM.pinned >= 0) {
          M.pinned = -1; otherM.pinned = -1;
          renderAll(true);
        }
      }
    });
  }
  bindCanvas(MODELS[0], MODELS[1]);
  bindCanvas(MODELS[1], MODELS[0]);

  // ---------------------------------------------------------------- resize & visibility
  var resizeTimer = 0;
  function onResize() {
    if (!loaded) return;
    dirty = true;
    if (visible) {
      drawModel(MODELS[0]);
      drawModel(MODELS[1]);
      updateTooltip(MODELS[0]);
      updateTooltip(MODELS[1]);
      dirty = false;
    }
  }
  if ('ResizeObserver' in window) {
    var ro = new ResizeObserver(function () {
      cancelAnimationFrame(resizeTimer);
      resizeTimer = requestAnimationFrame(onResize);
    });
    ro.observe(MODELS[0].plate);
    ro.observe(MODELS[1].plate);
  } else {
    window.addEventListener('resize', onResize);
  }

  document.addEventListener('visibilitychange', function () {
    if (document.hidden && rafId) { cancelAnimationFrame(rafId); rafId = 0; lastFrameT = 0; }
    else if (!document.hidden && visible && (playing || dirty)) scheduleTick();
  });

  // ---------------------------------------------------------------- lazy load data
  function initData(D) {
    if (D.mp_msun_h) MP = D.mp_msun_h;
    aArr = D.a;
    NS = aArr.length;
    tSnap = new Float64Array(NS);
    for (var s = 0; s < NS; s++) tSnap[s] = ageGyr(aArr[s]);
    tMin = tSnap[0];
    tMax = tSnap[NS - 1];
    tNow = tMax;

    // Shared log-mass scale across CDM and WDM
    var maxNb = 20;
    var i;
    for (i = 0; i < D.cdm.n; i++) if (D.cdm.n_bound[i] > maxNb) maxNb = D.cdm.n_bound[i];
    for (i = 0; i < D.wdm3000.n; i++) if (D.wdm3000.n_bound[i] > maxNb) maxNb = D.wdm3000.n_bound[i];
    logMin = Math.log10(20);
    logMax = Math.log10(maxNb);

    buildModel(MODELS[0], D.cdm);
    buildModel(MODELS[1], D.wdm3000);

    if (ledeCdm) ledeCdm.textContent = fmtInt(D.cdm.n);
    if (ledeWdm) ledeWdm.textContent = fmtInt(D.wdm3000.n);
    var z0 = (1 / aArr[0] - 1).toFixed(1);
    tStartEl.textContent = tMin.toFixed(2) + ' Gyr · z = ' + z0;
    tEndEl.textContent = tMax.toFixed(2) + ' Gyr · today';

    loaded = true;
    dirty = true;
    renderAll(true);
  }

  var fetchStarted = false;
  function startLoad() {
    if (fetchStarted) return;
    fetchStarted = true;
    fetch('assets/bb/tree384.json')
      .then(function (r) { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); })
      .then(initData)
      .catch(function () {
        clockEl.textContent = 'Unavailable';
        readEl.innerHTML = '<span class="err">The merger tree data (assets/bb/tree384.json) could not be loaded.</span>';
      });
  }

  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (entries) {
      if (entries[0].isIntersecting) startLoad();
    }, { rootMargin: '500px 0px' }).observe(stage);

    new IntersectionObserver(function (entries) {
      visible = entries[0].isIntersecting;
      if (!visible) {
        if (playing) setPlaying(false);
        if (rafId) { cancelAnimationFrame(rafId); rafId = 0; lastFrameT = 0; }
      } else if (loaded && dirty) {
        renderAll(false);
      }
    }, { threshold: 0.02 }).observe(stage);
  } else {
    visible = true;
    startLoad();
  }
})();