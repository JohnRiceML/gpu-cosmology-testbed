/* Watch the big box assemble: 3D time-lapse of every subhalo with >= 100 particles in the
   384^3 / L40 seed-42 box (a = 0.1 to 1), CDM vs WDM (M_hm 3000).
   WebGL 1 primary renderer with full Canvas 2D fallback; shared orbit camera across viewports.
   Data: assets/bb/tl384.json, assets/bb/tl384_cdm.bin, assets/bb/tl384_wdm3000.bin. */
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var view = $('as-view'), cv = $('as-canvas');
  if (!view || !cv) return;

  var loadBar = $('as-load'), hint = $('as-hint');
  var tagC = $('as-tag-cdm'), tagW = $('as-tag-wdm');
  var vcC = $('as-vcount-cdm'), vcW = $('as-vcount-wdm');
  var statC = $('as-stat-cdm'), statW = $('as-stat-wdm');
  var nCdmEl = $('as-n-cdm'), subCdmEl = $('as-sub-cdm');
  var nWdmEl = $('as-n-wdm'), subWdmEl = $('as-sub-wdm');
  var ratioEl = $('as-ratio'), ratioSubEl = $('as-ratio-sub');
  var ageEl = $('as-age'), azEl = $('as-az');
  var snapBadge = $('as-snap-badge'), narrEl = $('as-narr'), liveEl = $('as-live');
  var playBtn = $('as-play'), playIcon = $('as-play-icon'), scrub = $('as-scrub');
  var tick0 = $('as-tick-0'), tickMid = $('as-tick-mid'), tick1 = $('as-tick-1');
  var prevBtn = $('as-prev'), nextBtn = $('as-next');
  var speedSeg = $('as-speed'), modeSeg = $('as-mode'), spinChk = $('as-spin');
  var gate = $('as-gate'), gateBtn = $('as-gate-btn');

  var RM = window.matchMedia ? matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  var coarse = window.matchMedia && matchMedia('(pointer: coarse) and (hover: none)').matches;
  var mqNarrow = window.matchMedia ? matchMedia('(max-width: 640px)') : { matches: false };

  var PLAY_SVG = '<path d="M8 5.5v13l11-6.5z"/>';
  var PAUSE_SVG = '<path d="M7 5.5h3.5v13H7zM13.5 5.5H17v13h-3.5z"/>';

  // Cosmology (SPEC: flat LCDM, Omega_m = 0.3, Omega_L = 0.7, h = 0.7)
  var OM = 0.3, OL = 0.7, H_PARAM = 0.7;
  var INV_H0_GYR = 9.778 / H_PARAM;
  var T_PRE = (2 / (3 * Math.sqrt(OL))) * INV_H0_GYR;
  var SQRT_OL_OM = Math.sqrt(OL / OM);
  function cosmicAge(a) {
    return T_PRE * Math.asinh(SQRT_OL_OM * Math.pow(a, 1.5));
  }
  function redshift(a) { return 1 / a - 1; }

  // Math helpers
  var clamp = function (v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; };
  var lerp = function (a, b, t) { return a + (b - a) * t; };
  var smooth = function (e0, e1, x) {
    var t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  };
  var easeCubic = function (t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  };
  // Gentle per-snapshot easing so haloes glide continuously without stopping dead at each snapshot
  var easeSnap = function (u) { return 0.45 * u + 0.55 * (u * u * (3 - 2 * u)); };

  function intFmt(v) { return Math.round(v).toLocaleString('en-US'); }
  function fmtA(a) { return a.toFixed(a >= 0.9995 ? 2 : 3); }
  function fmtZ(a) { var z = Math.max(0, redshift(a)); return z >= 10 ? z.toFixed(1) : z.toFixed(2); }
  function fmtT(a) { return cosmicAge(a).toFixed(2); }
  function fmtRatio(c, w) {
    if (w < 0.5) return '—';
    var r = c / w;
    if (r >= 100) return Math.round(r).toLocaleString('en-US') + '×';
    if (r >= 10) return r.toFixed(1) + '×';
    return r.toFixed(2) + '×';
  }

  // Warm palette matching bigbox3d.js (returns [r, g, b] in 0..1)
  function palRGB(t) {
    t = clamp(t, 0, 1);
    var s, a, b;
    if (t < 0.25) { s = t / 0.25; a = [0.06, 0.05, 0.17]; b = [0.30, 0.09, 0.42]; }
    else if (t < 0.50) { s = (t - 0.25) / 0.25; a = [0.30, 0.09, 0.42]; b = [0.75, 0.18, 0.42]; }
    else if (t < 0.75) { s = (t - 0.50) / 0.25; a = [0.75, 0.18, 0.42]; b = [0.98, 0.52, 0.22]; }
    else { s = (t - 0.75) / 0.25; a = [0.98, 0.52, 0.22]; b = [1.00, 0.90, 0.66]; }
    return [lerp(a[0], b[0], s), lerp(a[1], b[1], s), lerp(a[2], b[2], s)];
  }

  // 3D matrices (column-major, identical convention to bigbox3d.js)
  function persp(fovy, asp, n, f) {
    var t = 1 / Math.tan(fovy / 2), nf = 1 / (n - f);
    return new Float32Array([
      t / asp, 0, 0, 0,
      0, t, 0, 0,
      0, 0, (f + n) * nf, -1,
      0, 0, 2 * f * n * nf, 0
    ]);
  }
  function lookAt(e, c, up) {
    var zx = e[0] - c[0], zy = e[1] - c[1], zz = e[2] - c[2];
    var l = Math.hypot(zx, zy, zz) || 1; zx /= l; zy /= l; zz /= l;
    var xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
    l = Math.hypot(xx, xy, xz) || 1; xx /= l; xy /= l; xz /= l;
    var yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * e[0] + xy * e[1] + xz * e[2]),
      -(yx * e[0] + yy * e[1] + yz * e[2]),
      -(zx * e[0] + zy * e[1] + zz * e[2]),
      1
    ]);
  }

  // ---------------------------------------------------------------- state
  var BOX = 40;
  var CENTER = [20, 20, 20];
  var FOV = 46 * Math.PI / 180;
  var DURATION = 25; // seconds for the full history at 1x speed
  var HOLD_END = 2.6; // seconds to pause at a = 1 before looping
  var IDLE_DELAY = 2500; // ms before idle auto-rotate resumes after camera drag/zoom

  var cam = { th: 0.68, ph: 0.34, dist: 82 };
  var viewMode = 'both'; // 'cdm' | 'wdm' | 'both'
  var speed = 1;
  var spin = !RM.matches;
  var active = !coarse;
  var visible = false;
  var loaded = false;
  var playing = false;
  var holdLeft = 0;
  var pos = 0; // continuous snapshot index in [0, nsnaps - 1]
  var maxPos = 31;
  var builtSnap = -1;
  var lastNarrStage = -1;
  var dirty = true;
  var raf = 0;
  var lastT = 0;
  var lastInteract = 0;
  var idleTimer = 0;
  var stepTween = null;
  var dragging = false;
  var dpr = 1;

  if (RM.matches && spinChk) spinChk.checked = false;

  // Data containers
  var meta = null;
  var milestones = null;
  var models = { cdm: null, wdm: null };
  var bestRow = new Int32Array(0);
  var bestScore = new Int32Array(0);

  // Box wireframe corners & edges
  var BOX_CORNERS = [
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
  ];
  var BOX_EDGE_IDX = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7]
  ];
  function makeBoxVerts(box) {
    var out = new Float32Array(24 * 3), k = 0;
    for (var i = 0; i < BOX_EDGE_IDX.length; i++) {
      var a = BOX_CORNERS[BOX_EDGE_IDX[i][0]], b = BOX_CORNERS[BOX_EDGE_IDX[i][1]];
      out[k++] = a[0] * box; out[k++] = a[1] * box; out[k++] = a[2] * box;
      out[k++] = b[0] * box; out[k++] = b[1] * box; out[k++] = b[2] * box;
    }
    return out;
  }
  var boxVerts = makeBoxVerts(BOX);

  // ---------------------------------------------------------------- renderer (WebGL 1 + Canvas 2D fallback)
  var gl = null, ctx2d = null, use2d = false;
  var prog = null, lprog = null, U = null, LU = null, A = null, LA = -1;
  var lbuf = null, maxHwPt = 64;
  var sprites2d = null;

  var PVS = [
    'attribute vec3 a_p0;',
    'attribute vec3 a_p1;',
    'attribute vec4 a_mc;',
    'attribute vec2 a_fade;',
    'uniform mat4 u_view;',
    'uniform mat4 u_proj;',
    'uniform float u_u;',
    'uniform float u_upos;',
    'uniform float u_box;',
    'uniform float u_scale;',
    'uniform float u_dpr;',
    'uniform float u_maxPt;',
    'uniform float u_expo;',
    'varying vec3 v_col;',
    'varying float v_a;',
    'varying float v_hot;',
    'vec3 pal(float t){',
    '  t = clamp(t, 0.0, 1.0);',
    '  vec3 a = vec3(0.06, 0.05, 0.17);',
    '  vec3 b = vec3(0.30, 0.09, 0.42);',
    '  vec3 c = vec3(0.75, 0.18, 0.42);',
    '  vec3 d = vec3(0.98, 0.52, 0.22);',
    '  vec3 e = vec3(1.00, 0.90, 0.66);',
    '  if (t < 0.25) return mix(a, b, t / 0.25);',
    '  if (t < 0.50) return mix(b, c, (t - 0.25) / 0.25);',
    '  if (t < 0.75) return mix(c, d, (t - 0.50) / 0.25);',
    '  return mix(d, e, (t - 0.75) / 0.25);',
    '}',
    'void main(){',
    '  float alpha = 1.0;',
    '  float tp = u_upos;',
    '  if (a_fade.y < -0.5) {',
    '    tp = smoothstep(0.0, 1.0, u_u);',
    '    alpha = 1.0 - smoothstep(0.25, 1.0, u_u);',
    '  } else if (a_fade.x > 0.5 && a_fade.y < 0.5) {',
    '    alpha = 1.0 - smoothstep(0.0, 0.85, u_u);',
    '  } else if (a_fade.x < 0.5 && a_fade.y > 0.5) {',
    '    alpha = smoothstep(0.15, 1.0, u_u);',
    '  }',
    '  if (alpha <= 0.002) {',
    '    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);',
    '    gl_PointSize = 0.0; v_a = 0.0; v_col = vec3(0.0); v_hot = 0.0; return;',
    '  }',
    '  vec3 dp = a_p1 - a_p0;',
    '  dp -= floor(dp + 0.5);',
    '  vec3 p = fract(a_p0 + dp * tp) * u_box;',
    '  vec4 mv = u_view * vec4(p, 1.0);',
    '  gl_Position = u_proj * mv;',
    '  if (mv.z > -0.25) {',
    '    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);',
    '    gl_PointSize = 0.0; v_a = 0.0; v_col = vec3(0.0); v_hot = 0.0; return;',
    '  }',
    '  float m = max(mix(a_mc.x, a_mc.y, tp), 0.0);',
    '  float cent = clamp(mix(a_mc.z, a_mc.w, tp), 0.0, 1.0);',
    '  float z = max(-mv.z, 0.25);',
    '  float mp14 = m > 0.0 ? pow(m, 1.45) : 0.0;',
    '  float worldD = (0.30 + 3.15 * mp14) * (0.74 + 0.30 * cent);',
    '  float sz = worldD * u_scale / z;',
    '  float minPt = (2.0 + 0.8 * cent) * u_dpr;',
    '  float cl = clamp(sz, minPt, u_maxPt);',
    '  gl_PointSize = cl;',
    '  float mpSat = m > 0.0 ? pow(m, 0.78) : 0.0;',
    '  float mpCen = m > 0.0 ? pow(m, 0.72) : 0.0;',
    '  float pt = mix(0.36 + 0.52 * mpSat, 0.54 + 0.46 * mpCen, cent);',
    '  v_col = pal(pt);',
    '  v_hot = cent * (0.25 + 0.75 * m);',
    '  float df = clamp(1.38 - z / 155.0, 0.44, 1.15);',
    '  float sub = min(1.0, sz / minPt);',
    '  float base = mix(0.26 + 0.34 * m, 0.74 + 0.56 * m, cent);',
    '  v_a = base * alpha * df * (0.50 + 0.50 * sub) * u_expo;',
    '}'
  ].join('\n');

  var PFS = [
    'precision mediump float;',
    'varying vec3 v_col;',
    'varying float v_a;',
    'varying float v_hot;',
    'void main(){',
    '  vec2 q = gl_PointCoord * 2.0 - 1.0;',
    '  float r2 = dot(q, q);',
    '  if (r2 > 1.0) discard;',
    '  float core = exp(-r2 * 13.0);',
    '  float halo = exp(-r2 * 3.0);',
    '  float g = 0.68 * core + 0.32 * halo;',
    '  vec3 col = mix(v_col, vec3(1.0, 0.96, 0.88), core * 0.45 * v_hot);',
    '  gl_FragColor = vec4(col * (v_a * g), 1.0);',
    '}'
  ].join('\n');

  var LVS = 'attribute vec3 a_p; uniform mat4 u_view; uniform mat4 u_proj; void main(){ gl_Position = u_proj * u_view * vec4(a_p, 1.0); }';
  var LFS = 'precision mediump float; void main(){ gl_FragColor = vec4(0.24, 0.30, 0.44, 0.65); }';

  function compileShader(type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function makeProgram(vs, fs) {
    var p = gl.createProgram();
    gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  function buildSprites2d() {
    var N = 32, S = 24, list = [];
    for (var i = 0; i < N; i++) {
      var t = 0.32 + 0.68 * (i / (N - 1));
      var rgb = palRGB(t);
      var hot = Math.max(0, (t - 0.5) * 2);
      var c = document.createElement('canvas');
      c.width = S; c.height = S;
      var cx = c.getContext('2d');
      var img = cx.createImageData(S, S), d = img.data;
      for (var py = 0; py < S; py++) {
        var qy = ((py + 0.5) / S) * 2 - 1;
        for (var px = 0; px < S; px++) {
          var qx = ((px + 0.5) / S) * 2 - 1;
          var r2 = qx * qx + qy * qy;
          if (r2 >= 1) continue;
          var core = Math.exp(-r2 * 13);
          var halo = Math.exp(-r2 * 3);
          var g = 0.68 * core + 0.32 * halo;
          var hm = core * 0.45 * hot;
          var o = (py * S + px) * 4;
          d[o] = Math.round(clamp(lerp(rgb[0], 1.00, hm), 0, 1) * 255);
          d[o + 1] = Math.round(clamp(lerp(rgb[1], 0.96, hm), 0, 1) * 255);
          d[o + 2] = Math.round(clamp(lerp(rgb[2], 0.88, hm), 0, 1) * 255);
          d[o + 3] = Math.round(clamp(g, 0, 1) * 255);
        }
      }
      cx.putImageData(img, 0, 0);
      list.push(c);
    }
    return list;
  }

  function init2dFallback(needFreshCanvas) {
    if (needFreshCanvas) {
      var fresh = document.createElement('canvas');
      fresh.id = cv.id;
      fresh.tabIndex = 0;
      fresh.setAttribute('role', cv.getAttribute('role') || 'img');
      fresh.setAttribute('aria-label', cv.getAttribute('aria-label') || '');
      cv.parentNode.replaceChild(fresh, cv);
      cv = fresh;
      bindCanvasKey(cv);
    }
    gl = null;
    ctx2d = cv.getContext('2d', { alpha: false });
    use2d = !!ctx2d;
    if (use2d && !sprites2d) sprites2d = buildSprites2d();
    setHint();
    dirty = true;
    tick();
  }

  function initWebGL() {
    var opts = { antialias: true, alpha: false, depth: false, powerPreference: 'high-performance' };
    try { gl = cv.getContext('webgl', opts) || cv.getContext('experimental-webgl', opts); } catch (e) { gl = null; }
    if (!gl) { init2dFallback(false); return; }
    try {
      prog = makeProgram(PVS, PFS);
      lprog = makeProgram(LVS, LFS);
    } catch (e) {
      console.warn('assembly384 shader fallback:', e);
      init2dFallback(true);
      return;
    }
    U = {};
    ['u_view', 'u_proj', 'u_u', 'u_upos', 'u_box', 'u_scale', 'u_dpr', 'u_maxPt', 'u_expo'].forEach(function (n) {
      U[n] = gl.getUniformLocation(prog, n);
    });
    LU = { u_view: gl.getUniformLocation(lprog, 'u_view'), u_proj: gl.getUniformLocation(lprog, 'u_proj') };
    A = {
      p0: gl.getAttribLocation(prog, 'a_p0'),
      p1: gl.getAttribLocation(prog, 'a_p1'),
      mc: gl.getAttribLocation(prog, 'a_mc'),
      fade: gl.getAttribLocation(prog, 'a_fade')
    };
    LA = gl.getAttribLocation(lprog, 'a_p');
    var pr = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE);
    maxHwPt = (pr && pr[1]) ? pr[1] : 64;
    lbuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, lbuf);
    gl.bufferData(gl.ARRAY_BUFFER, boxVerts, gl.STATIC_DRAW);

    cv.addEventListener('webglcontextlost', function (e) {
      e.preventDefault();
      init2dFallback(true);
    });
  }

  // ---------------------------------------------------------------- data parsing & transition builder
  function parseModel(buf, counts, rowBytes) {
    var S = counts.length;
    var offsets = new Int32Array(S);
    var centCounts = new Int32Array(S);
    var satCounts = new Int32Array(S);
    var total = 0;
    for (var s = 0; s < S; s++) { offsets[s] = total; total += counts[s]; }
    if (buf.byteLength < total * rowBytes) throw new Error('Binary file shorter than expected');
    var dv = new DataView(buf);
    for (var s2 = 0; s2 < S; s2++) {
      var n = counts[s2], off = offsets[s2], cc = 0;
      for (var i = 0; i < n; i++) {
        if (dv.getUint8((off + i) * rowBytes + 7) & 1) cc++;
      }
      centCounts[s2] = cc;
      satCounts[s2] = n - cc;
    }
    return {
      dv: dv,
      rowBytes: rowBytes,
      counts: counts,
      offsets: offsets,
      centCounts: centCounts,
      satCounts: satCounts,
      verts: new Float32Array(0),
      nv: 0,
      vbo: gl ? gl.createBuffer() : null
    };
  }

  function buildIntervalFor(md, s) {
    var n0 = md.counts[s], n1 = md.counts[s + 1];
    if (n0 === 0 && n1 === 0) { md.nv = 0; return; }
    var off0 = md.offsets[s], off1 = md.offsets[s + 1];
    var dv = md.dv, rb = md.rowBytes;
    var INV16 = 1 / 65536, INV8 = 1 / 255;

    if (bestRow.length < n1) {
      bestRow = new Int32Array(Math.max(n1, 256));
      bestScore = new Int32Array(Math.max(n1, 256));
    }
    for (var j = 0; j < n1; j++) { bestRow[j] = -1; bestScore[j] = -1; }

    // 1. Choose the main progenitor in snapshot s for each halo in s+1
    var i, b, flags, desc, mByte, score;
    for (i = 0; i < n0; i++) {
      b = (off0 + i) * rb;
      flags = dv.getUint8(b + 7);
      if (!(flags & 4) || (flags & 2)) continue;
      desc = dv.getUint32(b + 8, true);
      if (desc >= n1) continue;
      mByte = dv.getUint8(b + 6);
      score = (mByte << 1) | (flags & 1);
      if (score > bestScore[desc]) { bestScore[desc] = score; bestRow[desc] = i; }
    }

    var nNew = 0;
    for (j = 0; j < n1; j++) if (bestRow[j] === -1) nNew++;
    var nv = n0 + nNew;
    var need = nv * 12;
    if (md.verts.length < need) md.verts = new Float32Array(Math.ceil(need * 1.25));
    var v = md.verts, o = 0;

    // 2. Emit every row from snapshot s (surviving, merging, or disappearing)
    for (i = 0; i < n0; i++) {
      b = (off0 + i) * rb;
      var x0 = dv.getUint16(b, true) * INV16;
      var y0 = dv.getUint16(b + 2, true) * INV16;
      var z0 = dv.getUint16(b + 4, true) * INV16;
      var m0 = dv.getUint8(b + 6) * INV8;
      flags = dv.getUint8(b + 7);
      var c0 = flags & 1;
      var hasDesc = (flags & 4) !== 0;
      var merges = (flags & 2) !== 0;
      desc = hasDesc ? dv.getUint32(b + 8, true) : 0xFFFFFFFF;

      if (hasDesc && desc < n1) {
        var b1 = (off1 + desc) * rb;
        var x1 = dv.getUint16(b1, true) * INV16;
        var y1 = dv.getUint16(b1 + 2, true) * INV16;
        var z1 = dv.getUint16(b1 + 4, true) * INV16;
        if (!merges && bestRow[desc] === i) {
          // Surviving main progenitor
          v[o++] = x0; v[o++] = y0; v[o++] = z0;
          v[o++] = x1; v[o++] = y1; v[o++] = z1;
          v[o++] = m0; v[o++] = dv.getUint8(b1 + 6) * INV8;
          v[o++] = c0; v[o++] = dv.getUint8(b1 + 7) & 1;
          v[o++] = 1;  v[o++] = 1;
        } else {
          // Merging satellite (or secondary merger): slide into central and fade
          v[o++] = x0; v[o++] = y0; v[o++] = z0;
          v[o++] = x1; v[o++] = y1; v[o++] = z1;
          v[o++] = m0; v[o++] = m0 * 0.80;
          v[o++] = c0; v[o++] = c0;
          v[o++] = 1;  v[o++] = -1;
        }
      } else {
        // No descendant: fade out in place
        v[o++] = x0; v[o++] = y0; v[o++] = z0;
        v[o++] = x0; v[o++] = y0; v[o++] = z0;
        v[o++] = m0; v[o++] = m0 * 0.85;
        v[o++] = c0; v[o++] = c0;
        v[o++] = 1;  v[o++] = 0;
      }
    }

    // 3. Emit newborn haloes at snapshot s+1 (fade in)
    for (j = 0; j < n1; j++) {
      if (bestRow[j] !== -1) continue;
      b = (off1 + j) * rb;
      var nx = dv.getUint16(b, true) * INV16;
      var ny = dv.getUint16(b + 2, true) * INV16;
      var nz = dv.getUint16(b + 4, true) * INV16;
      var nm = dv.getUint8(b + 6) * INV8;
      var nc = dv.getUint8(b + 7) & 1;
      v[o++] = nx; v[o++] = ny; v[o++] = nz;
      v[o++] = nx; v[o++] = ny; v[o++] = nz;
      v[o++] = nm * 0.85; v[o++] = nm;
      v[o++] = nc; v[o++] = nc;
      v[o++] = 0;  v[o++] = 1;
    }

    md.nv = nv;
    if (gl && md.vbo) {
      gl.bindBuffer(gl.ARRAY_BUFFER, md.vbo);
      gl.bufferData(gl.ARRAY_BUFFER, v.subarray(0, nv * 12), gl.DYNAMIC_DRAW);
    }
  }

  function ensureInterval(s) {
    if (!loaded || s === builtSnap) return;
    buildIntervalFor(models.cdm, s);
    buildIntervalFor(models.wdm, s);
    builtSnap = s;
  }

  function computeMilestones(d) {
    var a = d.a, c = d.counts.cdm, w = d.counts.wdm3000, n = a.length, last = n - 1;
    var firstWdm = -1, wdm100 = -1, wdmHalf = -1, peakCdm = 0;
    var halfTarget = 0.5 * w[last];
    for (var i = 0; i < n; i++) {
      if (firstWdm < 0 && w[i] > 0) firstWdm = i;
      if (wdm100 < 0 && w[i] >= 100) wdm100 = i;
      if (wdmHalf < 0 && w[i] >= halfTarget && w[last] > 0) wdmHalf = i;
      if (c[i] > c[peakCdm]) peakCdm = i;
    }
    if (firstWdm < 0) firstWdm = 0;
    if (wdm100 < 0) wdm100 = Math.min(last, firstWdm + 4);
    if (wdmHalf < 0) wdmHalf = Math.floor(last / 2);
    return { firstWdm: firstWdm, wdm100: wdm100, wdmHalf: wdmHalf, peakCdm: peakCdm, last: last };
  }

  // ---------------------------------------------------------------- UI readouts & narration
  function currentState() {
    var s = Math.min(maxPos - 1, Math.max(0, Math.floor(pos)));
    var u = clamp(pos - s, 0, 1);
    var aArr = meta.a;
    var a = aArr[s] * Math.pow(aArr[s + 1] / aArr[s], u);
    var c0 = meta.counts.cdm[s], c1 = meta.counts.cdm[s + 1];
    var w0 = meta.counts.wdm3000[s], w1 = meta.counts.wdm3000[s + 1];
    var nC = lerp(c0, c1, u);
    var nW = lerp(w0, w1, u);
    var centC = models.cdm ? lerp(models.cdm.centCounts[s], models.cdm.centCounts[s + 1], u) : -1;
    var satC = models.cdm ? lerp(models.cdm.satCounts[s], models.cdm.satCounts[s + 1], u) : -1;
    var centW = models.wdm ? lerp(models.wdm.centCounts[s], models.wdm.centCounts[s + 1], u) : -1;
    var satW = models.wdm ? lerp(models.wdm.satCounts[s], models.wdm.satCounts[s + 1], u) : -1;
    return { s: s, u: u, a: a, nC: nC, nW: nW, centC: centC, satC: satC, centW: centW, satW: satW };
  }

  function narrationFor(st) {
    var a = meta.a, c = meta.counts.cdm, w = meta.counts.wdm3000, nmin = meta.nmin;
    var M = milestones, last = M.last;
    var snap = Math.round(pos);
    var stage, text;
    if (pos < M.firstWdm - 0.15) {
      stage = 0;
      text = 'Before the first warm halo: at a = ' + fmtA(a[0]) + ' (z = ' + fmtZ(a[0]) + '), the cold box already holds ' +
        intFmt(c[0]) + ' subhaloes with ≥ ' + nmin + ' particles, while the warm box is still empty — its small-scale ripples were erased.';
    } else if (snap <= M.firstWdm + 2) {
      stage = 1;
      text = 'First warm halo appears at a = ' + fmtA(a[M.firstWdm]) + ' (z = ' + fmtZ(a[M.firstWdm]) + ', ' + fmtT(a[M.firstWdm]) +
        ' Gyr): ' + intFmt(w[M.firstWdm]) + ' warm object against ' + intFmt(c[M.firstWdm]) + ' cold subhaloes (' +
        fmtRatio(c[M.firstWdm], w[M.firstWdm]) + ' as many).';
    } else if (snap < M.wdm100) {
      stage = 2;
      text = 'Delayed warm onset: filaments are already filling with small cold haloes across the ' + BOX +
        ' h⁻¹Mpc box while warm collapse is just beginning around the deepest density peaks.';
    } else if (snap < M.wdmHalf) {
      stage = 3;
      text = 'Warm web takes shape: warm subhaloes pass 100 at a = ' + fmtA(a[M.wdm100]) + ' (z = ' + fmtZ(a[M.wdm100]) +
        ', ' + fmtT(a[M.wdm100]) + ' Gyr), tracing the same large-scale skeleton with ' +
        fmtRatio(c[M.wdm100], w[M.wdm100]) + ' fewer objects than the cold run.';
    } else if (snap < M.peakCdm) {
      stage = 4;
      text = 'Rapid build-up: the warm box crosses half its final count at a = ' + fmtA(a[M.wdmHalf]) + ' (z = ' + fmtZ(a[M.wdmHalf]) +
        ', ' + fmtT(a[M.wdmHalf]) + ' Gyr), while thousands of cold satellites stream along the filaments into growing groups.';
    } else if (pos < last - 0.85) {
      if (snap <= M.peakCdm + 4) {
        stage = 5;
        text = 'Cold count peaks at ' + intFmt(c[M.peakCdm]) + ' around a = ' + fmtA(a[M.peakCdm]) + ' (z = ' + fmtZ(a[M.peakCdm]) +
          ', ' + fmtT(a[M.peakCdm]) + ' Gyr), versus ' + intFmt(w[M.peakCdm]) + ' warm subhaloes (' +
          fmtRatio(c[M.peakCdm], w[M.peakCdm]) + '). From here, mergers slightly outpace new cold haloes crossing ' + nmin + ' particles.';
      } else {
        stage = 6;
        text = 'Late assembly: mergers fold satellites into massive centrals at the knots of the web. Cold hosts keep dense satellite swarms; their warm twins stay comparatively smooth.';
      }
    } else {
      stage = 7;
      var satPart = (models.cdm && models.wdm)
        ? ', including ' + intFmt(models.cdm.satCounts[last]) + ' cold satellites against ' + intFmt(models.wdm.satCounts[last]) + ' warm'
        : '';
      text = 'Today (a = ' + fmtA(a[last]) + ', ' + fmtT(a[last]) + ' Gyr): ' + intFmt(c[last]) + ' cold subhaloes versus ' +
        intFmt(w[last]) + ' warm (' + fmtRatio(c[last], w[last]) + ')' + satPart +
        ' — the missing substructure behind the exclusive-mass bias.';
    }
    return { stage: stage, text: text };
  }

  function announceLive() {
    if (!meta || !liveEl) return;
    var st = currentState();
    var cN = Math.round(st.nC), wN = Math.round(st.nW);
    var rStr = wN > 0 ? ('ratio ' + fmtRatio(cN, wN).replace('×', ' to 1')) : 'no warm haloes yet';
    var nar = narrationFor(st);
    liveEl.textContent = 'Age ' + fmtT(st.a) + ' Gyr, redshift ' + fmtZ(st.a) + ', scale factor ' + fmtA(st.a) +
      '. Cold CDM: ' + intFmt(cN) + ' subhaloes. Warm WDM: ' + intFmt(wN) + ' subhaloes. ' + rStr + '. ' + nar.text;
  }

  function updateUI(forceAnnounce) {
    if (!meta) return;
    var st = currentState();
    var cRound = Math.round(st.nC), wRound = Math.round(st.nW);
    var cStr = intFmt(cRound), wStr = intFmt(wRound);
    nCdmEl.textContent = cStr;
    nWdmEl.textContent = wStr;
    vcC.textContent = cStr;
    vcW.textContent = wStr;
    if (st.centC >= 0) {
      subCdmEl.textContent = intFmt(st.centC) + ' centrals · ' + intFmt(st.satC) + ' satellites';
      subWdmEl.textContent = wRound > 0
        ? (intFmt(st.centW) + ' centrals · ' + intFmt(st.satW) + ' satellites')
        : 'none ≥ ' + meta.nmin + ' particles yet';
    }
    ratioEl.textContent = fmtRatio(st.nC, st.nW);
    ratioSubEl.textContent = st.nW < 0.5 ? 'no warm haloes yet' : 'cold per warm subhalo';
    var ageStr = fmtT(st.a) + ' Gyr';
    ageEl.textContent = ageStr;
    azEl.textContent = 'z = ' + fmtZ(st.a) + ' · a = ' + fmtA(st.a);

    var snapNum = Math.min(meta.a.length, Math.max(1, Math.round(pos) + 1));
    snapBadge.textContent = 'snap ' + snapNum + ' / ' + meta.a.length;

    var sv = Math.round(pos * 100);
    if (+scrub.value !== sv) scrub.value = sv;
    scrub.style.setProperty('--p', (pos / maxPos * 100).toFixed(2) + '%');
    scrub.setAttribute('aria-valuetext', 'a = ' + fmtA(st.a) + ', z = ' + fmtZ(st.a) + ', ' + ageStr + ', CDM ' + cStr + ', WDM ' + wStr);

    var nar = narrationFor(st);
    if (nar.stage !== lastNarrStage) {
      lastNarrStage = nar.stage;
      narrEl.textContent = nar.text;
      announceLive();
    } else if (forceAnnounce) {
      announceLive();
    }
  }

  // ---------------------------------------------------------------- viewport layout & rendering
  function isStacked() {
    return viewMode === 'both' && mqNarrow.matches;
  }
  function updateViewClasses() {
    var single = viewMode !== 'both';
    var stacked = isStacked();
    view.classList.toggle('as-single', single);
    view.classList.toggle('as-stacked', stacked);
    tagC.hidden = viewMode === 'wdm';
    tagW.hidden = viewMode === 'cdm';
    statC.classList.toggle('as-stat-dim', viewMode === 'wdm');
    statW.classList.toggle('as-stat-dim', viewMode === 'cdm');
  }

  function resize() {
    updateViewClasses();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    var w = Math.round(cv.clientWidth * dpr);
    var h = Math.round(cv.clientHeight * dpr);
    if (w > 0 && h > 0 && (cv.width !== w || cv.height !== h)) {
      cv.width = w; cv.height = h;
      dirty = true;
    }
  }

  function getViewports(topDown) {
    var W = cv.width, H = cv.height;
    if (viewMode === 'cdm') return [{ key: 'cdm', x: 0, y: 0, w: W, h: H }];
    if (viewMode === 'wdm') return [{ key: 'wdm', x: 0, y: 0, w: W, h: H }];
    if (isStacked()) {
      var h1 = Math.floor(H / 2), h2 = H - h1;
      if (topDown) {
        return [
          { key: 'cdm', x: 0, y: 0, w: W, h: h1 },
          { key: 'wdm', x: 0, y: h1, w: W, h: h2 }
        ];
      }
      // WebGL y = 0 is bottom: CDM on top, WDM on bottom
      return [
        { key: 'cdm', x: 0, y: h2, w: W, h: h1 },
        { key: 'wdm', x: 0, y: 0, w: W, h: h2 }
      ];
    }
    var w1 = Math.floor(W / 2), w2 = W - w1;
    return [
      { key: 'cdm', x: 0, y: 0, w: w1, h: H },
      { key: 'wdm', x: w1, y: 0, w: w2, h: H }
    ];
  }

  function eyePos() {
    var cp = Math.cos(cam.ph);
    return [
      CENTER[0] + cam.dist * cp * Math.sin(cam.th),
      CENTER[1] + cam.dist * Math.sin(cam.ph),
      CENTER[2] + cam.dist * cp * Math.cos(cam.th)
    ];
  }

  function renderWebGL(V, u, upos, expo) {
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, cv.width, cv.height);
    gl.clearColor(0.012, 0.016, 0.035, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    var vps = getViewports(false);
    var maxPt = Math.min(54 * dpr, maxHwPt);
    gl.enable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);

    for (var k = 0; k < vps.length; k++) {
      var vp = vps[k];
      if (vp.w <= 0 || vp.h <= 0) continue;
      var asp = vp.w / vp.h;
      var fovy = asp < 1 ? 2 * Math.atan(Math.tan(FOV / 2) / asp) : FOV;
      var P = persp(fovy, asp, 0.25, 450);
      var scale = vp.h / (2 * Math.tan(fovy / 2));

      gl.viewport(vp.x, vp.y, vp.w, vp.h);
      gl.scissor(vp.x, vp.y, vp.w, vp.h);

      // 40 Mpc box outline
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(lprog);
      gl.uniformMatrix4fv(LU.u_view, false, V);
      gl.uniformMatrix4fv(LU.u_proj, false, P);
      gl.bindBuffer(gl.ARRAY_BUFFER, lbuf);
      gl.enableVertexAttribArray(LA);
      gl.vertexAttribPointer(LA, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.LINES, 0, 24);
      gl.disableVertexAttribArray(LA);

      // Subhaloes (additive glow)
      var md = loaded ? models[vp.key] : null;
      if (md && md.nv > 0 && md.vbo) {
        gl.blendFunc(gl.ONE, gl.ONE);
        gl.useProgram(prog);
        gl.uniformMatrix4fv(U.u_view, false, V);
        gl.uniformMatrix4fv(U.u_proj, false, P);
        gl.uniform1f(U.u_u, u);
        gl.uniform1f(U.u_upos, upos);
        gl.uniform1f(U.u_box, BOX);
        gl.uniform1f(U.u_scale, scale);
        gl.uniform1f(U.u_dpr, dpr);
        gl.uniform1f(U.u_maxPt, maxPt);
        gl.uniform1f(U.u_expo, expo);

        gl.bindBuffer(gl.ARRAY_BUFFER, md.vbo);
        gl.enableVertexAttribArray(A.p0); gl.vertexAttribPointer(A.p0, 3, gl.FLOAT, false, 48, 0);
        gl.enableVertexAttribArray(A.p1); gl.vertexAttribPointer(A.p1, 3, gl.FLOAT, false, 48, 12);
        gl.enableVertexAttribArray(A.mc); gl.vertexAttribPointer(A.mc, 4, gl.FLOAT, false, 48, 24);
        gl.enableVertexAttribArray(A.fade); gl.vertexAttribPointer(A.fade, 2, gl.FLOAT, false, 48, 40);
        gl.drawArrays(gl.POINTS, 0, md.nv);
        gl.disableVertexAttribArray(A.p0);
        gl.disableVertexAttribArray(A.p1);
        gl.disableVertexAttribArray(A.mc);
        gl.disableVertexAttribArray(A.fade);
      }
    }
    gl.disable(gl.SCISSOR_TEST);
  }

  function render2d(V, u, upos, expo) {
    var W = cv.width, H = cv.height;
    ctx2d.globalCompositeOperation = 'source-over';
    ctx2d.globalAlpha = 1;
    ctx2d.fillStyle = '#03040A';
    ctx2d.fillRect(0, 0, W, H);

    var v0 = V[0], v1 = V[1], v2 = V[2], v4 = V[4], v5 = V[5], v6 = V[6];
    var v8 = V[8], v9 = V[9], v10 = V[10], v12 = V[12], v13 = V[13], v14 = V[14];
    var vps = getViewports(true);
    var uMerge = smooth(0, 1, u);
    var aMerge = 1 - smooth(0.25, 1, u);
    var aFadeOut = 1 - smooth(0, 0.85, u);
    var aFadeIn = smooth(0.15, 1, u);

    for (var k = 0; k < vps.length; k++) {
      var vp = vps[k];
      if (vp.w <= 0 || vp.h <= 0) continue;
      var asp = vp.w / vp.h;
      var fovy = asp < 1 ? 2 * Math.atan(Math.tan(FOV / 2) / asp) : FOV;
      var t = 1 / Math.tan(fovy / 2);
      var p00 = t / asp, p11 = t;
      var scale = vp.h / (2 * Math.tan(fovy / 2));
      var halfW = vp.w * 0.5, halfH = vp.h * 0.5;
      var cx0 = vp.x + halfW, cy0 = vp.y + halfH;

      ctx2d.save();
      ctx2d.beginPath();
      ctx2d.rect(vp.x, vp.y, vp.w, vp.h);
      ctx2d.clip();

      // Box outline
      ctx2d.strokeStyle = 'rgba(61,76,112,0.65)';
      ctx2d.lineWidth = Math.max(1, dpr);
      ctx2d.beginPath();
      for (var e = 0; e < 24; e += 2) {
        var oA = e * 3, oB = (e + 1) * 3;
        var ax = boxVerts[oA], ay = boxVerts[oA + 1], az = boxVerts[oA + 2];
        var bx = boxVerts[oB], by = boxVerts[oB + 1], bz = boxVerts[oB + 2];
        var caz = v2 * ax + v6 * ay + v10 * az + v14;
        var cbz = v2 * bx + v6 * by + v10 * bz + v14;
        if (caz >= -0.25 || cbz >= -0.25) continue;
        var cax = v0 * ax + v4 * ay + v8 * az + v12;
        var cay = v1 * ax + v5 * ay + v9 * az + v13;
        var cbx = v0 * bx + v4 * by + v8 * bz + v12;
        var cby = v1 * bx + v5 * by + v9 * bz + v13;
        ctx2d.moveTo(cx0 + (cax * p00 / -caz) * halfW, cy0 - (cay * p11 / -caz) * halfH);
        ctx2d.lineTo(cx0 + (cbx * p00 / -cbz) * halfW, cy0 - (cby * p11 / -cbz) * halfH);
      }
      ctx2d.stroke();

      // Subhaloes
      var md = loaded ? models[vp.key] : null;
      if (md && md.nv > 0 && sprites2d) {
        var verts = md.verts, nv = md.nv;
        var maxPt = 54 * dpr;
        var xMin = vp.x - maxPt, xMax = vp.x + vp.w + maxPt;
        var yMin = vp.y - maxPt, yMax = vp.y + vp.h + maxPt;
        ctx2d.globalCompositeOperation = 'lighter';
        for (var i = 0; i < nv; i++) {
          var o = i * 12;
          var a0 = verts[o + 10], a1 = verts[o + 11];
          var alpha = 1, tp = upos;
          if (a1 < -0.5) { tp = uMerge; alpha = aMerge; }
          else if (a0 > 0.5 && a1 < 0.5) { alpha = aFadeOut; }
          else if (a0 < 0.5 && a1 > 0.5) { alpha = aFadeIn; }
          if (alpha <= 0.015) continue;

          var x0 = verts[o], y0 = verts[o + 1], z0 = verts[o + 2];
          var dx = verts[o + 3] - x0; dx -= Math.floor(dx + 0.5);
          var dy = verts[o + 4] - y0; dy -= Math.floor(dy + 0.5);
          var dz = verts[o + 5] - z0; dz -= Math.floor(dz + 0.5);
          var px = x0 + dx * tp; px = (px - Math.floor(px)) * BOX;
          var py = y0 + dy * tp; py = (py - Math.floor(py)) * BOX;
          var pz = z0 + dz * tp; pz = (pz - Math.floor(pz)) * BOX;

          var mvz = v2 * px + v6 * py + v10 * pz + v14;
          if (mvz > -0.25) continue;
          var z = -mvz;
          var mvx = v0 * px + v4 * py + v8 * pz + v12;
          var mvy = v1 * px + v5 * py + v9 * pz + v13;
          var sx = cx0 + (mvx * p00 / z) * halfW;
          var sy = cy0 - (mvy * p11 / z) * halfH;
          if (sx < xMin || sx > xMax || sy < yMin || sy > yMax) continue;

          var m = Math.max(0, lerp(verts[o + 6], verts[o + 7], tp));
          var cent = clamp(lerp(verts[o + 8], verts[o + 9], tp), 0, 1);
          var worldD = (0.30 + 3.15 * (m > 0 ? Math.pow(m, 1.45) : 0)) * (0.74 + 0.30 * cent);
          var sz = worldD * scale / z;
          var minPt = (2.0 + 0.8 * cent) * dpr;
          var cl = clamp(sz, minPt, maxPt);
          var pt = lerp(0.36 + 0.52 * (m > 0 ? Math.pow(m, 0.78) : 0), 0.54 + 0.46 * (m > 0 ? Math.pow(m, 0.72) : 0), cent);
          var df = clamp(1.38 - z / 155, 0.44, 1.15);
          var sub = Math.min(1, sz / minPt);
          var base = lerp(0.26 + 0.34 * m, 0.74 + 0.56 * m, cent);
          var intensity = Math.min(1, base * alpha * df * (0.50 + 0.50 * sub) * expo);
          if (intensity <= 0.015) continue;

          var si = clamp(Math.round((pt - 0.32) / 0.68 * 31), 0, 31);
          var r = cl * 0.5;
          ctx2d.globalAlpha = intensity;
          ctx2d.drawImage(sprites2d[si], sx - r, sy - r, cl, cl);
        }
      }
      ctx2d.restore();
    }
  }

  function render() {
    resize();
    if (cv.width <= 0 || cv.height <= 0) return;
    var s = 0, u = 0;
    if (loaded) {
      s = Math.min(maxPos - 1, Math.max(0, Math.floor(pos)));
      u = clamp(pos - s, 0, 1);
      ensureInterval(s);
    }
    var upos = easeSnap(u);
    var V = lookAt(eyePos(), CENTER, [0, 1, 0]);
    var expo = clamp(Math.pow(82 / cam.dist, 0.22), 0.76, 1.32);
    if (gl) renderWebGL(V, u, upos, expo);
    else if (use2d) render2d(V, u, upos, expo);
  }

  // ---------------------------------------------------------------- animation loop
  function tick() { if (!raf && visible && !document.hidden) raf = requestAnimationFrame(frame); }

  function noteInteract() {
    lastInteract = performance.now();
    clearTimeout(idleTimer);
    if (spin) {
      idleTimer = setTimeout(function () { if (spin && visible && !dragging) tick(); }, IDLE_DELAY + 40);
    }
  }

  function frame(now) {
    raf = 0;
    var dt = lastT ? Math.min(0.05, (now - lastT) / 1000) : 0;
    lastT = now;
    var keepGoing = false;

    if (stepTween && loaded) {
      var k = clamp((now - stepTween.t0) / stepTween.dur, 0, 1);
      pos = lerp(stepTween.from, stepTween.to, easeCubic(k));
      updateUI(k >= 1);
      dirty = true;
      if (k >= 1) stepTween = null;
      else keepGoing = true;
    } else if (playing && loaded) {
      if (holdLeft > 0) {
        holdLeft -= dt;
        if (holdLeft <= 0) {
          pos = 0;
          lastNarrStage = -1;
          updateUI(false);
          dirty = true;
        }
      } else {
        pos += (maxPos / DURATION) * speed * dt;
        if (pos >= maxPos) {
          pos = maxPos;
          holdLeft = HOLD_END;
          updateUI(true);
        } else {
          updateUI(false);
        }
        dirty = true;
      }
      keepGoing = true;
    }

    if (spin && !dragging && (now - lastInteract > IDLE_DELAY)) {
      cam.th += dt * 0.08;
      dirty = true;
      keepGoing = true;
    }

    if (dirty && visible) {
      render();
      dirty = false;
    }

    if ((keepGoing || dirty) && visible && !document.hidden) tick();
    else lastT = 0;
  }

  // ---------------------------------------------------------------- playback & controls
  function setPlaying(on, silent) {
    if (!loaded && on) return;
    stepTween = null;
    holdLeft = 0;
    if (on && pos >= maxPos - 0.001) { pos = 0; lastNarrStage = -1; }
    playing = !!on;
    playBtn.setAttribute('aria-pressed', playing ? 'true' : 'false');
    playBtn.setAttribute('aria-label', playing ? 'Pause' : 'Play');
    playIcon.innerHTML = playing ? PAUSE_SVG : PLAY_SVG;
    if (!playing && !silent && loaded) announceLive();
    if (playing) { dirty = true; tick(); }
  }

  function stepBy(dir) {
    if (!loaded) return;
    setPlaying(false, true);
    var target = dir > 0
      ? Math.min(maxPos, Math.floor(pos + 0.001) + 1)
      : Math.max(0, Math.ceil(pos - 0.001) - 1);
    if (Math.abs(target - pos) < 0.0005) return;
    if (RM.matches) {
      pos = target;
      updateUI(true);
      dirty = true;
      tick();
    } else {
      stepTween = { from: pos, to: target, t0: performance.now(), dur: 420 };
      tick();
    }
  }

  function setHint(errMsg) {
    if (errMsg) { hint.textContent = errMsg; hint.hidden = false; return; }
    if (!loaded) { hint.textContent = 'Loading subhalo time-lapse…'; hint.hidden = false; return; }
    var prefix = use2d ? '2D canvas fallback · ' : '';
    if (coarse && !active) {
      hint.textContent = prefix + 'tap below to orbit in 3D';
    } else {
      hint.textContent = prefix + 'drag to orbit · scroll or pinch to zoom';
    }
    hint.hidden = false;
  }

  playBtn.addEventListener('click', function () { setPlaying(!playing, false); });
  prevBtn.addEventListener('click', function () { stepBy(-1); });
  nextBtn.addEventListener('click', function () { stepBy(1); });

  scrub.addEventListener('input', function () {
    if (!loaded) return;
    setPlaying(false, true);
    pos = clamp(+scrub.value / 100, 0, maxPos);
    updateUI(false);
    dirty = true;
    tick();
  });
  scrub.addEventListener('change', function () {
    if (loaded) announceLive();
  });

  speedSeg.addEventListener('click', function (e) {
    var b = e.target.closest('button'); if (!b) return;
    speed = +b.getAttribute('data-sp') || 1;
    [].forEach.call(speedSeg.querySelectorAll('button'), function (x) {
      x.setAttribute('aria-pressed', x === b ? 'true' : 'false');
    });
  });

  modeSeg.addEventListener('click', function (e) {
    var b = e.target.closest('button'); if (!b) return;
    viewMode = b.getAttribute('data-mode') || 'both';
    [].forEach.call(modeSeg.querySelectorAll('button'), function (x) {
      x.setAttribute('aria-pressed', x === b ? 'true' : 'false');
    });
    updateViewClasses();
    resize();
    dirty = true;
    tick();
    if (loaded) announceLive();
  });

  spinChk.addEventListener('change', function (e) {
    spin = !!e.target.checked;
    if (spin) { lastInteract = 0; tick(); }
  });

  // Camera controls (shared across both viewports)
  var ptrs = new Map(), pinch0 = 0, dist0 = 0;
  function setDist(d) {
    cam.dist = clamp(d, 10, 175);
    noteInteract();
    dirty = true;
    tick();
  }
  function resetCam() {
    cam.th = 0.68; cam.ph = 0.34; cam.dist = 82;
    noteInteract();
    dirty = true;
    tick();
  }

  view.addEventListener('pointerdown', function (e) {
    if (!active) return;
    if (e.target.closest('.zoomb, .as-gate')) return;
    ptrs.set(e.pointerId, [e.clientX, e.clientY]);
    try { view.setPointerCapture(e.pointerId); } catch (err) {}
    dragging = true;
    view.classList.add('as-dragging');
    noteInteract();
    if (ptrs.size === 2) {
      var pts = Array.from(ptrs.values());
      pinch0 = Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]);
      dist0 = cam.dist;
    }
  });
  view.addEventListener('pointermove', function (e) {
    if (!ptrs.has(e.pointerId)) return;
    var prev = ptrs.get(e.pointerId);
    ptrs.set(e.pointerId, [e.clientX, e.clientY]);
    noteInteract();
    if (ptrs.size === 2 && pinch0) {
      var pts = Array.from(ptrs.values());
      var d = Math.max(10, Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]));
      setDist(dist0 * pinch0 / d);
      return;
    }
    cam.th -= (e.clientX - prev[0]) * 0.0065;
    cam.ph = clamp(cam.ph + (e.clientY - prev[1]) * 0.0065, -1.45, 1.45);
    dirty = true;
    tick();
  });
  function ptrUp(e) {
    if (!ptrs.has(e.pointerId)) return;
    ptrs.delete(e.pointerId);
    if (ptrs.size < 2) pinch0 = 0;
    if (!ptrs.size) {
      dragging = false;
      view.classList.remove('as-dragging');
      noteInteract();
      tick();
    }
  }
  view.addEventListener('pointerup', ptrUp);
  view.addEventListener('pointercancel', ptrUp);

  view.addEventListener('wheel', function (e) {
    if (!active) return;
    e.preventDefault();
    setDist(cam.dist * Math.exp(e.deltaY * 0.0012));
  }, { passive: false });

  function onCanvasKey(e) {
    var k = e.key;
    if (k === 'ArrowLeft') { cam.th += 0.1; noteInteract(); }
    else if (k === 'ArrowRight') { cam.th -= 0.1; noteInteract(); }
    else if (k === 'ArrowUp') { cam.ph = clamp(cam.ph + 0.08, -1.45, 1.45); noteInteract(); }
    else if (k === 'ArrowDown') { cam.ph = clamp(cam.ph - 0.08, -1.45, 1.45); noteInteract(); }
    else if (k === '+' || k === '=') setDist(cam.dist / 1.25);
    else if (k === '-' || k === '_') setDist(cam.dist * 1.25);
    else if (k === 'r' || k === 'R' || k === '0') resetCam();
    else if (k === ' ') setPlaying(!playing, false);
    else if (k === '[' || k === ',') stepBy(-1);
    else if (k === ']' || k === '.') stepBy(1);
    else return;
    e.preventDefault();
    dirty = true;
    tick();
  }
  function bindCanvasKey(el) { el.addEventListener('keydown', onCanvasKey); }
  bindCanvasKey(cv);

  $('as-in').addEventListener('click', function () { setDist(cam.dist / 1.35); });
  $('as-out').addEventListener('click', function () { setDist(cam.dist * 1.35); });
  $('as-reset').addEventListener('click', resetCam);

  if (coarse && gate && gateBtn) {
    gate.hidden = false;
    gateBtn.addEventListener('click', function () {
      active = !active;
      gateBtn.setAttribute('aria-pressed', active ? 'true' : 'false');
      view.classList.toggle('as-active', active);
      gateBtn.textContent = active ? 'Done orbiting' : 'Tap to orbit in 3D';
      setHint();
    });
  }

  // ---------------------------------------------------------------- lazy data loading
  function setLoadPct(p) {
    if (!loadBar) return;
    loadBar.style.width = p + '%';
    if (p >= 100) loadBar.style.opacity = '0';
  }
  function fetchJson(url) {
    return fetch(url).then(function (r) { if (!r.ok) throw new Error(url + ' ' + r.status); return r.json(); });
  }
  function fetchBin(url) {
    return fetch(url).then(function (r) { if (!r.ok) throw new Error(url + ' ' + r.status); return r.arrayBuffer(); });
  }

  function loadData() {
    setLoadPct(15);
    var pJson = fetchJson('assets/bb/tl384.json').then(function (d) {
      meta = d;
      BOX = d.box || 40;
      CENTER = [BOX * 0.5, BOX * 0.5, BOX * 0.5];
      boxVerts = makeBoxVerts(BOX);
      if (gl && lbuf) {
        gl.bindBuffer(gl.ARRAY_BUFFER, lbuf);
        gl.bufferData(gl.ARRAY_BUFFER, boxVerts, gl.STATIC_DRAW);
      }
      maxPos = d.a.length - 1;
      scrub.max = String(maxPos * 100);
      milestones = computeMilestones(d);
      var mid = Math.floor(maxPos / 2);
      tick0.textContent = 'a = ' + fmtA(d.a[0]) + ' · z = ' + fmtZ(d.a[0]);
      tickMid.textContent = 'a = ' + fmtA(d.a[mid]) + ' · z = ' + fmtZ(d.a[mid]);
      tick1.textContent = 'today · a = ' + fmtA(d.a[maxPos]);
      setLoadPct(35);
      return d;
    });
    var pCdm = fetchBin('assets/bb/tl384_cdm.bin').then(function (b) { setLoadPct(75); return b; });
    var pWdm = fetchBin('assets/bb/tl384_wdm3000.bin').then(function (b) { setLoadPct(55); return b; });

    Promise.all([pJson, pCdm, pWdm]).then(function (res) {
      var d = res[0], rb = d.row_bytes || 12;
      models.cdm = parseModel(res[1], d.counts.cdm, rb);
      models.wdm = parseModel(res[2], d.counts.wdm3000, rb);
      loaded = true;
      builtSnap = -1;
      setLoadPct(100);
      setHint();

      pos = RM.matches ? maxPos : 0;
      lastNarrStage = -1;
      updateUI(true);
      ensureInterval(Math.min(maxPos - 1, Math.floor(pos)));
      dirty = true;
      if (!RM.matches) setPlaying(true, true);
      else tick();
    }).catch(function (err) {
      console.warn('assembly384 load error:', err);
      setLoadPct(100);
      setHint('The subhalo time-lapse data could not be loaded.');
      narrEl.textContent = 'The subhalo time-lapse data could not be loaded.';
    });
  }

  // ---------------------------------------------------------------- init & observers
  initWebGL();
  updateViewClasses();
  resize();

  if ('ResizeObserver' in window) {
    new ResizeObserver(function () { dirty = true; tick(); }).observe(view);
  }
  window.addEventListener('resize', function () { dirty = true; tick(); });
  document.addEventListener('visibilitychange', function () {
    if (!document.hidden && visible) { lastT = 0; dirty = true; tick(); }
  });

  if ('IntersectionObserver' in window) {
    var started = false;
    new IntersectionObserver(function (es) {
      if (es[0].isIntersecting && !started) { started = true; loadData(); }
    }, { rootMargin: '500px 0px' }).observe(view);
    new IntersectionObserver(function (es) {
      visible = es[0].isIntersecting;
      if (visible) { lastT = 0; dirty = true; tick(); }
    }, { threshold: 0.02 }).observe(view);
  } else {
    visible = true;
    loadData();
  }
})();