/* 3D fly-through of the 384^3 / L40 big box (a = 1). Plain WebGL 1, renders on demand.
   assets/bb/p384a.bin (+ p384b.bin on desktops) hold the same particle IDs in the CDM and WDM (M_hm 3000)
   runs, so each point morphs from its cold to its warm position. Matched-pair glows come from bigbox.json. */
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var view = $('b3View'), cv = $('b3Canvas');
  if (!view || !cv) return;
  var hint = $('b3Hint'), cap = $('b3Cap'), tagEl = $('b3Tag'), morphIn = $('b3Morph'), tourBtn = $('b3Tour');
  var RM = window.matchMedia ? matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  var coarse = window.matchMedia && matchMedia('(pointer: coarse) and (hover: none)').matches;
  var BOX = 40, C = [20, 20, 20];
  var gl = null;
  try { gl = cv.getContext('webgl', { antialias: false, alpha: false, depth: false, powerPreference: 'high-performance' }); } catch (e) {}
  function fallback(msg) {
    var fb = document.createElement('div'); fb.className = 'b3-fallback';
    fb.innerHTML = '<img src="assets/bb/slab_cdm.jpg" alt="Projected CDM density, big box"><img src="assets/bb/slab_wdm3000.jpg" alt="Projected WDM density, big box">';
    view.appendChild(fb); hint.textContent = msg || 'WebGL is not available: showing the projected slices instead.'; cv.style.display = 'none';
  }
  if (!gl) { fallback(); return; }

  // ---------------------------------------------------------------- shaders
  var PAL = 'vec3 pal(float t){ t=clamp(t,0.0,1.0);' +
    ' vec3 a=vec3(0.06,0.05,0.17), b=vec3(0.30,0.09,0.42), c=vec3(0.75,0.18,0.42), d=vec3(0.98,0.52,0.22), e=vec3(1.0,0.90,0.66);' +
    ' if(t<0.25) return mix(a,b,t/0.25); if(t<0.5) return mix(b,c,(t-0.25)/0.25); if(t<0.75) return mix(c,d,(t-0.5)/0.25); return mix(d,e,(t-0.75)/0.25); }';
  var VS = [
    'attribute vec3 a_pc; attribute vec3 a_pw; attribute float a_dc; attribute float a_dw;',
    'uniform mat4 u_view; uniform mat4 u_proj; uniform float u_morph; uniform float u_size; uniform float u_scale; uniform float u_gain;',
    'varying vec3 v_col; varying float v_a;', PAL,
    'void main(){',
    '  vec3 d = a_pw - a_pc; d -= floor(d + 0.5);',
    '  vec3 p = (a_pc + d * u_morph) * ' + BOX.toFixed(1) + ';',
    '  vec4 mv = u_view * vec4(p, 1.0);',
    '  gl_Position = u_proj * mv;',
    '  float dens = mix(a_dc, a_dw, u_morph);',
    '  float z = max(-mv.z, 0.05);',
    '  float sz = u_size * (0.5 + 1.8 * dens * dens) * u_scale / z;',
    '  float cl = clamp(sz, 1.0, 48.0);',
    '  gl_PointSize = cl;',
    '  v_col = pal(0.18 + 0.82 * dens);',
    '  float e = (0.62 - 0.3 * dens) * u_gain * clamp(1.5 - z / 110.0, 0.35, 1.0);',
    '  v_a = e * min(1.0, sz) / max(1.0, 0.25 * cl * cl);',
    '  if (mv.z > -0.15) v_a = 0.0;',
    '}'].join('\n');
  var FS = ['precision mediump float; varying vec3 v_col; varying float v_a;',
    'void main(){ vec2 q = gl_PointCoord * 2.0 - 1.0; float r2 = dot(q, q); if (r2 > 1.0) discard;',
    '  gl_FragColor = vec4(v_col * v_a * exp(-r2 * 3.0), 1.0); }'].join('\n');
  // halo glows
  var HVS = ['attribute vec3 a_p; attribute vec3 a_c; attribute float a_r;',
    'uniform mat4 u_view; uniform mat4 u_proj; uniform float u_scale; uniform float u_on; varying vec3 v_c; varying float v_k;',
    'void main(){ vec4 mv = u_view * vec4(a_p, 1.0); gl_Position = u_proj * mv; float z = max(-mv.z, 0.05);',
    '  gl_PointSize = clamp(a_r * 4.0 * u_scale / z, 3.0, 220.0); v_c = a_c; v_k = (mv.z > -0.2) ? 0.0 : u_on; }'].join('\n');
  var HFS = ['precision mediump float; varying vec3 v_c; varying float v_k;',
    'void main(){ vec2 q = gl_PointCoord * 2.0 - 1.0; float r = length(q); if (r > 1.0) discard;',
    '  float ring = smoothstep(0.62, 0.74, r) * (1.0 - smoothstep(0.86, 1.0, r));',
    '  gl_FragColor = vec4(v_c * ring * 0.85 * v_k, 1.0); }'].join('\n');
  var LVS = 'attribute vec3 a_p; uniform mat4 u_view; uniform mat4 u_proj; void main(){ gl_Position = u_proj * u_view * vec4(a_p, 1.0); }';
  var LFS = 'precision mediump float; void main(){ gl_FragColor = vec4(0.14, 0.17, 0.26, 1.0); }';
  function sh(type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; }
  function program(vs, fs) { var p = gl.createProgram(); gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); return p; }
  var prog, hprog, lprog;
  try { prog = program(VS, FS); hprog = program(HVS, HFS); lprog = program(LVS, LFS); }
  catch (e) { console.warn(e); fallback('The 3D shader could not be compiled on this device.'); return; }
  function unis(p, names) { var o = {}; names.forEach(function (n) { o[n] = gl.getUniformLocation(p, n); }); return o; }
  var U = unis(prog, ['u_view', 'u_proj', 'u_morph', 'u_size', 'u_scale', 'u_gain']);
  var HU = unis(hprog, ['u_view', 'u_proj', 'u_scale', 'u_on']);
  var LU = unis(lprog, ['u_view', 'u_proj']);
  var A = {}; ['a_pc', 'a_pw', 'a_dc', 'a_dw'].forEach(function (n) { A[n] = gl.getAttribLocation(prog, n); });
  var HA = { p: gl.getAttribLocation(hprog, 'a_p'), c: gl.getAttribLocation(hprog, 'a_c'), r: gl.getAttribLocation(hprog, 'a_r') };
  var LA = gl.getAttribLocation(lprog, 'a_p');

  // box edges
  var edges = [], cs = [[0, 0, 0], [40, 0, 0], [40, 40, 0], [0, 40, 0], [0, 0, 40], [40, 0, 40], [40, 40, 40], [0, 40, 40]];
  [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]].forEach(function (e) { edges.push.apply(edges, cs[e[0]].concat(cs[e[1]])); });
  var lbuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, lbuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(edges), gl.STATIC_DRAW);

  // ---------------------------------------------------------------- math
  function persp(fovy, asp, n, f) { var t = 1 / Math.tan(fovy / 2), nf = 1 / (n - f); return [t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) * nf, -1, 0, 0, 2 * f * n * nf, 0]; }
  function lookAt(e, c, up) {
    var zx = e[0] - c[0], zy = e[1] - c[1], zz = e[2] - c[2], l = Math.hypot(zx, zy, zz) || 1; zx /= l; zy /= l; zz /= l;
    var xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx; l = Math.hypot(xx, xy, xz) || 1; xx /= l; xy /= l; xz /= l;
    var yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return [xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0, -(xx * e[0] + xy * e[1] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]), -(zx * e[0] + zy * e[1] + zz * e[2]), 1];
  }
  var lerp = function (a, b, t) { return a + (b - a) * t; };
  var lerp3 = function (a, b, t) { return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)]; };
  var ease = function (t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; };

  // ---------------------------------------------------------------- state
  var cam = { target: C.slice(), th: 0.75, ph: 0.38, dist: 68 };
  var morph = 0, N = 0, NA = 0, loaded = false, visible = false, spin = !RM.matches, active = !coarse, dirty = true;
  var halosOn = true, nh = 0, hbuf = null, tour = null, raf = 0, lastT = 0, H0 = null, H0m = '';
  var FOV = 50 * Math.PI / 180;
  function eye() {
    return [cam.target[0] + cam.dist * Math.cos(cam.ph) * Math.sin(cam.th), cam.target[1] + cam.dist * Math.sin(cam.ph), cam.target[2] + cam.dist * Math.cos(cam.ph) * Math.cos(cam.th)];
  }

  function resize() {
    var dpr = Math.min(window.devicePixelRatio || 1, 2), w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; dirty = true; }
  }
  function render() {
    resize();
    gl.viewport(0, 0, cv.width, cv.height);
    gl.clearColor(0.012, 0.016, 0.035, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    if (!loaded) return;
    var E = tour ? tour.eye : eye(), T = tour ? tour.target : cam.target;
    var V = lookAt(E, T, [0, 1, 0]), P = persp(FOV, cv.width / cv.height, 0.05, 400), scale = cv.height / (2 * Math.tan(FOV / 2));
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    // box
    gl.useProgram(lprog); gl.uniformMatrix4fv(LU.u_view, false, V); gl.uniformMatrix4fv(LU.u_proj, false, P);
    gl.bindBuffer(gl.ARRAY_BUFFER, lbuf); gl.enableVertexAttribArray(LA); gl.vertexAttribPointer(LA, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.LINES, 0, 24); gl.disableVertexAttribArray(LA);
    // particles
    gl.useProgram(prog);
    gl.uniformMatrix4fv(U.u_view, false, V); gl.uniformMatrix4fv(U.u_proj, false, P);
    gl.uniform1f(U.u_morph, morph); gl.uniform1f(U.u_scale, scale);
    var dd = Math.hypot(E[0] - T[0], E[1] - T[1], E[2] - T[2]), expo = Math.min(14, Math.max(1, Math.pow(68 / dd, 0.85)));
    var n = N; gl.uniform1f(U.u_size, 0.09 * Math.sqrt(600000 / n)); gl.uniform1f(U.u_gain, Math.sqrt(600000 / n) * expo);
    Object.keys(A).forEach(function (k) { gl.enableVertexAttribArray(A[k]); gl.bindBuffer(gl.ARRAY_BUFFER, bufs[k]); var v3 = k === 'a_pc' || k === 'a_pw'; gl.vertexAttribPointer(A[k], v3 ? 3 : 1, v3 ? gl.UNSIGNED_SHORT : gl.UNSIGNED_BYTE, true, 0, 0); });
    gl.drawArrays(gl.POINTS, 0, n);
    Object.keys(A).forEach(function (k) { gl.disableVertexAttribArray(A[k]); });
    // halo rings
    if (hbuf && halosOn) {
      gl.useProgram(hprog);
      gl.uniformMatrix4fv(HU.u_view, false, V); gl.uniformMatrix4fv(HU.u_proj, false, P); gl.uniform1f(HU.u_scale, scale); gl.uniform1f(HU.u_on, Math.min(1, Math.max(0.3, dd / 25)));
      gl.bindBuffer(gl.ARRAY_BUFFER, hbuf);
      gl.enableVertexAttribArray(HA.p); gl.vertexAttribPointer(HA.p, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(HA.c); gl.vertexAttribPointer(HA.c, 3, gl.FLOAT, false, 28, 12);
      gl.enableVertexAttribArray(HA.r); gl.vertexAttribPointer(HA.r, 1, gl.FLOAT, false, 28, 24);
      gl.drawArrays(gl.POINTS, 0, nh);
      gl.disableVertexAttribArray(HA.p); gl.disableVertexAttribArray(HA.c); gl.disableVertexAttribArray(HA.r);
    }
  }
  var bufs = {};
  function tick() { if (!raf) raf = requestAnimationFrame(frame); }
  function frame(t) {
    raf = 0;
    var dt = lastT ? Math.min(0.05, (t - lastT) / 1000) : 0; lastT = t;
    var moving = false;
    if (tour) { stepTour(t); moving = true; }
    else if (spin && !dragging && visible && loaded) { cam.th += dt * 0.06; moving = true; dirty = true; }
    if (dirty && visible) { render(); dirty = false; }
    if ((moving || dirty) && visible && !document.hidden) tick(); else lastT = 0;
  }

  // ---------------------------------------------------------------- data
  function upload(parts) {
    var n = 0; parts.forEach(function (p) { n += p.n; });
    var pc = new Uint16Array(3 * n), pw = new Uint16Array(3 * n), dc = new Uint8Array(n), dw = new Uint8Array(n), o = 0;
    parts.forEach(function (p) { pc.set(p.pc, 3 * o); pw.set(p.pw, 3 * o); dc.set(p.dc, o); dw.set(p.dw, o); o += p.n; });
    [['a_pc', pc], ['a_pw', pw], ['a_dc', dc], ['a_dw', dw]].forEach(function (x) {
      if (!bufs[x[0]]) bufs[x[0]] = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, bufs[x[0]]); gl.bufferData(gl.ARRAY_BUFFER, x[1], gl.STATIC_DRAW);
    });
    N = n; loaded = true; dirty = true; tick();
  }
  function parse(buf) {
    var h = new DataView(buf), n = h.getUint32(4, true), o = 16;
    var pc = new Uint16Array(buf, o, 3 * n); o += 6 * n;
    var pw = new Uint16Array(buf, o, 3 * n); o += 6 * n;
    var dc = new Uint8Array(buf, o, n); o += n;
    var dw = new Uint8Array(buf, o, n);
    return { n: n, pc: pc, pw: pw, dc: dc, dw: dw };
  }
  function get(url) { return fetch(url).then(function (r) { if (!r.ok) throw new Error(url + ' ' + r.status); return r.arrayBuffer(); }); }
  function load() {
    hint.textContent = 'Loading 220,000 particles…';
    var parts = [];
    get('assets/bb/p384a.bin').then(function (b) {
      parts.push(parse(b)); NA = parts[0].n; upload(parts); setHint();
      if (coarse) return;
      return get('assets/bb/p384b.bin').then(function (b2) { parts.push(parse(b2)); upload(parts); setHint(); });
    }).catch(function (e) { console.warn(e); if (!loaded) fallback('The particle data could not be loaded.'); });
    fetch('assets/bb/bigbox.json').then(function (r) { return r.json(); }).then(function (d) {
      var M = d.markers.wdm3000, z0 = d.slab.z0, arr = new Float32Array(M.length * 7);
      M.forEach(function (m, i) {
        var z = ((z0 + m[2]) % BOX + BOX) % BOX, c = rgb(m[5]);
        arr.set([m[0], m[1], z, c[0], c[1], c[2], m[3]], 7 * i);
      });
      nh = M.length; hbuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, hbuf); gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
      var c0 = d.cuts[0].pos; H0 = [c0[0], c0[1], c0[2]];
      var mm = d.cuts[0].fof_cdm * d.mp_msun_h, e = Math.floor(Math.log10(mm)); H0m = (mm / Math.pow(10, e)).toFixed(1) + '×10' + String(e).replace(/\d/g, function (x) { return '⁰¹²³⁴⁵⁶⁷⁸⁹'[+x]; });
      dirty = true; tick();
    });
  }
  function rgb(r) {
    var l = Math.log(r), t;
    function mx(a, b, s) { return [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s]; }
    if (l >= 0) { t = Math.min(l / Math.log(1.25), 1); return t < 0.5 ? mx([1, 1, 1], [1, 0.62, 0.27], t / 0.5) : mx([1, 0.62, 0.27], [1, 0.31, 0.63], (t - 0.5) / 0.5); }
    t = Math.min(-l / -Math.log(0.85), 1); return mx([1, 1, 1], [0.24, 0.55, 1], t);
  }
  function setHint() {
    hint.textContent = (N === NA ? '220,000' : (N / 1000).toFixed(0) + ',000') + ' of 56.6 M particles' + (coarse && !active ? ' · tap below to explore' : ' · drag to orbit, scroll to zoom');
  }
  function setTag() {
    var w = Math.round(morph * 100);
    tagEl.textContent = w === 0 ? 'CDM' : w === 100 ? 'WDM · M_hm 3000' : 'CDM → WDM ' + w + '%';
    tagEl.style.color = morph < 0.5 ? '#9CCBFF' : '#FFB877';
  }
  if ('IntersectionObserver' in window) {
    var started = false;
    new IntersectionObserver(function (es) { if (es[0].isIntersecting && !started) { started = true; load(); } }, { rootMargin: '500px 0px' }).observe(view);
    new IntersectionObserver(function (es) { visible = es[0].isIntersecting; if (visible) { dirty = true; tick(); } else if (tour) stopTour(); }, { threshold: 0.05 }).observe(view);
  } else { visible = true; load(); }
  document.addEventListener('visibilitychange', function () { if (!document.hidden) tick(); });
  cv.addEventListener('webglcontextlost', function (e) { e.preventDefault(); loaded = false; fallback('The 3D view lost its graphics context.'); });
  window.addEventListener('resize', function () { dirty = true; tick(); });

  // ---------------------------------------------------------------- controls
  var ptrs = new Map(), dragging = false, pinch0 = 0, dist0 = 0;
  function setDist(d) { cam.dist = Math.min(140, Math.max(0.8, d)); dirty = true; tick(); }
  cv.addEventListener('pointerdown', function (e) {
    if (!active) return;
    if (tour) stopTour();
    ptrs.set(e.pointerId, [e.clientX, e.clientY]); cv.setPointerCapture(e.pointerId);
    dragging = true; view.classList.add('dragging');
    if (ptrs.size === 2) { var p = Array.from(ptrs.values()); pinch0 = Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]); dist0 = cam.dist; }
  });
  cv.addEventListener('pointermove', function (e) {
    if (!ptrs.has(e.pointerId)) return;
    var prev = ptrs.get(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]);
    if (ptrs.size === 2 && pinch0) { var p = Array.from(ptrs.values()); setDist(dist0 * pinch0 / Math.max(10, Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]))); return; }
    cam.th -= (e.clientX - prev[0]) * 0.006; cam.ph = Math.max(-1.45, Math.min(1.45, cam.ph + (e.clientY - prev[1]) * 0.006));
    dirty = true; tick();
  });
  function up(e) { ptrs.delete(e.pointerId); if (ptrs.size < 2) pinch0 = 0; if (!ptrs.size) { dragging = false; view.classList.remove('dragging'); tick(); } }
  cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
  cv.addEventListener('wheel', function (e) { if (!active) return; if (tour) stopTour(); e.preventDefault(); setDist(cam.dist * Math.exp(e.deltaY * 0.0012)); }, { passive: false });
  cv.addEventListener('keydown', function (e) {
    var k = e.key;
    if (k === 'ArrowLeft') cam.th += 0.1; else if (k === 'ArrowRight') cam.th -= 0.1;
    else if (k === 'ArrowUp') cam.ph = Math.min(1.45, cam.ph + 0.08); else if (k === 'ArrowDown') cam.ph = Math.max(-1.45, cam.ph - 0.08);
    else if (k === '+' || k === '=') setDist(cam.dist / 1.25); else if (k === '-' || k === '_') setDist(cam.dist * 1.25);
    else if (k === 'w' || k === 'W') setMorph(1, true); else if (k === 'c' || k === 'C') setMorph(0, true);
    else return;
    if (tour) stopTour();
    e.preventDefault(); dirty = true; tick();
  });
  $('b3In').addEventListener('click', function () { if (tour) stopTour(); setDist(cam.dist / 1.4); });
  $('b3Out').addEventListener('click', function () { if (tour) stopTour(); setDist(cam.dist * 1.4); });
  var gate = $('b3Gate');
  if (coarse) {
    gate.hidden = false;
    gate.querySelector('button').addEventListener('click', function () {
      active = !active; this.setAttribute('aria-pressed', active); view.classList.toggle('active', active);
      this.textContent = active ? 'Done exploring' : 'Tap to explore in 3D'; setHint();
    });
  }

  var animM = 0;
  function setMorph(v, animate) {
    cancelAnimationFrame(animM);
    if (!animate || RM.matches) { morph = v; morphUI(); dirty = true; tick(); return; }
    var m0 = morph, t0 = performance.now(), dur = 1600;
    (function step(t) { var k = Math.min(1, (t - t0) / dur); morph = lerp(m0, v, ease(k)); morphUI(); dirty = true; tick(); if (k < 1) animM = requestAnimationFrame(step); })(t0);
  }
  function morphUI() { morphIn.value = Math.round(morph * 1000); setTag(); }
  morphIn.addEventListener('input', function () { if (tour) stopTour(); setMorph(morphIn.value / 1000, false); });
  $('b3Cold').addEventListener('click', function () { setMorph(0, true); });
  $('b3Warm').addEventListener('click', function () { setMorph(1, true); });
  $('b3Halos').addEventListener('change', function (e) { halosOn = e.target.checked; dirty = true; tick(); });
  $('b3Spin').addEventListener('change', function (e) { spin = e.target.checked; tick(); });

  // ---------------------------------------------------------------- guided fly-through
  function keys() {
    var H = H0 || [20, 20, 20];
    var far = [C[0] + 58, C[1] + 30, C[2] + 50];
    var sub = function (a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; };
    return [
      { eye: far, target: C, m: 0, d: 0, text: 'The whole big box: 40 h⁻¹Mpc on a side, about 190 million light-years. Each dot stands for about ' + Math.round(56623104 / N) + ' of the run’s 56.6 million particles, brighter where matter is denser.' },
      { eye: sub(C, [38, 6, -30]), target: C, m: 0, d: 7000, text: 'Gravity has pulled the once-smooth matter into a cosmic web: walls, long filaments, and knots where they cross. Empty voids fill the space between.' },
      { eye: sub(H, [11, 4, 9]), target: H, m: 0, d: 7000, text: 'Diving toward the most massive matched halo in the box, ' + H0m + ' h⁻¹ solar masses, where several filaments meet. Rings mark matched halo pairs, coloured by their double ratio.' },
      { eye: sub(H, [2.6, 1.0, 2.0]), target: H, m: 0, d: 6000, text: 'Cold dark matter, up close: the halo is swarming with small satellite clumps. The halo finder counts each one and subtracts it from the central’s exclusive mass.' },
      { eye: sub(H, [2.0, 1.4, -2.6]), target: H, m: 1, d: 7000, text: 'Now the warm twin, grown from the same initial ripples. The halo is still there, in the same place, but most of the small clumps never formed.' },
      { eye: sub(H, [-2.8, 0.6, -1.6]), target: H, m: 1, d: 6000, text: 'With fewer satellites to subtract, the warm halo keeps a larger share of its own group. That difference is the double ratio: above 1 for most pairs in the box.' },
      { eye: sub(H, [-3.0, 1.2, 1.8]), target: H, m: 0, d: 5000, text: 'Back to cold: the clumps return. How many of them the finder can see, its depth, sets how big the bias gets.' },
      { eye: [C[0] - 52, C[1] + 26, C[2] + 58], target: C, m: 0.5, d: 8000, text: 'Pulling out, halfway between cold and warm. On large scales the two universes are the same web; they differ only in the small things inside it.' }
    ];
  }
  function startTour() {
    if (!loaded) return;
    var K = keys(), t0 = performance.now(), dur = 0;
    K.forEach(function (k) { dur += k.d; });
    K[0].eye = eye(); K[0].target = cam.target.slice(); K[0].m = morph; K[0].d = 0;
    tour = { K: K, t0: t0 + 5000, i: -1, eye: K[0].eye, target: K[0].target, hold: 0 };
    showCap(K[0].text, 1, K.length); tour.i = 0;
    tourBtn.setAttribute('aria-pressed', 'true'); tourBtn.textContent = 'Stop the fly-through';
    view.classList.add('touring'); spinWas = spin; spin = false;
    tick();
  }
  var spinWas = true;
  function stepTour(t) {
    var K = tour.K, el = t - tour.t0, acc = 0, i = 1;
    if (el < 0) { dirty = true; return; }
    var HOLD = 1800; // linger on each stop
    for (i = 1; i < K.length; i++) { if (el < acc + K[i].d + HOLD) break; acc += K[i].d + HOLD; }
    if (i >= K.length) { var last = K[K.length - 1]; endTour(last); return; }
    var a = K[i - 1], b = K[i], k = ease(Math.min(1, (el - acc) / b.d));
    tour.eye = lerp3(a.eye, b.eye, k); tour.target = lerp3(a.target, b.target, k);
    morph = lerp(a.m, b.m, k); morphUI();
    if (tour.i !== i) { tour.i = i; showCap(b.text, i + 1, K.length); }
    dirty = true;
  }
  function showCap(text, i, n) {
    cap.classList.remove('in'); void cap.offsetWidth;
    cap.innerHTML = '<span class="b3-step">' + i + ' / ' + n + '</span>' + text; cap.hidden = false; cap.classList.add('in');
  }
  function endTour(last) {
    // hand the final camera back to orbit mode
    var e = tour.eye, T = tour.target, dx = e[0] - T[0], dy = e[1] - T[1], dz = e[2] - T[2];
    cam.target = T.slice(); cam.dist = Math.hypot(dx, dy, dz); cam.ph = Math.asin(dy / cam.dist); cam.th = Math.atan2(dx, dz);
    tour = null; spin = spinWas; view.classList.remove('touring');
    tourBtn.setAttribute('aria-pressed', 'false'); tourBtn.textContent = 'Replay the fly-through';
    setTimeout(function () { if (!tour) cap.hidden = true; }, 4000);
    dirty = true; tick();
  }
  function stopTour() { if (tour) endTour(); cap.hidden = true; }
  tourBtn.addEventListener('click', function () { if (tour) stopTour(); else startTour(); });
  $('b3Home').addEventListener('click', function () { stopTour(); cam.target = C.slice(); cam.dist = 68; cam.th = 0.75; cam.ph = 0.38; dirty = true; tick(); });
  $('b3Big').addEventListener('click', function () { stopTour(); if (H0) { cam.target = H0.slice(); cam.dist = 4.2; dirty = true; tick(); } });
  setTag();
})();
