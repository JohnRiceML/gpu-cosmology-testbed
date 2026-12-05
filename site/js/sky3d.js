/* 3D particle view: plain WebGL 1, one context, renders on demand.
   assets/p3d.bin holds the same 200k particle IDs at a = 1 in the CDM and the WDM (M_hm = 3000) run of
   seed 42, so every point can be morphed from its CDM position to its WDM position (minimum image). */
(function () {
  'use strict';
  var view = document.getElementById('skyView'), cv = document.getElementById('skyCanvas');
  var hint = document.getElementById('skyHint'), tag = document.getElementById('skyTag'), info = document.getElementById('skyInfo');
  var morphIn = document.getElementById('skyMorph');
  var RM = window.matchMedia ? matchMedia('(prefers-reduced-motion: reduce)') : { matches: false };
  var coarse = window.matchMedia && matchMedia('(pointer: coarse) and (hover: none)').matches;
  var BOX = 20;
  var gl = null;
  try { gl = cv.getContext('webgl', { antialias: false, alpha: false, depth: false, powerPreference: 'high-performance', preserveDrawingBuffer: false }); } catch (e) {}

  function fallback(msg) {
    var fb = document.createElement('div'); fb.className = 'fallback';
    fb.innerHTML = '<img src="assets/tl/poster_cdm.jpg" alt="Projected CDM density at a = 1"><img src="assets/tl/poster_wdm.jpg" alt="Projected WDM density at a = 1">';
    view.appendChild(fb); hint.textContent = msg || 'WebGL is not available: showing the a = 1 projections instead.';
    hint.style.zIndex = 2; cv.style.display = 'none';
  }
  if (!gl) { fallback(); return; }

  // ---------------------------------------------------------------- shaders
  var VS = [
    'attribute vec3 a_pc; attribute vec3 a_pw; attribute float a_dc; attribute float a_dw; attribute float a_role;',
    'uniform mat4 u_view; uniform mat4 u_proj; uniform float u_morph; uniform vec3 u_center; uniform float u_size; uniform float u_scale; uniform float u_mode;',
    'varying vec3 v_col; varying float v_a;',
    'vec3 inferno(float t){ t=clamp(t,0.0,1.0);',
    ' vec3 c0=vec3(0.0002189,0.001651,-0.01948); vec3 c1=vec3(0.1065,0.5639,3.9327); vec3 c2=vec3(11.6025,-3.9728,-15.9424);',
    ' vec3 c3=vec3(-41.7040,17.4364,44.3541); vec3 c4=vec3(77.1629,-33.4024,-81.8073); vec3 c5=vec3(-71.3194,32.6261,73.2095); vec3 c6=vec3(25.1311,-12.2427,-23.0703);',
    ' return c0+t*(c1+t*(c2+t*(c3+t*(c4+t*(c5+t*c6))))); }',
    'vec3 rcol(float r){ if(r<0.5) return vec3(0.33,0.42,0.62); if(r<1.5) return vec3(0.62,0.66,0.76); if(r<2.5) return vec3(0.31,0.82,0.72); return vec3(1.0,0.62,0.27); }',
    'float ralpha(float r){ if(r<0.5) return 0.16; if(r<1.5) return 0.2; if(r<2.5) return 0.09; return 0.9; }',
    'void main(){',
    '  vec3 d = a_pw - a_pc; d -= floor(d + 0.5);',
    '  vec3 p = a_pc + d * u_morph - u_center; p -= floor(p + 0.5);',
    '  vec4 mv = u_view * vec4(p * ' + BOX.toFixed(1) + ', 1.0);',
    '  gl_Position = u_proj * mv;',
    '  float dens = mix(a_dc, a_dw, u_morph);',
    '  float sz = u_size * (0.55 + 1.6 * dens * dens) * u_scale / max(-mv.z, 0.05);',
    '  gl_PointSize = clamp(sz, 1.0, 36.0);',
    '  float shrink = clamp(sz, 1.0, 36.0) / max(sz, 1e-3);', // keep brightness per area when clamped up
    '  if (u_mode < 0.5) { v_col = inferno(0.38 + 0.62 * dens); v_a = (0.55 - 0.25 * dens); }',
    '  else { float rc = mod(a_role, 4.0); float rw = floor(a_role / 4.0 + 0.01);',
    '    v_col = mix(rcol(rc), rcol(rw), u_morph); v_a = mix(ralpha(rc), ralpha(rw), u_morph) * (0.5 + dens); }',
    '  v_a *= min(1.0, 1.0 / shrink);',
    '}'].join('\n');
  var FS = ['precision mediump float; varying vec3 v_col; varying float v_a; uniform float u_bright;',
    'void main(){ vec2 q = gl_PointCoord * 2.0 - 1.0; float r2 = dot(q, q); if (r2 > 1.0) discard;',
    '  float g = exp(-r2 * 3.2); gl_FragColor = vec4(v_col * v_a * g * u_bright, 1.0); }'].join('\n');
  function sh(type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; }
  var prog;
  try {
    prog = gl.createProgram(); gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  } catch (e) { console.warn(e); fallback('The 3D shader could not be compiled on this device.'); return; }
  var LVS = 'attribute vec3 a_p; uniform mat4 u_view; uniform mat4 u_proj; void main(){ gl_Position = u_proj * u_view * vec4(a_p, 1.0); }';
  var LFS = 'precision mediump float; void main(){ gl_FragColor = vec4(0.16, 0.2, 0.3, 1.0); }';
  var lprog = gl.createProgram(); gl.attachShader(lprog, sh(gl.VERTEX_SHADER, LVS)); gl.attachShader(lprog, sh(gl.FRAGMENT_SHADER, LFS)); gl.linkProgram(lprog);
  var LU = { v: gl.getUniformLocation(lprog, 'u_view'), p: gl.getUniformLocation(lprog, 'u_proj') }, LA = gl.getAttribLocation(lprog, 'a_p');
  var edges = [], h = 10, cs = [[-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h], [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]];
  [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]].forEach(function (e) { edges.push.apply(edges, cs[e[0]].concat(cs[e[1]])); });
  var lbuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, lbuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(edges), gl.STATIC_DRAW);
  var bufs = {};
  var U = {}; ['u_view', 'u_proj', 'u_morph', 'u_center', 'u_size', 'u_scale', 'u_mode', 'u_bright'].forEach(function (n) { U[n] = gl.getUniformLocation(prog, n); });
  var A = {}; ['a_pc', 'a_pw', 'a_dc', 'a_dw', 'a_role'].forEach(function (n) { A[n] = gl.getAttribLocation(prog, n); });

  // ---------------------------------------------------------------- math
  function persp(fovy, asp, n, f) { var t = 1 / Math.tan(fovy / 2), nf = 1 / (n - f); return [t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) * nf, -1, 0, 0, 2 * f * n * nf, 0]; }
  function lookAt(e, c, up) {
    var zx = e[0] - c[0], zy = e[1] - c[1], zz = e[2] - c[2], l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
    var xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx; l = Math.hypot(xx, xy, xz); xx /= l; xy /= l; xz /= l;
    var yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return [xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0, -(xx * e[0] + xy * e[1] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]), -(zx * e[0] + zy * e[1] + zz * e[2]), 1];
  }

  // ---------------------------------------------------------------- state
  var cam = { th: 0.7, ph: 0.42, dist: 40, center: [0.5, 0.5, 0.5] };
  var morph = 0, mode = 0, N = 0, drawN = 0, loaded = false, visible = false, spin = !RM.matches, dragging = false, active = !coarse, dirty = true, lastT = 0;
  var FOV = 45 * Math.PI / 180;

  function resize() {
    var dpr = Math.min(window.devicePixelRatio || 1, coarse ? 1.5 : 2), w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
    if (w && (cv.width !== w || cv.height !== h)) { cv.width = w; cv.height = h; dirty = true; tick(); }
  }
  if (window.ResizeObserver) new ResizeObserver(resize).observe(cv); else window.addEventListener('resize', resize);

  function render() {
    if (!loaded) return;
    var W = cv.width, H = cv.height;
    gl.viewport(0, 0, W, H);
    gl.clearColor(0.02, 0.027, 0.047, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    var e = [cam.dist * Math.cos(cam.ph) * Math.sin(cam.th), cam.dist * Math.sin(cam.ph), cam.dist * Math.cos(cam.ph) * Math.cos(cam.th)];
    var V = lookAt(e, [0, 0, 0], [0, 1, 0]), P = persp(FOV, W / H, 0.05, 200);
    gl.disable(gl.BLEND);
    gl.useProgram(lprog); gl.uniformMatrix4fv(LU.v, false, V); gl.uniformMatrix4fv(LU.p, false, P);
    for (var nm in A) if (A[nm] >= 0) gl.disableVertexAttribArray(A[nm]);
    gl.bindBuffer(gl.ARRAY_BUFFER, lbuf); gl.enableVertexAttribArray(LA); gl.vertexAttribPointer(LA, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.LINES, 0, 24); gl.disableVertexAttribArray(LA);
    gl.useProgram(prog);
    for (var bn in bufs) { var q = bufs[bn]; gl.bindBuffer(gl.ARRAY_BUFFER, q[0]); gl.enableVertexAttribArray(A[bn]); gl.vertexAttribPointer(A[bn], q[1], q[2], q[3], 0, 0); }
    gl.uniformMatrix4fv(U.u_view, false, V);
    gl.uniformMatrix4fv(U.u_proj, false, P);
    gl.uniform1f(U.u_morph, morph);
    gl.uniform3fv(U.u_center, cam.center);
    gl.uniform1f(U.u_size, 0.085);
    gl.uniform1f(U.u_scale, H / (2 * Math.tan(FOV / 2)));
    gl.uniform1f(U.u_mode, mode);
    var zoomB = Math.min(1, Math.max(0.1, Math.pow(cam.dist / 40, 0.9)));
    gl.uniform1f(U.u_bright, (drawN < N ? 1.5 : 1.0) * zoomB);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    gl.drawArrays(gl.POINTS, 0, drawN);
    dirty = false;
  }
  var raf = 0;
  function tick() { if (!raf) raf = requestAnimationFrame(frame); }
  function frame(t) {
    raf = 0;
    var dt = lastT ? Math.min(0.05, (t - lastT) / 1000) : 0; lastT = t;
    var animating = spin && visible && !dragging && !document.hidden && loaded;
    if (animating) { cam.th += dt * 0.07; dirty = true; }
    if (dirty && visible) render();
    if (animating || anim) tick(); else lastT = 0;
  }

  // ---------------------------------------------------------------- data
  function load() {
    hint.textContent = 'Loading 200,000 particles…';
    fetch('assets/p3d.bin').then(function (r) { if (!r.ok) throw new Error('p3d.bin ' + r.status); return r.arrayBuffer(); }).then(function (buf) {
      var dv = new DataView(buf);
      if (String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3)) !== 'P3D2') throw new Error('bad p3d.bin');
      N = dv.getUint32(4, true); var NP = dv.getUint32(8, true); BOX = dv.getFloat32(12, true) || 20;
      var off = 32;
      var pc = new Uint16Array(buf, off, 3 * N); off += 6 * N;
      var pw = new Uint16Array(buf, off, 3 * N); off += 6 * N;
      var dc = new Uint8Array(buf, off, N); off += N;
      var dw = new Uint8Array(buf, off, N); off += N;
      var ro = new Uint8Array(buf, off, N);
      function attr(name, data, size, type, norm) {
        var b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        bufs[name] = [b, size, type, norm];
      }
      gl.useProgram(prog);
      attr('a_pc', pc, 3, gl.UNSIGNED_SHORT, true); attr('a_pw', pw, 3, gl.UNSIGNED_SHORT, true);
      attr('a_dc', dc, 1, gl.UNSIGNED_BYTE, true); attr('a_dw', dw, 1, gl.UNSIGNED_BYTE, true); attr('a_role', ro, 1, gl.UNSIGNED_BYTE, false);
      drawN = (coarse || window.innerWidth < 700) ? Math.min(NP, N) : N;
      loaded = true; dirty = true;
      hint.textContent = coarse ? (Math.round(drawN / 1000) + 'k particles') : 'Drag to orbit · click, then scroll or +/− to zoom';
      resize(); tick();
    }).catch(function (e) { console.warn(e); fallback('The particle data could not be loaded.'); });
  }
  var started = false;
  if (window.IntersectionObserver) {
    new IntersectionObserver(function (es) { if (es[0].isIntersecting && !started) { started = true; load(); } }, { rootMargin: '600px 0px' }).observe(view);
    new IntersectionObserver(function (es) { visible = es[0].isIntersecting; if (visible) { dirty = true; tick(); } }, { threshold: 0.05 }).observe(view);
  } else { started = true; visible = true; load(); }
  document.addEventListener('visibilitychange', function () { if (!document.hidden) tick(); });
  cv.addEventListener('webglcontextlost', function (e) { e.preventDefault(); loaded = false; fallback('The 3D view lost its graphics context.'); });

  // ---------------------------------------------------------------- interaction
  var ptrs = new Map(), pinch0 = 0, dist0 = 0;
  function setDist(d) { cam.dist = Math.min(70, Math.max(1.2, d)); dirty = true; tick(); }
  cv.addEventListener('pointerdown', function (e) {
    if (!active) return;
    ptrs.set(e.pointerId, [e.clientX, e.clientY]); try { cv.setPointerCapture(e.pointerId); } catch (er) {}
    dragging = true; view.classList.add('dragging');
    if (ptrs.size === 2) { var p = Array.from(ptrs.values()); pinch0 = Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]); dist0 = cam.dist; }
  });
  cv.addEventListener('pointermove', function (e) {
    if (!ptrs.has(e.pointerId)) return;
    var prev = ptrs.get(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]);
    if (ptrs.size === 2) { var p = Array.from(ptrs.values()), d = Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]); if (pinch0) setDist(dist0 * pinch0 / d); return; }
    cam.th -= (e.clientX - prev[0]) * 0.006; cam.ph = Math.max(-1.45, Math.min(1.45, cam.ph + (e.clientY - prev[1]) * 0.006));
    dirty = true; tick();
  });
  function up(e) { ptrs.delete(e.pointerId); if (ptrs.size < 2) pinch0 = 0; if (!ptrs.size) { dragging = false; view.classList.remove('dragging'); tick(); } }
  cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
  cv.addEventListener('wheel', function (e) { if (document.activeElement !== cv) return; e.preventDefault(); setDist(cam.dist * Math.exp(e.deltaY * 0.0012)); }, { passive: false });
  cv.addEventListener('keydown', function (e) {
    var k = e.key, h = true;
    if (k === 'ArrowLeft') cam.th += 0.08; else if (k === 'ArrowRight') cam.th -= 0.08;
    else if (k === 'ArrowUp') cam.ph = Math.min(1.45, cam.ph + 0.06); else if (k === 'ArrowDown') cam.ph = Math.max(-1.45, cam.ph - 0.06);
    else if (k === '+' || k === '=') setDist(cam.dist / 1.15); else if (k === '-' || k === '_') setDist(cam.dist * 1.15);
    else if (k === 'w' || k === 'W') setMorph(morph < 0.5 ? 1 : 0, true);
    else h = false;
    if (h) { e.preventDefault(); dirty = true; tick(); }
  });
  document.getElementById('skyIn').addEventListener('click', function () { flyTo(null, cam.dist / 1.35); });
  document.getElementById('skyOut').addEventListener('click', function () { flyTo(null, cam.dist * 1.35); });

  // phones: page scroll keeps working until the reader opts in
  var gate = document.getElementById('skyGate'), gateBtn = document.getElementById('skyGateBtn');
  if (coarse) {
    gate.hidden = false;
    gateBtn.addEventListener('click', function () {
      active = !active; view.classList.toggle('active', active);
      gateBtn.textContent = active ? 'Done · back to scrolling' : 'Tap to explore in 3D';
      if (active) hint.textContent = 'One finger orbits · pinch zooms';
    });
  }

  // ---------------------------------------------------------------- morph + colour
  var anim = null;
  function setMorph(v, animate) {
    if (anim) { anim.stop = true; anim = null; }
    if (!animate || RM.matches) { morph = v; morphUI(); dirty = true; tick(); return; }
    var a = morph, t0 = performance.now(), dur = 1400 * Math.abs(v - a) + 200, me = { stop: false };
    anim = me;
    (function step(t) {
      if (me.stop) return;
      var k = Math.min(1, (t - t0) / dur), e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
      morph = a + (v - a) * e; morphUI(); dirty = true; render();
      if (k < 1) requestAnimationFrame(step); else { anim = null; tick(); }
    })(t0);
  }
  function morphUI() {
    morphIn.value = Math.round(morph * 1000);
    morphIn.style.setProperty('--p', morph * 100 + '%');
    morphIn.setAttribute('aria-valuetext', morph < 0.01 ? 'cold dark matter positions' : morph > 0.99 ? 'warm dark matter positions' : Math.round(morph * 100) + '% of the way to the warm positions');
    tag.textContent = morph < 0.01 ? 'CDM' : morph > 0.99 ? 'WDM · 0.28 keV' : Math.round(morph * 100) + '% → WDM';
    tag.style.color = morph < 0.5 ? '#9CCBFF' : '#FFB877';
  }
  morphIn.addEventListener('input', function () { setMorph(morphIn.value / 1000, false); });
  document.getElementById('skyCold').addEventListener('click', function () { setMorph(0, true); });
  document.getElementById('skyWarm').addEventListener('click', function () { setMorph(1, true); });
  var key = document.getElementById('skyKey');
  function keyUI() {
    key.innerHTML = mode ? '<span><i style="background:#4FD1B8"></i>bound to a central</span><span><i style="background:#FF9E44"></i>bound to a satellite (subtracted)</span><span><i style="background:#9EA8C2"></i>in a group, unbound</span><span><i style="background:#55698F"></i>outside any group</span>'
      : '<span><i style="background:linear-gradient(90deg,#320a5e,#bc3754,#fcffa4)"></i>brighter and yellower = denser</span>';
  }
  Array.prototype.forEach.call(document.querySelectorAll('[data-color]'), function (b) {
    b.addEventListener('click', function () {
      mode = +b.dataset.color; keyUI(); dirty = true; tick();
      Array.prototype.forEach.call(document.querySelectorAll('[data-color]'), function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
    });
  });
  keyUI(); morphUI();
  document.getElementById('skySpin').checked = spin;
  document.getElementById('skySpin').addEventListener('change', function (e) { spin = e.target.checked; tick(); });

  // ---------------------------------------------------------------- presets
  var flying = null;
  function flyTo(center, dist) {
    if (flying) flying.stop = true;
    var c0 = cam.center.slice(), d0 = cam.dist, c1 = center ? center.map(function (v) { return v / BOX; }) : c0;
    var dc = c1.map(function (v, i) { var d = v - c0[i]; return d - Math.round(d); });
    if (RM.matches) { cam.center = c1.map(function (v) { return v - Math.floor(v); }); cam.dist = dist; dirty = true; tick(); return; }
    var t0 = performance.now(), me = { stop: false }; flying = me;
    (function step(t) {
      if (me.stop) return;
      var k = Math.min(1, (t - t0) / 1100), e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
      cam.center = c0.map(function (v, i) { var x = v + dc[i] * e; return x - Math.floor(x); });
      cam.dist = Math.exp(Math.log(d0) + (Math.log(dist) - Math.log(d0)) * e);
      dirty = true; render();
      if (k < 1) requestAnimationFrame(step); else { flying = null; tick(); }
    })(t0);
  }
  var presetsEl = document.getElementById('skyPresets');
  function addPreset(label, meta, fn) {
    var b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-pressed', 'false');
    b.innerHTML = '<span>' + label + '</span><span class="m">' + meta + '</span>';
    b.addEventListener('click', function () {
      Array.prototype.forEach.call(presetsEl.children, function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
      fn();
    });
    presetsEl.appendChild(b); return b;
  }
  addPreset('Whole box', '20 h⁻¹Mpc', function () { flyTo([10, 10, 10], 40); info.textContent = 'The whole periodic 20 h⁻¹Mpc box at a = 1. Filaments and big haloes match between the runs; the warm run lacks the small clumps.'; }).setAttribute('aria-pressed', 'true');
  addPreset('Most massive halo', 'time-lapse target', function () {
    flyTo([14.0009, 2.6204, 12.4508], 6.5);
    info.textContent = 'The most massive group, the one the time-lapse zoom follows. Slide to Warm: its satellites dissolve into a smoother halo. Try Finder role colouring.';
  });
  document.addEventListener('pairs-ready', function (e) {
    var list = e.detail.L20['3000'].filter(function (p) { return p.seed === 42; });
    if (!list.length) return;
    var s = list.slice().sort(function (a, b) { return a.lr - b.lr; });
    function pairPreset(label, p) {
      var r = Math.exp(p.lr);
      addPreset(label, 'r = ' + r.toFixed(3), function () {
        flyTo(p.pc, 2.2 + 0.0009 * Math.cbrt(p.fc) * 30);
        info.innerHTML = 'Matched pair at M<sub>hm</sub> = 3000, seed 42: FoF ' + p.fc.toLocaleString('en-US') + ' (CDM) and ' + p.fw.toLocaleString('en-US') + ' (WDM) particles, ' +
          p.sc.length + ' and ' + p.sw.length + ' satellites, r = <b>' + r.toFixed(3) + '</b>. <a href="#twin" data-pair="' + p.i + '">Weigh this pair below →</a>';
        var a = info.querySelector('[data-pair]');
        a.addEventListener('click', function () { if (window.CosmoTwin) window.CosmoTwin.select('L20', '3000', p.i); });
      });
    }
    pairPreset('A typical matched pair', s[s.length >> 1]);
    pairPreset('The largest shift (seed 42)', s[s.length - 1]);
  });
})();
