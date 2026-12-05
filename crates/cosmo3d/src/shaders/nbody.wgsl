// 3D Gaussian-split P3M gravity in comoving coordinates (see src/gpu.rs for the equations).
//
// Mesh: P^3 nodes over the periodic box [0, L)^3, node spacing h = L/P, nodes at i h.
// Index idx = x + P (y + P z). FFTs are unnormalised (forward e^{-ikx}); the Poisson kernel
// multiplies by 1/P^3 so that the inverse transforms return the acceleration directly.
// {{P}}, {{LOGP}}, {{B}} are substituted by the host.

const P: u32 = {{P}}u;
const LOGP: u32 = {{LOGP}}u;
const B: u32 = {{B}}u;          // lines per FFT workgroup (B * P = 2048)
const BP: u32 = 2048u;
const WG: u32 = 256u;
const PI: f32 = 3.14159265358979;
const PPW: u32 = 64u;           // PP workgroup size (i-particles per work item)

struct Particle {
    pos: vec4<f32>, // displacement s = x - q (wrapped into [-L/2, L/2))
    vel: vec4<f32>, // canonical momentum p = a^2 dx/dt (code units, H0 = 1)
};

struct Params {
    np: u32,
    side: u32,
    units: u32,
    chain_n: u32,
    pp_base: u32,
    pp_on: u32,
    pm_on: u32,
    n_items: u32,     // upper bound on PP work items
    box_l: f32,
    inv_cell: f32,    // P / L
    lat: f32,         // L / side (lattice spacing)
    poisson_c: f32,   // 3/2 Omega_m:  laplacian(Phi) = C delta
    kick: f32,
    drift: f32,
    rs: f32,          // Gaussian split scale r_s
    r_cut: f32,
    eps: f32,         // Plummer softening
    g_pp: f32,        // G m = C L^3 / (4 pi N)
    mass_norm: f32,   // fixed-point units -> rho / rho_mean
    inv_chain_cell: f32,
    g_thresh: f32,
    ratio: u32,       // mesh nodes per lattice spacing (P / side, integer)
    mesh_offset: f32, // mesh node j at (j + mesh_offset) h
    _p2: f32,
};

@group(0) @binding(0) var<uniform> cp: Params;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> dens: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> grid_a: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> grid_b: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> tw: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> chain_count: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> chain_off: array<u32>;
@group(0) @binding(8) var<storage, read_write> chunk_off: array<u32>;
@group(0) @binding(9) var<storage, read_write> block_sum: array<u32>;   // 2 x 1024
@group(0) @binding(10) var<storage, read_write> cell_rank: array<vec2<u32>>;
@group(0) @binding(11) var<storage, read_write> sorted_pos: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> sorted_idx: array<u32>;
@group(0) @binding(13) var<storage, read_write> acc_pp: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> stats: array<atomic<u32>, 4>;

// ------------------------------------------------------------------ helpers

fn pidx(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.y * (nwg.x * WG) + gid.x;
}

fn lattice_q(i: u32) -> vec3<f32> {
    let n = cp.side;
    return vec3<f32>(f32(i % n), f32((i / n) % n), f32(i / (n * n))) * cp.lat;
}

// minimum-image wrap of a displacement into [-L/2, L/2)
fn wrap_disp(s: vec3<f32>) -> vec3<f32> {
    return s - cp.box_l * floor(s / cp.box_l + vec3<f32>(0.5));
}

// wrap into [0, L)
fn wrap_pos(x: vec3<f32>) -> vec3<f32> {
    let l = cp.box_l;
    var y = x - l * floor(x / l);
    y = select(y, vec3<f32>(0.0), y >= vec3<f32>(l));
    y = select(y, vec3<f32>(0.0), y < vec3<f32>(0.0));
    return y;
}

fn pos_of(i: u32) -> vec3<f32> {
    return wrap_pos(lattice_q(i) + particles[i].pos.xyz);
}

fn wrapi(i: i32) -> u32 {
    let n = i32(P);
    return u32(((i % n) + n) % n);
}

fn midx(x: u32, y: u32, z: u32) -> u32 {
    return x + P * (y + P * z);
}

// ------------------------------------------------------------------ CIC deposit

// 8 CIC weights in fixed-point units summing to exactly `units` (largest-remainder rounding:
// floor every weight, give the leftover units to the largest remainders, ties to the lower
// corner index). Per particle and integer, so the atomic deposit is order independent.
// Corner c: bit 0 = +x, bit 1 = +y, bit 2 = +z. Mirrored by gpu::cic8_units (unit test).
fn cic8(f: vec3<f32>, units: u32) -> array<u32, 8> {
    let s = f32(units);
    var x: array<f32, 8>;
    var r: array<f32, 8>;
    var w: array<u32, 8>;
    var sum = 0u;
    for (var c = 0u; c < 8u; c = c + 1u) {
        let wx = select(1.0 - f.x, f.x, (c & 1u) != 0u);
        let wy = select(1.0 - f.y, f.y, (c & 2u) != 0u);
        let wz = select(1.0 - f.z, f.z, (c & 4u) != 0u);
        x[c] = wx * wy * wz * s;
        let fl = floor(x[c]);
        r[c] = x[c] - fl;
        w[c] = u32(fl);
        sum = sum + w[c];
    }
    let d = max(i32(units) - i32(sum), 0);
    for (var c = 0u; c < 8u; c = c + 1u) {
        var rank = 0;
        for (var j = 0u; j < 8u; j = j + 1u) {
            if (j != c && (r[j] > r[c] || (r[j] == r[c] && j < c))) {
                rank = rank + 1;
            }
        }
        if (rank < d) {
            w[c] = w[c] + 1u;
        }
    }
    return w;
}

// Mesh cell and CIC fraction of particle i, computed relative to its lattice node (an exact
// mesh node, ratio * lattice index) so that f keeps the full f32 precision of the small
// displacement s instead of that of an absolute coordinate ~ P.
struct MeshPos {
    base: vec3<i32>,
    f: vec3<f32>,
};

fn mesh_pos(i: u32, s: vec3<f32>) -> MeshPos {
    let n = cp.side;
    let li = vec3<i32>(i32(i % n), i32((i / n) % n), i32(i / (n * n))) * i32(cp.ratio);
    let gs = s * cp.inv_cell - vec3<f32>(cp.mesh_offset);
    let b = floor(gs);
    var m: MeshPos;
    m.base = li + vec3<i32>(b);
    m.f = clamp(gs - b, vec3<f32>(0.0), vec3<f32>(1.0));
    return m;
}

const P3: u32 = P * P * P;

// Deposit into a 64-bit fixed-point grid (lo word dens[i], hi word dens[P^3 + i]): the carry
// is detected from atomicAdd's return value, so the total is exact and order independent.
@compute @workgroup_size(256)
fn deposit(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pidx(gid, nwg);
    if (i >= cp.np) {
        return;
    }
    let mp = mesh_pos(i, particles[i].pos.xyz);
    let w = cic8(mp.f, cp.units);
    for (var c = 0u; c < 8u; c = c + 1u) {
        if (w[c] != 0u) {
            let x = wrapi(mp.base.x + i32(c & 1u));
            let y = wrapi(mp.base.y + i32((c >> 1u) & 1u));
            let z = wrapi(mp.base.z + i32((c >> 2u) & 1u));
            let gi = midx(x, y, z);
            let old = atomicAdd(&dens[gi], w[c]);
            if (old > 0xFFFFFFFFu - w[c]) {
                atomicAdd(&dens[P3 + gi], 1u);
            }
        }
    }
}

// ------------------------------------------------------------------ batched line FFTs

var<workgroup> sre: array<f32, BP>;
var<workgroup> sim: array<f32, BP>;

fn brev(i: u32) -> u32 {
    return reverseBits(i) >> (32u - LOGP);
}

// In-place radix-2 DIT FFT of the B workgroup lines (input in bit-reversed order).
fn fft_lines(lid: u32, inverse: bool) {
    for (var s = 1u; s <= LOGP; s = s + 1u) {
        let half = 1u << (s - 1u);
        let tw_stride = P >> s;
        for (var bt = lid; bt < BP / 2u; bt = bt + WG) {
            let l = bt / (P / 2u);
            let b = bt % (P / 2u);
            let pos = b & (half - 1u);
            let i0 = l * P + ((b >> (s - 1u)) << s) + pos;
            let i1 = i0 + half;
            var w = tw[pos * tw_stride];
            if (inverse) {
                w.y = -w.y;
            }
            let xr = sre[i1];
            let xi = sim[i1];
            let tr = xr * w.x - xi * w.y;
            let ti = xr * w.y + xi * w.x;
            let ar = sre[i0];
            let ai = sim[i0];
            sre[i0] = ar + tr;
            sim[i0] = ai + ti;
            sre[i1] = ar - tr;
            sim[i1] = ai - ti;
        }
        workgroupBarrier();
    }
}

// Thread slot t -> (line l, element e). Along x (axis 0) lines are contiguous; along y/z the
// B lines are adjacent in x, so consecutive threads read consecutive x.
fn slot_le(axis: u32, t: u32) -> vec2<u32> {
    if (axis == 0u) {
        return vec2<u32>(t / P, t % P);
    }
    return vec2<u32>(t % B, t / B);
}

// global index of element e of line l of workgroup (wx, wy)
fn line_idx(axis: u32, wx: u32, wy: u32, l: u32, e: u32) -> u32 {
    if (axis == 0u) {
        return midx(e, wx * B + l, wy);
    } else if (axis == 1u) {
        return midx(wx * B + l, e, wy);
    }
    return midx(wx * B + l, wy, e);
}

fn load_lines(axis: u32, which: u32, wx: u32, wy: u32, lid: u32) {
    for (var t = lid; t < BP; t = t + WG) {
        let le = slot_le(axis, t);
        let gi = line_idx(axis, wx, wy, le.x, le.y);
        var v: vec2<f32>;
        if (which == 0u) {
            v = grid_a[gi];
        } else {
            v = grid_b[gi];
        }
        let si = le.x * P + brev(le.y);
        sre[si] = v.x;
        sim[si] = v.y;
    }
    workgroupBarrier();
}

fn store_lines(axis: u32, which: u32, wx: u32, wy: u32, lid: u32) {
    for (var t = lid; t < BP; t = t + WG) {
        let le = slot_le(axis, t);
        let gi = line_idx(axis, wx, wy, le.x, le.y);
        let v = vec2<f32>(sre[le.x * P + le.y], sim[le.x * P + le.y]);
        if (which == 0u) {
            grid_a[gi] = v;
        } else {
            grid_b[gi] = v;
        }
    }
}

// forward x pass of rho / rho_mean (reading the fixed-point grid also clears it)
@compute @workgroup_size(256)
fn fx_dens(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    for (var t = lid; t < BP; t = t + WG) {
        let le = slot_le(0u, t);
        let gi = line_idx(0u, wid.x, wid.y, le.x, le.y);
        let lo = atomicExchange(&dens[gi], 0u);
        let hi = atomicExchange(&dens[P3 + gi], 0u);
        let v = (f32(hi) * 4294967296.0 + f32(lo)) * cp.mass_norm;
        let si = le.x * P + brev(le.y);
        sre[si] = v;
        sim[si] = 0.0;
    }
    workgroupBarrier();
    fft_lines(lid, false);
    store_lines(0u, 0u, wid.x, wid.y, lid);
}

// forward x pass of a real-space grid already in grid_a (CPU-uploaded tests)
@compute @workgroup_size(256)
fn fx_fwd(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    load_lines(0u, 0u, wid.x, wid.y, lid);
    fft_lines(lid, false);
    store_lines(0u, 0u, wid.x, wid.y, lid);
}

@compute @workgroup_size(256)
fn fy_fwd(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    load_lines(1u, 0u, wid.x, wid.y, lid);
    fft_lines(lid, false);
    store_lines(1u, 0u, wid.x, wid.y, lid);
}

fn mode(i: u32) -> i32 {
    let s = i32(i);
    return select(s, s - i32(P), i >= P / 2u);
}

fn sinc(x: f32) -> f32 {
    if (abs(x) < 1e-4) {
        return 1.0;
    }
    return sin(x) / x;
}

// Forward z pass, then the Green's function. delta_k = F / P^3;
// Phi_k = -C delta_k exp(-k^2 r_s^2) / (k^2 W_cic^2) (deconvolving deposit and interpolation);
// g = -grad Phi:  grid_a <- g_x,k + i g_y,k = Phi_k (k_y - i k_x),  grid_b <- g_z,k = -i k_z Phi_k.
// k = 0 and every mode with a Nyquist index are zeroed.
@compute @workgroup_size(256)
fn fz_poisson(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    load_lines(2u, 0u, wid.x, wid.y, lid);
    fft_lines(lid, false);
    let kf = 2.0 * PI / cp.box_l;
    let h = cp.box_l / f32(P);
    let inv_n3 = 1.0 / (f32(P) * f32(P) * f32(P));
    for (var t = lid; t < BP; t = t + WG) {
        let le = slot_le(2u, t);
        let kx_i = wid.x * B + le.x;
        let ky_i = wid.y;
        let kz_i = le.y;
        let gi = midx(kx_i, ky_i, kz_i);
        let k = kf * vec3<f32>(f32(mode(kx_i)), f32(mode(ky_i)), f32(mode(kz_i)));
        let k2 = dot(k, k);
        var oa = vec2<f32>(0.0);
        var ob = vec2<f32>(0.0);
        if (k2 > 0.0 && kx_i != P / 2u && ky_i != P / 2u && kz_i != P / 2u) {
            let d = vec2<f32>(sre[le.x * P + le.y], sim[le.x * P + le.y]) * inv_n3;
            let sw = sinc(0.5 * k.x * h) * sinc(0.5 * k.y * h) * sinc(0.5 * k.z * h);
            let w2 = sw * sw * sw * sw;
            let phi = d * (-cp.poisson_c * exp(-k2 * cp.rs * cp.rs) / (k2 * w2));
            oa = vec2<f32>(phi.x * k.y + phi.y * k.x, phi.y * k.y - phi.x * k.x);
            ob = vec2<f32>(k.z * phi.y, -k.z * phi.x);
        }
        grid_a[gi] = oa;
        grid_b[gi] = ob;
    }
}

// inverse passes over both grids (wid.z selects the grid)
@compute @workgroup_size(256)
fn fz_inv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    load_lines(2u, wid.z, wid.x, wid.y, lid);
    fft_lines(lid, true);
    store_lines(2u, wid.z, wid.x, wid.y, lid);
}

@compute @workgroup_size(256)
fn fy_inv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    load_lines(1u, wid.z, wid.x, wid.y, lid);
    fft_lines(lid, true);
    store_lines(1u, wid.z, wid.x, wid.y, lid);
}

@compute @workgroup_size(256)
fn fx_inv(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    load_lines(0u, wid.z, wid.x, wid.y, lid);
    fft_lines(lid, true);
    store_lines(0u, wid.z, wid.x, wid.y, lid);
}

// CIC interpolation of the mesh acceleration (grid_a.re, grid_a.im, grid_b.re)
fn accel_at(i: u32, s: vec3<f32>) -> vec3<f32> {
    let mp = mesh_pos(i, s);
    let f = mp.f;
    let ix = mp.base.x;
    let iy = mp.base.y;
    let iz = mp.base.z;
    var acc = vec3<f32>(0.0);
    for (var c = 0u; c < 8u; c = c + 1u) {
        let wx = select(1.0 - f.x, f.x, (c & 1u) != 0u);
        let wy = select(1.0 - f.y, f.y, (c & 2u) != 0u);
        let wz = select(1.0 - f.z, f.z, (c & 4u) != 0u);
        let gi = midx(wrapi(ix + i32(c & 1u)), wrapi(iy + i32((c >> 1u) & 1u)), wrapi(iz + i32((c >> 2u) & 1u)));
        let va = grid_a[gi];
        let vb = grid_b[gi];
        acc = acc + (wx * wy * wz) * vec3<f32>(va.x, va.y, vb.x);
    }
    return acc;
}

// ------------------------------------------------------------------ KDK integrate

// p += g(x) kick; x += p drift (drift = 0: pure synchronising kick before a snapshot).
// stats[0] = max |g| (f32 bits), stats[1] = max |p|, stats[2] = particles with |g| > g_thresh.
@compute @workgroup_size(256)
fn integrate(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pidx(gid, nwg);
    if (i >= cp.np) {
        return;
    }
    var p = particles[i];
    var g = vec3<f32>(0.0);
    if (cp.pm_on != 0u) {
        g = accel_at(i, p.pos.xyz);
    }
    if (cp.pp_on != 0u) {
        g = g + acc_pp[i].xyz;
    }
    let v = p.vel.xyz + g * cp.kick;
    let gm = length(g);
    atomicMax(&stats[0], bitcast<u32>(gm));
    if (gm > cp.g_thresh) {
        atomicAdd(&stats[2], 1u);
    }
    atomicMax(&stats[1], bitcast<u32>(length(v)));
    p.vel = vec4<f32>(v, 0.0);
    p.pos = vec4<f32>(wrap_disp(p.pos.xyz + v * cp.drift), 0.0);
    particles[i] = p;
}

// ------------------------------------------------------------------ P3M short range
//
// Long range on the mesh: Phi_k exp(-k^2 r_s^2). Its real-space complement for a point mass
// (Springel 2005, GADGET-2), with Plummer softening:
//   g_sr(r) = G m r_vec / (r^2 + eps^2)^(3/2) * [erfc(r / 2r_s) + (r / (r_s sqrt(pi))) exp(-r^2 / 4r_s^2)]
// truncated at r_cut. Chaining cells are >= r_cut, so the 27 neighbour cells cover r_cut.

fn chain_cell_of(x: vec3<f32>) -> u32 {
    let n = cp.chain_n;
    let c = min(vec3<u32>(x * cp.inv_chain_cell), vec3<u32>(n - 1u));
    return c.x + n * (c.y + n * c.z);
}

@compute @workgroup_size(256)
fn pp_clear(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pidx(gid, nwg);
    let n = cp.chain_n;
    if (i < n * n * n) {
        atomicStore(&chain_count[i], 0u);
    }
}

@compute @workgroup_size(256)
fn pp_count(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pidx(gid, nwg);
    if (i >= cp.np) {
        return;
    }
    let cell = chain_cell_of(pos_of(i));
    cell_rank[i] = vec2<u32>(cell, atomicAdd(&chain_count[cell], 1u));
}

// Exclusive scans of (count, chunks = ceil(count / PPW)) per cell, blocks of 1024 cells.
var<workgroup> scan_a: array<u32, 256>;
var<workgroup> scan_b: array<u32, 256>;

fn block_scan2(lid: u32, va: u32, vb: u32) -> vec2<u32> {
    scan_a[lid] = va;
    scan_b[lid] = vb;
    workgroupBarrier();
    for (var off = 1u; off < 256u; off = off * 2u) {
        var aa = 0u;
        var ab = 0u;
        if (lid >= off) {
            aa = scan_a[lid - off];
            ab = scan_b[lid - off];
        }
        workgroupBarrier();
        scan_a[lid] = scan_a[lid] + aa;
        scan_b[lid] = scan_b[lid] + ab;
        workgroupBarrier();
    }
    return vec2<u32>(scan_a[lid] - va, scan_b[lid] - vb);
}

fn ncells() -> u32 {
    return cp.chain_n * cp.chain_n * cp.chain_n;
}

@compute @workgroup_size(256)
fn scan_blocks(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let total = ncells();
    let blk = wid.x;
    let base = blk * 1024u + lid * 4u;
    var va: array<u32, 4>;
    var vb: array<u32, 4>;
    var sa = 0u;
    var sb = 0u;
    for (var j = 0u; j < 4u; j = j + 1u) {
        var x = 0u;
        if (base + j < total) {
            x = atomicLoad(&chain_count[base + j]);
        }
        va[j] = x;
        vb[j] = (x + PPW - 1u) / PPW;
        sa = sa + va[j];
        sb = sb + vb[j];
    }
    let ex = block_scan2(lid, sa, sb);
    var ra = ex.x;
    var rb = ex.y;
    for (var j = 0u; j < 4u; j = j + 1u) {
        if (base + j < total) {
            chain_off[base + j] = ra;
            chunk_off[base + j] = rb;
        }
        ra = ra + va[j];
        rb = rb + vb[j];
    }
    if (lid == 255u) {
        block_sum[blk] = ex.x + sa;
        block_sum[1024u + blk] = ex.y + sb;
    }
}

@compute @workgroup_size(256)
fn scan_sums(@builtin(local_invocation_index) lid: u32) {
    let nb = (ncells() + 1023u) / 1024u;
    var va: array<u32, 4>;
    var vb: array<u32, 4>;
    var sa = 0u;
    var sb = 0u;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let k = lid * 4u + j;
        var x = 0u;
        var y = 0u;
        if (k < nb) {
            x = block_sum[k];
            y = block_sum[1024u + k];
        }
        va[j] = x;
        vb[j] = y;
        sa = sa + x;
        sb = sb + y;
    }
    let ex = block_scan2(lid, sa, sb);
    var ra = ex.x;
    var rb = ex.y;
    for (var j = 0u; j < 4u; j = j + 1u) {
        let k = lid * 4u + j;
        if (k < nb) {
            block_sum[k] = ra;
            block_sum[1024u + k] = rb;
        }
        ra = ra + va[j];
        rb = rb + vb[j];
    }
}

@compute @workgroup_size(256)
fn scan_add(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pidx(gid, nwg);
    if (i < ncells()) {
        chain_off[i] = chain_off[i] + block_sum[i / 1024u];
        chunk_off[i] = chunk_off[i] + block_sum[1024u + i / 1024u];
    }
}

@compute @workgroup_size(256)
fn pp_scatter(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pidx(gid, nwg);
    if (i >= cp.np) {
        return;
    }
    let cr = cell_rank[i];
    let slot = chain_off[cr.x] + cr.y;
    sorted_pos[slot] = vec4<f32>(pos_of(i), 0.0);
    sorted_idx[slot] = i;
}

// Deterministic in-cell order: the atomic ranks of pp_count depend on scheduling; replace each
// by the number of same-cell particles with a lower index, then scatter again (ascending id).
@compute @workgroup_size(256)
fn pp_rank(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = pidx(gid, nwg);
    if (t >= cp.np) {
        return;
    }
    let i = sorted_idx[t];
    let cell = cell_rank[i].x;
    let start = chain_off[cell];
    let count = atomicLoad(&chain_count[cell]);
    var r = 0u;
    for (var j = 0u; j < count; j = j + 1u) {
        r = r + select(0u, 1u, sorted_idx[start + j] < i);
    }
    cell_rank[i] = vec2<u32>(cell, r);
}

fn erfc_s(u: f32) -> f32 {
    // erfc(u) e^{u^2} (Abramowitz & Stegun 7.1.26, |err| < 1.5e-7 in erfc)
    let t = 1.0 / (1.0 + 0.3275911 * u);
    return t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
}

var<workgroup> tile: array<vec4<f32>, PPW>;
var<workgroup> wg_item: vec4<u32>;            // cell, first slot, count, valid
var<workgroup> wg_row: array<vec4<u32>, 4>;   // [0].x = number of ranges; [1..3] = (start, len, shift_x bits, _)

fn pp_pair(xi: vec3<f32>, xj: vec3<f32>, rc2: f32, inv2rs: f32, eps2: f32) -> vec3<f32> {
    let d = xj - xi;
    let r2 = dot(d, d);
    if (r2 >= rc2 || r2 == 0.0) {
        return vec3<f32>(0.0);
    }
    let r = sqrt(r2);
    let u = r * inv2rs;
    let s = exp(-u * u) * (erfc_s(u) + 1.1283791671 * u);
    let inv = inverseSqrt(r2 + eps2);
    return d * (cp.g_pp * s * inv * inv * inv);
}

// One workgroup per work item (cell, chunk of PPW particles of that cell). chunk_off is the
// exclusive scan of chunks per cell: the item's cell is the LAST cell with chunk_off <= w.
@compute @workgroup_size(64)
fn pp_force(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let w = cp.pp_base + wid.x;
    let n = cp.chain_n;
    let nc = n * n * n;
    if (lid == 0u) {
        var lo = 0u;
        var hi = nc; // invariant: chunk_off[lo] <= w (chunk_off[0] = 0), answer in [lo, hi)
        while (hi - lo > 1u) {
            let mid = (lo + hi) / 2u;
            if (chunk_off[mid] <= w) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let cnt = atomicLoad(&chain_count[lo]);
        let j = w - chunk_off[lo];
        let first = j * PPW;
        var valid = 0u;
        if (first < cnt) {
            valid = 1u;
        }
        wg_item = vec4<u32>(lo, chain_off[lo] + first, min(PPW, cnt - min(first, cnt)), valid);
    }
    let item = workgroupUniformLoad(&wg_item);
    if (item.w == 0u) {
        return;
    }
    let mine = lid < item.z;
    var xi = vec3<f32>(0.0);
    if (mine) {
        xi = sorted_pos[item.y + lid].xyz;
    }
    let c = item.x;
    let cx = c % n;
    let cy = (c / n) % n;
    let cz = c / (n * n);
    let l = cp.box_l;
    let rc2 = cp.r_cut * cp.r_cut;
    let inv2rs = 0.5 / cp.rs;
    let eps2 = cp.eps * cp.eps;
    var acc = vec3<f32>(0.0);
    for (var r = 0u; r < 9u; r = r + 1u) {
        let dy = i32(r % 3u) - 1;
        let dz = i32(r / 3u) - 1;
        var sy = 0.0;
        var sz = 0.0;
        let ny = u32((i32(cy) + dy + i32(n)) % i32(n));
        let nz = u32((i32(cz) + dz + i32(n)) % i32(n));
        if (i32(cy) + dy < 0) { sy = -l; }
        if (i32(cy) + dy >= i32(n)) { sy = l; }
        if (i32(cz) + dz < 0) { sz = -l; }
        if (i32(cz) + dz >= i32(n)) { sz = l; }
        if (lid == 0u) {
            let row = n * (ny + n * nz);
            if (cx >= 1u && cx + 1u < n) {
                let s0 = chain_off[row + cx - 1u];
                let e0 = chain_off[row + cx + 1u] + atomicLoad(&chain_count[row + cx + 1u]);
                wg_row[0] = vec4<u32>(1u, 0u, 0u, 0u);
                wg_row[1] = vec4<u32>(s0, e0 - s0, bitcast<u32>(0.0), 0u);
            } else {
                wg_row[0] = vec4<u32>(3u, 0u, 0u, 0u);
                for (var dx = 0u; dx < 3u; dx = dx + 1u) {
                    let xx = i32(cx) + i32(dx) - 1;
                    var sx = 0.0;
                    if (xx < 0) { sx = -l; }
                    if (xx >= i32(n)) { sx = l; }
                    let ccell = row + u32((xx + i32(n)) % i32(n));
                    wg_row[1u + dx] = vec4<u32>(chain_off[ccell], atomicLoad(&chain_count[ccell]), bitcast<u32>(sx), 0u);
                }
            }
        }
        let rr = workgroupUniformLoad(&wg_row);
        for (var q = 0u; q < rr[0].x; q = q + 1u) {
            let rg = rr[1u + q];
            let shift = vec4<f32>(bitcast<f32>(rg.z), sy, sz, 0.0);
            for (var b = 0u; b < rg.y; b = b + PPW) {
                if (b + lid < rg.y) {
                    tile[lid] = sorted_pos[rg.x + b + lid] + shift;
                }
                workgroupBarrier();
                let m = min(PPW, rg.y - b);
                if (mine) {
                    for (var j = 0u; j < m; j = j + 1u) {
                        acc = acc + pp_pair(xi, tile[j].xyz, rc2, inv2rs, eps2);
                    }
                }
                workgroupBarrier();
            }
        }
        workgroupBarrier(); // wg_row is rewritten next row
    }
    if (mine) {
        acc_pp[sorted_idx[item.y + lid]] = vec4<f32>(acc, 0.0);
    }
}
