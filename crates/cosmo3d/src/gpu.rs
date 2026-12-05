//! GPU 3D P³M solver (wgpu / WGSL).
//!
//! # Equations (code units: comoving Mpc/h, t in 1/H0, H0 = 1)
//! Comoving position x, canonical momentum p = a² dx/dt:
//!   dx/dt = p / a²,   dp/dt = g / a,   g = -∇Φ,   ∇²Φ = (3/2) Ω_m δ        (Φ = a φ_pec)
//! KDK with kick K = ∫ dt/a = ∫ da/(a² E) and drift D = ∫ dt/a² = ∫ da/(a³ E).
//! Peculiar velocity v = a dx/dt = p / a (× 100 km/s).
//!
//! # Force split (Gaussian, GADGET-2 form)
//! Mesh (P³, CIC deposit and interpolation, both deconvolved):
//!   Φ_k = -(3/2) Ω_m δ_k e^{-k² r_s²} / (k² W²_CIC),  g_k = -i k Φ_k (spectral gradient).
//! Short range (pairs within r_cut, chaining mesh), G m = (3/2) Ω_m V / (4π N):
//!   g = G m r⃗ (r² + ε²)^{-3/2} [erfc(r/2r_s) + r/(r_s√π) e^{-r²/4r_s²}].
//!
//! # Determinism
//! Integer-atomic CIC deposit (largest-remainder weights), stable (index-ordered) cell lists,
//! one thread per particle summing its pairs in a fixed order, atomicMax-only statistics, and a
//! blocking statistics readback each step (the step planned next uses exactly this step's
//! maximum acceleration). Nothing is drawn.

use bytemuck::{Pod, Zeroable};
use rustfft::num_complex::Complex32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::fft3::Fft3;

pub const PPW: u32 = 64;
/// PP force workgroups per submission (bounded queue against the Windows GPU watchdog)
const PP_CHUNK: u32 = 16384;
const PP_INFLIGHT: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug)]
pub struct GpuParams {
    pub np: u32,
    pub side: u32,
    pub units: u32,
    pub chain_n: u32,
    pub pp_base: u32,
    pub pp_on: u32,
    pub pm_on: u32,
    pub n_items: u32,
    pub box_l: f32,
    pub inv_cell: f32,
    pub lat: f32,
    pub poisson_c: f32,
    pub kick: f32,
    pub drift: f32,
    pub rs: f32,
    pub r_cut: f32,
    pub eps: f32,
    pub g_pp: f32,
    pub mass_norm: f32,
    pub inv_chain_cell: f32,
    pub g_thresh: f32,
    pub ratio: u32,
    /// v5: mesh node j sits at (j + mesh_offset) h (0.5: cell-centred w.r.t. the lattice)
    pub mesh_offset: f32,
    pub _p: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Debug, Default, PartialEq)]
pub struct Particle {
    pub pos: [f32; 4],
    pub vel: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmMode {
    Gpu,
    /// density read back, FFT/Poisson on the CPU (rustfft + rayon) while the GPU runs the PP force
    Cpu,
}

#[derive(Clone, Debug)]
pub struct Setup {
    pub side: u32,
    pub mesh: u32,
    pub box_l: f64,
    pub omega_m: f64,
    /// Plummer softening (comoving Mpc/h)
    pub eps: f64,
    /// r_s in mesh cells
    pub rs_cells: f64,
    /// r_cut in units of r_s
    pub rcut_rs: f64,
    pub pp: bool,
    pub pm: bool,
    pub pm_mode: PmMode,
    /// fixed-point deposit units per particle
    pub units: u32,
    /// PM mesh offset in mesh cells (v5 default 0.5). With 0 the Lagrangian lattice sits exactly
    /// on mesh nodes, i.e. on the kink of the CIC kernel, which makes the linear response
    /// non-analytic (|s|-type, amplitude-independent mode coupling; validation/growth_diagnosis.md).
    pub mesh_offset: f64,
}

impl Setup {
    pub fn new(side: u32, box_l: f64, omega_m: f64) -> Self {
        // v5.2 convergence test: COSMO3D_MESH overrides the PM mesh (default 2n). r_s stays 1.25
        // mesh cells, so a finer mesh also moves the PM/PP split to smaller scales.
        let mesh = std::env::var("COSMO3D_MESH").ok().and_then(|v| v.parse().ok()).unwrap_or(2 * side);
        Self {
            side,
            mesh,
            box_l,
            omega_m,
            eps: box_l / side as f64 / 30.0,
            rs_cells: 1.25,
            rcut_rs: 5.0,
            pp: true,
            pm: true,
            pm_mode: PmMode::Gpu,
            units: 1 << 22,
            mesh_offset: std::env::var("COSMO3D_MESH_OFFSET").ok().and_then(|v| v.parse().ok()).unwrap_or(0.5),
        }
    }
    pub fn rs(&self) -> f64 {
        self.rs_cells * self.box_l / self.mesh as f64
    }
    pub fn r_cut(&self) -> f64 {
        self.rcut_rs * self.rs()
    }
    pub fn chain_n(&self) -> u32 {
        ((self.box_l / self.r_cut()).floor() as u32).clamp(3, 100)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StepStats {
    pub g_max: f64,
    pub p_max: f64,
    pub over: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Timing {
    pub pm: f64,
    pub pp_sort: f64,
    pub pp_force: f64,
    pub integrate: f64,
    pub cpu_fft: f64,
    pub upload: f64,
    pub snapshot: f64,
    pub steps: u64,
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: String,
    pub errors: Arc<AtomicU64>,
}

pub fn init_gpu() -> Gpu {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
                ..Default::default()
            })
            .await
            .expect("no GPU adapter");
        let ai = adapter.get_info();
        let al = adapter.limits();
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size.max(limits.max_storage_buffer_binding_size);
        limits.max_buffer_size = al.max_buffer_size.max(limits.max_buffer_size);
        limits.max_compute_workgroup_storage_size = al.max_compute_workgroup_storage_size.max(limits.max_compute_workgroup_storage_size);
        limits.max_storage_buffers_per_shader_stage = al.max_storage_buffers_per_shader_stage.max(limits.max_storage_buffers_per_shader_stage);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("cosmo3d"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .expect("request_device failed");
        let errors = Arc::new(AtomicU64::new(0));
        {
            let e = errors.clone();
            device.on_uncaptured_error(Arc::new(move |err: wgpu::Error| {
                e.fetch_add(1, Ordering::AcqRel);
                eprintln!("wgpu error: {err}");
            }));
        }
        let info = format!(
            "{} ({:?}, driver {} {}), max_storage_binding={} max_buffer={}",
            ai.name, ai.backend, ai.driver, ai.driver_info, limits.max_storage_buffer_binding_size, limits.max_buffer_size
        );
        Gpu { device, queue, info, errors }
    })
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn buf(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage, mapped_at_creation: false })
}

pub fn dispatch_dims(groups: u32) -> (u32, u32) {
    let groups = groups.max(1);
    if groups <= 65_535 { (groups, 1) } else { (65_535, groups.div_ceil(65_535)) }
}

pub fn twiddles(n: u32) -> Vec<[f32; 2]> {
    (0..n / 2)
        .map(|k| {
            let t = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
            [t.cos() as f32, t.sin() as f32]
        })
        .collect()
}

pub fn shader_source(p: u32) -> String {
    include_str!("shaders/nbody.wgsl")
        .replace("{{P}}", &p.to_string())
        .replace("{{LOGP}}", &p.trailing_zeros().to_string())
        .replace("{{B}}", &(2048 / p).to_string())
}

struct Pipes {
    deposit: wgpu::ComputePipeline,
    fx_dens: wgpu::ComputePipeline,
    #[allow(dead_code)] // forward x pass of a CPU-uploaded real grid (debugging)
    fx_fwd: wgpu::ComputePipeline,
    fy_fwd: wgpu::ComputePipeline,
    fz_poisson: wgpu::ComputePipeline,
    fz_inv: wgpu::ComputePipeline,
    fy_inv: wgpu::ComputePipeline,
    fx_inv: wgpu::ComputePipeline,
    integrate: wgpu::ComputePipeline,
    pp_clear: wgpu::ComputePipeline,
    pp_count: wgpu::ComputePipeline,
    scan_blocks: wgpu::ComputePipeline,
    scan_sums: wgpu::ComputePipeline,
    scan_add: wgpu::ComputePipeline,
    pp_scatter: wgpu::ComputePipeline,
    pp_rank: wgpu::ComputePipeline,
    pp_force: wgpu::ComputePipeline,
}

pub struct Sim {
    pub gpu: Gpu,
    pub setup: Setup,
    pub params: GpuParams,
    particles: wgpu::Buffer,
    dens: wgpu::Buffer,
    grid_a: wgpu::Buffer,
    grid_b: wgpu::Buffer,
    params_a: wgpu::Buffer,
    params_b: wgpu::Buffer,
    stats: wgpu::Buffer,
    stats_staging: wgpu::Buffer,
    snap_staging: wgpu::Buffer,
    dens_staging: Option<wgpu::Buffer>,
    bg_a: wgpu::BindGroup,
    bg_b: wgpu::BindGroup,
    pipes: Pipes,
    cpu_fft: Option<Fft3<f32>>,
    pub timing: Timing,
    pub last: StepStats,
}

/// Mirror of the WGSL `cic8` (unit tests, CPU checks).
pub fn cic8_units(f: [f32; 3], units: u32) -> [u32; 8] {
    let s = units as f32;
    let mut r = [0f32; 8];
    let mut w = [0u32; 8];
    let mut sum = 0u32;
    for c in 0..8 {
        let wx = if c & 1 != 0 { f[0] } else { 1.0 - f[0] };
        let wy = if c & 2 != 0 { f[1] } else { 1.0 - f[1] };
        let wz = if c & 4 != 0 { f[2] } else { 1.0 - f[2] };
        let x = wx * wy * wz * s;
        let fl = x.floor();
        r[c] = x - fl;
        w[c] = fl as u32;
        sum += w[c];
    }
    let d = (units as i32 - sum as i32).max(0);
    let w0 = w;
    let mut out = w0;
    for c in 0..8 {
        let mut rank = 0;
        for j in 0..8 {
            if j != c && (r[j] > r[c] || (r[j] == r[c] && j < c)) {
                rank += 1;
            }
        }
        if rank < d {
            out[c] += 1;
        }
    }
    out
}

/// CPU Poisson solve (same Green's function as `fz_poisson`): fixed-point density grid ->
/// (g_x + i g_y, g_z) real-space grids in the GPU layout.
pub fn cpu_poisson(fft: &Fft3<f32>, dens: &[u32], p: usize, box_l: f64, mass_norm: f32, poisson_c: f64, rs: f64) -> (Vec<Complex32>, Vec<Complex32>) {
    use rayon::prelude::*;
    let n3 = dens.len() / 2;
    let (lo, hi) = dens.split_at(n3);
    let mut g: Vec<Complex32> = lo.par_iter().zip(hi.par_iter()).map(|(&l, &h)| Complex32::new((h as f32 * 4294967296.0 + l as f32) * mass_norm, 0.0)).collect();
    fft.forward(&mut g);
    let kf = 2.0 * std::f64::consts::PI / box_l;
    let h = box_l / p as f64;
    let inv_n3 = 1.0 / (p as f64).powi(3);
    let mode = |i: usize| if i >= p / 2 { i as f64 - p as f64 } else { i as f64 };
    let sinc = |x: f64| if x.abs() < 1e-4 { 1.0 } else { x.sin() / x };
    let mut b = vec![Complex32::new(0.0, 0.0); g.len()];
    g.par_chunks_mut(p * p).zip(b.par_chunks_mut(p * p)).enumerate().for_each(|(iz, (ga, gb))| {
        for iy in 0..p {
            for ix in 0..p {
                let j = ix + p * iy;
                let k = [kf * mode(ix), kf * mode(iy), kf * mode(iz)];
                let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
                if k2 == 0.0 || ix == p / 2 || iy == p / 2 || iz == p / 2 {
                    ga[j] = Complex32::new(0.0, 0.0);
                    gb[j] = Complex32::new(0.0, 0.0);
                    continue;
                }
                let d = ga[j];
                let (dr, di) = (d.re as f64 * inv_n3, d.im as f64 * inv_n3);
                let sw = sinc(0.5 * k[0] * h) * sinc(0.5 * k[1] * h) * sinc(0.5 * k[2] * h);
                let w2 = sw.powi(4);
                let f = -poisson_c * (-k2 * rs * rs).exp() / (k2 * w2);
                let (pr, pi) = (dr * f, di * f);
                ga[j] = Complex32::new((pr * k[1] + pi * k[0]) as f32, (pi * k[1] - pr * k[0]) as f32);
                gb[j] = Complex32::new((k[2] * pi) as f32, (-k[2] * pr) as f32);
            }
        }
    });
    fft.inverse(&mut g);
    fft.inverse(&mut b);
    (g, b)
}

impl Sim {
    /// `np_ref`: particle count that sets the particle mass (normally side³; force tests use
    /// fewer particles of the same mass).
    pub fn new(gpu: Gpu, setup: Setup, np_alloc: u32) -> Self {
        let device = &gpu.device;
        let queue = &gpu.queue;
        let p = setup.mesh;
        assert!(p.is_power_of_two() && p >= 64 && p <= 2048, "mesh must be a power of two in [64, 2048]");
        use wgpu::BufferUsages as U;
        let cells = (p as u64).pow(3);
        let np = np_alloc as u64;
        let chain_n = setup.chain_n();
        let nc = (chain_n as u64).pow(3);
        assert!(nc <= 1024 * 1024, "too many chaining cells");
        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("nbody"), source: wgpu::ShaderSource::Wgsl(shader_source(p).into()) });
        let mut entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }];
        for b in 1..=14u32 {
            entries.push(storage(b, b == 5));
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("nbody layout"), entries: &entries });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("nbody pl"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let make = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &sm,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let pipes = Pipes {
            deposit: make("deposit"),
            fx_dens: make("fx_dens"),
            fx_fwd: make("fx_fwd"),
            fy_fwd: make("fy_fwd"),
            fz_poisson: make("fz_poisson"),
            fz_inv: make("fz_inv"),
            fy_inv: make("fy_inv"),
            fx_inv: make("fx_inv"),
            integrate: make("integrate"),
            pp_clear: make("pp_clear"),
            pp_count: make("pp_count"),
            scan_blocks: make("scan_blocks"),
            scan_sums: make("scan_sums"),
            scan_add: make("scan_add"),
            pp_scatter: make("pp_scatter"),
            pp_rank: make("pp_rank"),
            pp_force: make("pp_force"),
        };
        let psize = std::mem::size_of::<GpuParams>() as u64;
        let tw = buf(device, "twiddles", (p as u64 / 2) * 8, U::STORAGE | U::COPY_DST);
        queue.write_buffer(&tw, 0, bytemuck::cast_slice(&twiddles(p)));
        let particles = buf(device, "particles", np * 32, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let dens = buf(device, "density", cells * 8, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let grid_a = buf(device, "grid a", cells * 8, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let grid_b = buf(device, "grid b", cells * 8, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let chain_count = buf(device, "chain count", nc * 4, U::STORAGE);
        let chain_off = buf(device, "chain off", nc * 4, U::STORAGE);
        let chunk_off = buf(device, "chunk off", nc * 4, U::STORAGE);
        let block_sum = buf(device, "block sums", 2048 * 4, U::STORAGE);
        let cell_rank = buf(device, "cell rank", np * 8, U::STORAGE);
        let sorted_pos = buf(device, "sorted pos", np * 16, U::STORAGE);
        let sorted_idx = buf(device, "sorted idx", np * 4, U::STORAGE);
        let acc_pp = buf(device, "acc pp", np * 16, U::STORAGE | U::COPY_DST);
        let stats = buf(device, "stats", 16, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let params_a = buf(device, "params a", psize, U::UNIFORM | U::COPY_DST);
        let params_b = buf(device, "params b", psize, U::UNIFORM | U::COPY_DST);
        let mk_bg = |params: &wgpu::Buffer| {
            let bufs: [&wgpu::Buffer; 15] = [params, &particles, &dens, &grid_a, &grid_b, &tw, &chain_count, &chain_off, &chunk_off, &block_sum, &cell_rank, &sorted_pos, &sorted_idx, &acc_pp, &stats];
            let e: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("nbody bg"), layout: &layout, entries: &e })
        };
        let bg_a = mk_bg(&params_a);
        let bg_b = mk_bg(&params_b);
        let n_ref = (setup.side as f64).powi(3);
        let units = setup.units;
        let vol = setup.box_l.powi(3);
        let poisson_c = 1.5 * setup.omega_m;
        let params = GpuParams {
            np: np_alloc,
            side: setup.side,
            units,
            chain_n,
            pp_base: 0,
            pp_on: setup.pp as u32,
            pm_on: setup.pm as u32,
            n_items: np_alloc.div_ceil(PPW) + nc as u32,
            box_l: setup.box_l as f32,
            inv_cell: (p as f64 / setup.box_l) as f32,
            lat: (setup.box_l / setup.side as f64) as f32,
            poisson_c: poisson_c as f32,
            kick: 0.0,
            drift: 0.0,
            rs: if setup.pp || std::env::var("COSMO3D_NOPP").is_ok() { setup.rs() as f32 } else { 0.0 },
            r_cut: setup.r_cut() as f32,
            eps: setup.eps as f32,
            g_pp: (poisson_c * vol / (4.0 * std::f64::consts::PI * n_ref)) as f32,
            mass_norm: ((p as f64).powi(3) / (n_ref * units as f64)) as f32,
            inv_chain_cell: (chain_n as f64 / setup.box_l) as f32,
            g_thresh: f32::MAX,
            ratio: p / setup.side,
            mesh_offset: setup.mesh_offset as f32,
            _p: 0.0,
        };
        let cpu = setup.pm_mode == PmMode::Cpu;
        let dens_staging = cpu.then(|| buf(device, "dens staging", cells * 8, U::MAP_READ | U::COPY_DST));
        let snap_staging = buf(device, "snapshot staging", np * 32, U::MAP_READ | U::COPY_DST);
        let stats_staging = buf(device, "stats staging", 16, U::MAP_READ | U::COPY_DST);
        Self {
            params,
            particles,
            dens,
            grid_a,
            grid_b,
            params_a,
            params_b,
            stats,
            stats_staging,
            snap_staging,
            dens_staging,
            bg_a,
            bg_b,
            pipes,
            cpu_fft: cpu.then(|| Fft3::<f32>::new(p as usize)),
            timing: Timing::default(),
            last: StepStats::default(),
            setup,
            gpu,
        }
    }

    pub fn errors(&self) -> u64 {
        self.gpu.errors.load(Ordering::Acquire)
    }

    pub fn upload(&mut self, parts: &[Particle]) {
        assert!(parts.len() as u32 <= self.params.np || parts.len() as u64 * 32 <= self.particles.size());
        self.params.np = parts.len() as u32;
        self.params.n_items = self.params.np.div_ceil(PPW) + self.setup.chain_n().pow(3);
        self.gpu.queue.write_buffer(&self.particles, 0, bytemuck::cast_slice(parts));
        // zero the PP accelerations (unused when PP is off)
        self.gpu.queue.write_buffer(&self.params_a, 0, bytemuck::bytes_of(&self.params));
    }

    fn wait(&self) {
        let _ = self.gpu.device.poll(wgpu::PollType::wait_indefinitely());
    }

    fn map_read(&self, b: &wgpu::Buffer, len: u64) -> Vec<u8> {
        let (tx, rx) = std::sync::mpsc::channel();
        b.map_async(wgpu::MapMode::Read, 0..len, move |r| {
            let _ = tx.send(r.is_ok());
        });
        self.wait();
        assert!(rx.recv().unwrap_or(false), "buffer map failed");
        let v = {
            let view = b.get_mapped_range(0..len).expect("mapped range");
            view.to_vec()
        };
        b.unmap();
        v
    }

    pub fn read_particles(&self) -> Vec<Particle> {
        let np = self.params.np as u64;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.particles, 0, &self.snap_staging, 0, np * 32);
        self.gpu.queue.submit(Some(enc.finish()));
        bytemuck::cast_slice(&self.map_read(&self.snap_staging, np * 32)).to_vec()
    }

    fn pass(enc: &mut wgpu::CommandEncoder, bg: &wgpu::BindGroup, f: impl FnOnce(&mut wgpu::ComputePass<'_>)) {
        let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        cp.set_bind_group(0, bg, &[]);
        f(&mut cp);
    }

    fn encode_mesh(&self, enc: &mut wgpu::CommandEncoder) {
        let p = self.setup.mesh;
        let pp = &self.pipes;
        let bx = p / (2048 / p);
        Self::pass(enc, &self.bg_a, |c| {
            c.set_pipeline(&pp.fx_dens);
            c.dispatch_workgroups(bx, p, 1);
            c.set_pipeline(&pp.fy_fwd);
            c.dispatch_workgroups(bx, p, 1);
            c.set_pipeline(&pp.fz_poisson);
            c.dispatch_workgroups(bx, p, 1);
            c.set_pipeline(&pp.fz_inv);
            c.dispatch_workgroups(bx, p, 2);
            c.set_pipeline(&pp.fy_inv);
            c.dispatch_workgroups(bx, p, 2);
            c.set_pipeline(&pp.fx_inv);
            c.dispatch_workgroups(bx, p, 2);
        });
    }

    fn encode_deposit(&self, enc: &mut wgpu::CommandEncoder) {
        let (gx, gy) = dispatch_dims(self.params.np.div_ceil(256));
        Self::pass(enc, &self.bg_a, |c| {
            c.set_pipeline(&self.pipes.deposit);
            c.dispatch_workgroups(gx, gy, 1);
        });
    }

    fn encode_sort(&self, enc: &mut wgpu::CommandEncoder) {
        let (gx, gy) = dispatch_dims(self.params.np.div_ceil(256));
        let nc = self.params.chain_n.pow(3);
        let (cx, cy) = dispatch_dims(nc.div_ceil(256));
        let pp = &self.pipes;
        Self::pass(enc, &self.bg_a, |c| {
            c.set_pipeline(&pp.pp_clear);
            c.dispatch_workgroups(cx, cy, 1);
            c.set_pipeline(&pp.pp_count);
            c.dispatch_workgroups(gx, gy, 1);
            c.set_pipeline(&pp.scan_blocks);
            c.dispatch_workgroups(nc.div_ceil(1024), 1, 1);
            c.set_pipeline(&pp.scan_sums);
            c.dispatch_workgroups(1, 1, 1);
            c.set_pipeline(&pp.scan_add);
            c.dispatch_workgroups(cx, cy, 1);
            c.set_pipeline(&pp.pp_scatter);
            c.dispatch_workgroups(gx, gy, 1);
            c.set_pipeline(&pp.pp_rank);
            c.dispatch_workgroups(gx, gy, 1);
            c.set_pipeline(&pp.pp_scatter);
            c.dispatch_workgroups(gx, gy, 1);
        });
    }

    /// PP force in bounded chunks of submissions (Windows TDR guard).
    fn run_pp_force(&self) {
        let q = &self.gpu.queue;
        let total = self.params.n_items;
        let mut base = 0u32;
        let mut k = 0u32;
        while base < total {
            let groups = PP_CHUNK.min(total - base);
            q.write_buffer(&self.params_a, 16, &base.to_le_bytes());
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            Self::pass(&mut enc, &self.bg_a, |c| {
                c.set_pipeline(&self.pipes.pp_force);
                c.dispatch_workgroups(groups, 1, 1);
            });
            q.submit(Some(enc.finish()));
            k += 1;
            if k % PP_INFLIGHT == 0 {
                self.wait();
            }
            base += groups;
        }
        q.write_buffer(&self.params_a, 16, &0u32.to_le_bytes());
        self.wait();
    }

    /// One KDK step: p += g(x) kick1; [snapshot copy; p += g(x) kick2]; x += p drift.
    /// With `snap = Some(kick2)` the particle state synchronised at the current a (after kick1,
    /// before kick2 and the drift) is returned.
    pub fn step(&mut self, kick1: f64, drift: f64, snap: Option<f64>, g_thresh: f64) -> (StepStats, Option<Vec<Particle>>) {
        let dev = &self.gpu.device;
        let q = &self.gpu.queue;
        let mut pa = self.params;
        pa.kick = kick1 as f32;
        pa.drift = if snap.is_some() { 0.0 } else { drift as f32 };
        pa.g_thresh = g_thresh.min(f32::MAX as f64) as f32;
        pa.pp_base = 0;
        q.write_buffer(&self.params_a, 0, bytemuck::bytes_of(&pa));
        if let Some(k2) = snap {
            let mut pb = pa;
            pb.kick = k2 as f32;
            pb.drift = drift as f32;
            q.write_buffer(&self.params_b, 0, bytemuck::bytes_of(&pb));
        }
        let t0 = Instant::now();
        let cpu = self.setup.pm_mode == PmMode::Cpu && self.setup.pm;
        let mut enc = dev.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.stats, 0, None);
        if self.setup.pm {
            self.encode_deposit(&mut enc);
            if cpu {
                let bytes = (self.setup.mesh as u64).pow(3) * 8;
                enc.copy_buffer_to_buffer(&self.dens, 0, self.dens_staging.as_ref().unwrap(), 0, bytes);
                enc.clear_buffer(&self.dens, 0, None);
            } else {
                self.encode_mesh(&mut enc);
            }
        }
        q.submit(Some(enc.finish()));
        self.wait();
        let t1 = Instant::now();
        if !cpu {
            self.timing.pm += (t1 - t0).as_secs_f64();
        }
        let mut cpu_grids = None;
        let t2;
        if cpu {
            let bytes = (self.setup.mesh as u64).pow(3) * 8;
            let raw = self.map_read(self.dens_staging.as_ref().unwrap(), bytes);
            let fft = self.cpu_fft.as_ref().unwrap();
            let (pm, bl, mn, pc, rs) = (self.setup.mesh as usize, self.setup.box_l, self.params.mass_norm, 1.5 * self.setup.omega_m, self.params.rs as f64);
            let mut pp_times = (0.0, 0.0);
            let mut fft_t = 0.0;
            std::thread::scope(|s| {
                let h = s.spawn(|| {
                    let tc = Instant::now();
                    let d: &[u32] = bytemuck::cast_slice(&raw);
                    let r = cpu_poisson(fft, d, pm, bl, mn, pc, rs);
                    (r, tc.elapsed().as_secs_f64())
                });
                if self.setup.pp {
                    pp_times = self.run_pp(dev, q);
                }
                let (r, tf) = h.join().unwrap();
                fft_t = tf;
                cpu_grids = Some(r);
            });
            self.timing.cpu_fft += fft_t;
            self.timing.pp_sort += pp_times.0;
            self.timing.pp_force += pp_times.1;
            let tu = Instant::now();
            let (a, b) = cpu_grids.take().unwrap();
            q.write_buffer(&self.grid_a, 0, bytemuck::cast_slice(&a));
            q.write_buffer(&self.grid_b, 0, bytemuck::cast_slice(&b));
            self.timing.upload += tu.elapsed().as_secs_f64();
            t2 = Instant::now();
        } else {
            if self.setup.pp {
                let (a, b) = self.run_pp(dev, q);
                self.timing.pp_sort += a;
                self.timing.pp_force += b;
            }
            t2 = Instant::now();
        }
        let mut enc = dev.create_command_encoder(&Default::default());
        let (gx, gy) = dispatch_dims(self.params.np.div_ceil(256));
        Self::pass(&mut enc, &self.bg_a, |c| {
            c.set_pipeline(&self.pipes.integrate);
            c.dispatch_workgroups(gx, gy, 1);
        });
        let np = self.params.np as u64;
        if snap.is_some() {
            enc.copy_buffer_to_buffer(&self.particles, 0, &self.snap_staging, 0, np * 32);
            Self::pass(&mut enc, &self.bg_b, |c| {
                c.set_pipeline(&self.pipes.integrate);
                c.dispatch_workgroups(gx, gy, 1);
            });
        }
        enc.copy_buffer_to_buffer(&self.stats, 0, &self.stats_staging, 0, 16);
        q.submit(Some(enc.finish()));
        let st = self.map_read(&self.stats_staging, 16);
        let v: &[u32] = bytemuck::cast_slice(&st);
        let stats = StepStats { g_max: f32::from_bits(v[0]) as f64, p_max: f32::from_bits(v[1]) as f64, over: v[2] as u64 };
        let t3 = Instant::now();
        self.timing.integrate += (t3 - t2).as_secs_f64();
        let out = snap.map(|_| {
            let d = self.map_read(&self.snap_staging, np * 32);
            bytemuck::cast_slice::<u8, Particle>(&d).to_vec()
        });
        self.timing.snapshot += t3.elapsed().as_secs_f64();
        self.timing.steps += 1;
        self.last = stats;
        let e = self.errors();
        assert!(e == 0, "{e} GPU errors");
        (stats, out)
    }

    fn run_pp(&self, dev: &wgpu::Device, q: &wgpu::Queue) -> (f64, f64) {
        let t = Instant::now();
        let mut enc = dev.create_command_encoder(&Default::default());
        self.encode_sort(&mut enc);
        q.submit(Some(enc.finish()));
        self.wait();
        let ts = t.elapsed().as_secs_f64();
        let t = Instant::now();
        self.run_pp_force();
        (ts, t.elapsed().as_secs_f64())
    }

    /// Accelerations g (code units) of the uploaded particles: one kick of 1 with zero drift and
    /// zero initial momenta, then read back p = g.
    pub fn accelerations(&mut self, parts: &[Particle]) -> Vec<[f64; 3]> {
        let mut z: Vec<Particle> = parts.to_vec();
        for p in &mut z {
            p.vel = [0.0; 4];
        }
        self.upload(&z);
        let (_, _) = self.step(1.0, 0.0, None, f64::MAX);
        self.read_particles().iter().map(|p| [p.vel[0] as f64, p.vel[1] as f64, p.vel[2] as f64]).collect()
    }

    /// Debug/benchmark: read the mesh acceleration grids (re/im of A, re of B).
    pub fn read_grids(&self) -> (Vec<Complex32>, Vec<Complex32>) {
        let cells = (self.setup.mesh as u64).pow(3);
        let st = buf(&self.gpu.device, "grid staging", cells * 8, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut out = Vec::new();
        for g in [&self.grid_a, &self.grid_b] {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(g, 0, &st, 0, cells * 8);
            self.gpu.queue.submit(Some(enc.finish()));
            out.push(bytemuck::cast_slice::<u8, Complex32>(&self.map_read(&st, cells * 8)).to_vec());
        }
        let b = out.pop().unwrap();
        (out.pop().unwrap(), b)
    }

    /// Debug: deposit only and read the fixed-point density.
    pub fn read_density(&mut self, parts: &[Particle]) -> Vec<u32> {
        self.upload(parts);
        let cells = (self.setup.mesh as u64).pow(3);
        let st = buf(&self.gpu.device, "dens staging dbg", cells * 8, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.dens, 0, None);
        self.encode_deposit(&mut enc);
        enc.copy_buffer_to_buffer(&self.dens, 0, &st, 0, cells * 8);
        enc.clear_buffer(&self.dens, 0, None);
        self.gpu.queue.submit(Some(enc.finish()));
        bytemuck::cast_slice::<u8, u32>(&self.map_read(&st, cells * 8)).to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cic8_exact_sum() {
        let mut s = 12345u64;
        for _ in 0..20000 {
            let mut f = [0f32; 3];
            for c in &mut f {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *c = ((s >> 40) as f32) / (1u64 << 24) as f32;
            }
            for &units in &[8192u32, 1000, 7] {
                let w = cic8_units(f, units);
                assert_eq!(w.iter().sum::<u32>(), units, "{f:?}");
            }
        }
        assert_eq!(cic8_units([0.0, 0.0, 0.0], 8192), [8192, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn shader_compiles() {
        for side in [32u32, 64, 128] {
            let gpu = init_gpu();
            let sim = Sim::new(gpu, Setup::new(side, 50.0, 0.3), 1000);
            let _ = sim.gpu.device.poll(wgpu::PollType::wait_indefinitely());
            assert_eq!(sim.errors(), 0, "side {side}");
        }
    }

    fn random_parts(n: u32, box_l: f64, amp: f64, seed: u64) -> Vec<Particle> {
        let mut s = seed;
        let mut r = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        (0..n.pow(3))
            .map(|_| Particle { pos: [(r() * amp * box_l) as f32, (r() * amp * box_l) as f32, (r() * amp * box_l) as f32, 0.0], vel: [0.0; 4] })
            .collect()
    }

    /// GPU mesh forces agree with the CPU (rustfft) Poisson solve of the same deposited density,
    /// and two evaluations (PM + PP) are bit-identical.
    #[test]
    fn gpu_pm_matches_cpu_and_is_deterministic() {
        let (n, l) = (32u32, 30.0);
        let setup = Setup::new(n, l, 0.3);
        let mut sim = Sim::new(init_gpu(), setup.clone(), n.pow(3));
        let parts = random_parts(n, l, 0.3, 9);
        let g1 = sim.accelerations(&parts);
        let g2 = sim.accelerations(&parts);
        assert!(g1 == g2, "force evaluation not deterministic");
        let (ga, gb) = sim.read_grids();
        let dens = sim.read_density(&parts);
        let fft = Fft3::<f32>::new(setup.mesh as usize);
        let (ca, cb) = cpu_poisson(&fft, &dens, setup.mesh as usize, l, sim.params.mass_norm, 1.5 * 0.3, setup.rs());
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in 0..ga.len() {
            num += ((ga[i] - ca[i]).norm_sqr() + (gb[i].re - cb[i].re).powi(2)) as f64;
            den += (ca[i].norm_sqr() + cb[i].re.powi(2)) as f64;
        }
        let rel = (num / den).sqrt();
        assert!(rel < 1e-4, "GPU vs CPU mesh force rms rel diff {rel}");
        // total deposited mass is exact
        let total: u64 = dens[..dens.len() / 2].iter().map(|&v| v as u64).sum::<u64>() + (dens[dens.len() / 2..].iter().map(|&v| v as u64).sum::<u64>() << 32);
        assert_eq!(total, n.pow(3) as u64 * setup.units as u64);
    }

    /// Momentum conservation of the PP part: the sum of short-range forces vanishes (pairwise
    /// antisymmetric), and the total P3M force sums to ~0.
    #[test]
    fn total_force_vanishes() {
        let (n, l) = (32u32, 30.0);
        let setup = Setup::new(n, l, 0.3);
        let mut sim = Sim::new(init_gpu(), setup, n.pow(3));
        let g = sim.accelerations(&random_parts(n, l, 0.5, 4));
        let mut s = [0f64; 3];
        let mut a = 0f64;
        for v in &g {
            for c in 0..3 {
                s[c] += v[c];
            }
            a += (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        }
        let rel = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt() / a;
        assert!(rel < 2e-3, "net force / sum |g| = {rel}");
    }
}
