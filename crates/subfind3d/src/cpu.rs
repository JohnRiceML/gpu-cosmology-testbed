//! Process CPU time (user + kernel, all threads), for CPU-utilisation reports:
//! utilisation = d(cpu time) / (d(wall time) * logical cores).

#[cfg(windows)]
mod imp {
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(h: isize, c: *mut FileTime, e: *mut FileTime, k: *mut FileTime, u: *mut FileTime) -> i32;
    }
    pub fn process_cpu_seconds() -> f64 {
        let (mut c, mut e, mut k, mut u) = (FileTime::default(), FileTime::default(), FileTime::default(), FileTime::default());
        // SAFETY: plain Win32 call with valid out-pointers; the pseudo-handle needs no closing.
        let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
        if ok == 0 {
            return 0.0;
        }
        let t = |f: FileTime| ((f.high as u64) << 32 | f.low as u64) as f64 * 1e-7;
        t(k) + t(u)
    }
}

#[cfg(not(windows))]
mod imp {
    pub fn process_cpu_seconds() -> f64 {
        // /proc/self/stat utime + stime (clock ticks, assumed 100 Hz)
        std::fs::read_to_string("/proc/self/stat")
            .ok()
            .and_then(|s| {
                let f: Vec<&str> = s.rsplit(')').next()?.split_whitespace().collect();
                Some((f.get(11)?.parse::<f64>().ok()? + f.get(12)?.parse::<f64>().ok()?) / 100.0)
            })
            .unwrap_or(0.0)
    }
}

pub use imp::process_cpu_seconds;

pub fn logical_cores() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}
