//! Keeping threads on the CPUs that share a last-level cache with another thread.
//!
//! On a CPU with several such caches (Ryzen 9 7900: two of six cores) a woken
//! reader on the far one answers the waiting thread later. With 64 readers spread
//! over both, a Qwen4 decode step took 0.13 to 0.2 ms longer.

use std::mem::size_of;

/// CPUs that share the last-level cache of one CPU, among those this process may use.
#[derive(Clone, Copy)]
pub(super) struct CacheDomain {
    cpus: libc::cpu_set_t,
}

impl CacheDomain {
    /// The domain of the CPU the calling thread runs on. `None` where the
    /// system does not tell, or where the domain is all the thread may use anyway.
    pub(super) fn of_this_thread() -> Option<Self> {
        // SAFETY: takes no arguments and touches no memory of ours.
        let cpu = match usize::try_from(unsafe { libc::sched_getcpu() }) {
            Ok(cpu) => cpu,
            Err(_) => return None,
        };
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
        let shared = match std::fs::read_to_string(path) {
            Ok(list) => parse_cpu_list(&list)?,
            Err(_) => return None,
        };
        let allowed = allowed_cpus()?;
        let mut cpus = empty_set();
        let (mut kept, mut left_out) = (0_usize, 0_usize);
        for cpu in 0..libc::CPU_SETSIZE as usize {
            // SAFETY: `cpu` is below CPU_SETSIZE, the number of bits in the set.
            if !unsafe { libc::CPU_ISSET(cpu, &allowed) } {
                continue;
            }
            if shared.contains(&cpu) {
                // SAFETY: as above.
                unsafe { libc::CPU_SET(cpu, &mut cpus) };
                kept += 1;
            } else {
                left_out += 1;
            }
        }
        (kept > 0 && left_out > 0).then_some(Self { cpus })
    }

    /// Keeps the calling thread on these CPUs. A refusal leaves it where it was,
    /// which is slower and never wrong.
    pub(super) fn keep_this_thread(&self) {
        // SAFETY: pid 0 is the calling thread; the set is initialised, outlives
        // the call and has the size given.
        let status =
            unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &self.cpus) };
        if status != 0 {
            tracing::debug!(
                error = %std::io::Error::last_os_error(),
                "a reader thread could not be kept near the thread it reads for"
            );
        }
    }
}

fn empty_set() -> libc::cpu_set_t {
    // SAFETY: `cpu_set_t` is an array of integers, for which all zeroes is valid.
    unsafe { std::mem::zeroed() }
}

/// The CPUs the calling thread may run on.
fn allowed_cpus() -> Option<libc::cpu_set_t> {
    let mut allowed = empty_set();
    // SAFETY: pid 0 is the calling thread; the set is writable and has the size given.
    let status = unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut allowed) };
    (status == 0).then_some(allowed)
}

/// The CPUs of a kernel list such as `0-5,12-17`; `None` if it is not one.
fn parse_cpu_list(list: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in list.trim().split(',') {
        let (first, last) = match part.split_once('-') {
            Some(range) => range,
            None => (part, part),
        };
        match (first.parse::<usize>(), last.parse::<usize>()) {
            (Ok(first), Ok(last)) if last < libc::CPU_SETSIZE as usize => cpus.extend(first..=last),
            _ => return None,
        }
    }
    Some(cpus)
}

#[cfg(test)]
#[path = "cache_domain_tests.rs"]
mod tests;
