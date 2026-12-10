//! Opt-in per-family timing of native launches and host transfers.

use std::os::raw::c_char;

unsafe extern "C" {
    fn atlas_hip_profile_mode_v1(mode: i32);
    fn atlas_hip_profile_entry_v1(
        index: u32,
        name: *mut c_char,
        name_capacity: u32,
        calls: *mut u64,
        nanoseconds: *mut u64,
    ) -> i32;
}

/// What the profile is currently measuring.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProfileMode {
    /// No measurement; the default.
    Off,
    /// Host-side wall time of each launch call and transfer; asynchronous
    /// kernel execution is not included.
    Calls,
    /// `Calls`, plus a device synchronization after every launch so the time
    /// includes the kernel. Serialises the device: totals exceed unprofiled time.
    Synchronized,
}

/// One profiled family: a kernel launch label or a host transfer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProfileEntry {
    pub name: String,
    pub calls: u64,
    pub nanoseconds: u64,
}

/// Selects the mode and clears the accumulated entries. Process-wide.
pub fn set_profile_mode(mode: ProfileMode) {
    let raw = match mode {
        ProfileMode::Off => 0,
        ProfileMode::Calls => 1,
        ProfileMode::Synchronized => 2,
    };
    // SAFETY: plain integer argument; the native state is internally locked.
    unsafe { atlas_hip_profile_mode_v1(raw) }
}

/// Entries accumulated since the last `set_profile_mode`, in first-seen order.
#[must_use]
pub fn profile_entries() -> Vec<ProfileEntry> {
    let mut entries = Vec::new();
    for index in 0_u32.. {
        let mut name = [0 as c_char; 64];
        let mut calls = 0_u64;
        let mut nanoseconds = 0_u64;
        // SAFETY: `name` holds the capacity passed and both counters are
        // valid, uniquely borrowed out-pointers for the duration of the call.
        let status = unsafe {
            atlas_hip_profile_entry_v1(
                index,
                name.as_mut_ptr(),
                name.len() as u32,
                &mut calls,
                &mut nanoseconds,
            )
        };
        if status != 0 {
            break;
        }
        let bytes: Vec<u8> = name
            .iter()
            .take_while(|byte| **byte != 0)
            .map(|byte| *byte as u8)
            .collect();
        entries.push(ProfileEntry {
            name: String::from_utf8_lossy(&bytes).into_owned(),
            calls,
            nanoseconds,
        });
    }
    entries
}
