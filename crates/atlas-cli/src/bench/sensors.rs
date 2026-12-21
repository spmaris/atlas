//! The card's temperatures, power and fan as the amdgpu driver reports them in
//! sysfs hwmon, read between generations by `--transient-check`.

use std::{
    fmt, fs,
    path::{Path, PathBuf},
};

/// Where the kernel lists display controllers.
pub const DRM_ROOT: &str = "/sys/class/drm";

/// Each field is `None` when its file is missing or unreadable.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Sensors {
    pub junction_celsius: Option<u64>,
    pub memory_celsius: Option<u64>,
    pub edge_celsius: Option<u64>,
    pub power_watts: Option<u64>,
    pub fan_rpm: Option<u64>,
    pub power_cap_watts: Option<u64>,
}

fn read_number(path: &Path) -> Option<u64> {
    match fs::read_to_string(path) {
        Ok(text) => text.trim().parse::<u64>().ok(),
        Err(_) => None,
    }
}

fn read_label(path: &Path) -> Option<String> {
    match fs::read_to_string(path) {
        Ok(text) => Some(text.trim().to_owned()),
        Err(_) => None,
    }
}

/// The temperature in whole degrees of the channel whose label is `label`.
fn temperature(hwmon: &Path, label: &str) -> Option<u64> {
    for channel in 1..=9 {
        let named = read_label(&hwmon.join(format!("temp{channel}_label")));
        if named.as_deref() == Some(label) {
            return read_number(&hwmon.join(format!("temp{channel}_input"))).map(|m| m / 1000);
        }
    }
    None
}

impl Sensors {
    /// Reads every sensor of the hwmon directory `hwmon`; no file is required.
    pub fn read(hwmon: &Path) -> Self {
        let watts = |name: &str| read_number(&hwmon.join(name)).map(|micro| micro / 1_000_000);
        Self {
            junction_celsius: temperature(hwmon, "junction"),
            memory_celsius: temperature(hwmon, "mem"),
            edge_celsius: temperature(hwmon, "edge"),
            power_watts: watts("power1_average").or_else(|| watts("power1_input")),
            fan_rpm: read_number(&hwmon.join("fan1_input")),
            power_cap_watts: watts("power1_cap"),
        }
    }
}

impl fmt::Display for Sensors {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let show = |value: Option<u64>, unit: &str| {
            value.map_or_else(|| "absent".to_owned(), |value| format!("{value}{unit}"))
        };
        write!(
            out,
            "tj={} mem={} edge={} power={} fan={} cap={}",
            show(self.junction_celsius, "C"),
            show(self.memory_celsius, "C"),
            show(self.edge_celsius, "C"),
            show(self.power_watts, "W"),
            show(self.fan_rpm, "rpm"),
            show(self.power_cap_watts, "W"),
        )
    }
}

/// The amdgpu hwmon directory of the one card under `drm_root` whose video
/// memory is `total_memory_bytes`; `None` when no card or several match.
pub fn locate(drm_root: &Path, total_memory_bytes: u64) -> Option<PathBuf> {
    if total_memory_bytes == 0 {
        return None;
    }
    let entries = match fs::read_dir(drm_root) {
        Ok(entries) => entries,
        Err(_) => return None,
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let digits = name.strip_prefix("card").unwrap_or("");
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            continue;
        }
        let device = entry.path().join("device");
        if read_number(&device.join("mem_info_vram_total")) != Some(total_memory_bytes) {
            continue;
        }
        let hwmons = match fs::read_dir(device.join("hwmon")) {
            Ok(hwmons) => hwmons,
            Err(_) => continue,
        };
        for hwmon in hwmons.flatten() {
            if read_label(&hwmon.path().join("name")).as_deref() == Some("amdgpu") {
                found.push(hwmon.path());
            }
        }
    }
    match found.len() {
        1 => found.pop(),
        _ => None,
    }
}
