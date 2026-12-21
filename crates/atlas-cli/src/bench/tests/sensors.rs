use std::{fs, path::Path};

use crate::{
    bench::sensors::{Sensors, locate},
    chat::tests::support::ok,
};

fn write(directory: &Path, name: &str, text: &str) {
    ok(fs::write(directory.join(name), text));
}

fn full_hwmon(directory: &Path) {
    for (name, text) in [
        ("temp1_label", "edge\n"),
        ("temp1_input", "76000\n"),
        ("temp2_label", "junction\n"),
        ("temp2_input", "99000\n"),
        ("temp3_label", "mem\n"),
        ("temp3_input", "93000\n"),
        ("power1_average", "341000000\n"),
        ("power1_cap", "350000000\n"),
        ("fan1_input", "2560\n"),
    ] {
        write(directory, name, text);
    }
}

#[test]
fn every_sensor_is_read_from_its_file() {
    let directory = ok(tempfile::tempdir());
    full_hwmon(directory.path());
    let sensors = Sensors::read(directory.path());
    assert_eq!(
        sensors,
        Sensors {
            junction_celsius: Some(99),
            memory_celsius: Some(93),
            edge_celsius: Some(76),
            power_watts: Some(341),
            fan_rpm: Some(2560),
            power_cap_watts: Some(350),
        }
    );
    assert_eq!(
        sensors.to_string(),
        "tj=99C mem=93C edge=76C power=341W fan=2560rpm cap=350W"
    );
}

#[test]
fn a_missing_or_unparsable_file_is_absent_and_the_rest_still_read() {
    let directory = ok(tempfile::tempdir());
    full_hwmon(directory.path());
    ok(fs::remove_file(directory.path().join("fan1_input")));
    ok(fs::remove_file(directory.path().join("temp3_label")));
    write(directory.path(), "power1_cap", "not a number\n");
    let sensors = Sensors::read(directory.path());
    assert_eq!(sensors.fan_rpm, None);
    assert_eq!(sensors.memory_celsius, None);
    assert_eq!(sensors.power_cap_watts, None);
    assert_eq!(sensors.junction_celsius, Some(99));
    assert_eq!(
        sensors.to_string(),
        "tj=99C mem=absent edge=76C power=341W fan=absent cap=absent"
    );
}

#[test]
fn power_falls_back_to_the_instantaneous_reading() {
    let directory = ok(tempfile::tempdir());
    write(directory.path(), "power1_input", "12000000\n");
    assert_eq!(Sensors::read(directory.path()).power_watts, Some(12));
}

#[test]
fn a_missing_directory_has_every_sensor_absent() {
    let directory = ok(tempfile::tempdir());
    let sensors = Sensors::read(&directory.path().join("nowhere"));
    assert_eq!(sensors, Sensors::default());
}

fn card(root: &Path, name: &str, vram: &str, hwmon: Option<(&str, &str)>) {
    let device = root.join(name).join("device");
    ok(fs::create_dir_all(&device));
    write(&device, "mem_info_vram_total", vram);
    if let Some((directory, driver)) = hwmon {
        let hwmon = device.join("hwmon").join(directory);
        ok(fs::create_dir_all(&hwmon));
        write(&hwmon, "name", driver);
    }
}

#[test]
fn the_hwmon_of_the_card_with_the_devices_memory_is_found() {
    let root = ok(tempfile::tempdir());
    card(
        root.path(),
        "card0",
        "536870912\n",
        Some(("hwmon2", "amdgpu\n")),
    );
    card(
        root.path(),
        "card1",
        "25753026560\n",
        Some(("hwmon1", "amdgpu\n")),
    );
    ok(fs::create_dir_all(root.path().join("card1-DP-1")));
    assert_eq!(
        locate(root.path(), 25_753_026_560),
        Some(root.path().join("card1/device/hwmon/hwmon1"))
    );
    assert_eq!(locate(root.path(), 1), None);
    assert_eq!(locate(root.path(), 0), None);
}

#[test]
fn no_hwmon_is_chosen_when_the_match_is_missing_or_ambiguous() {
    let root = ok(tempfile::tempdir());
    card(root.path(), "card0", "100\n", None);
    assert_eq!(locate(root.path(), 100), None);
    card(root.path(), "card1", "100\n", Some(("hwmon1", "amdgpu\n")));
    card(root.path(), "card2", "100\n", Some(("hwmon2", "amdgpu\n")));
    assert_eq!(locate(root.path(), 100), None);
    assert_eq!(locate(&root.path().join("nowhere"), 100), None);
}
