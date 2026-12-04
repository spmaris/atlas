use super::*;

#[test]
fn chat_without_an_explicit_level_logs_warnings() {
    assert_eq!(resolved_log_level(None, true), LogLevel::Warn);
}

#[test]
fn other_commands_without_an_explicit_level_log_info() {
    assert_eq!(resolved_log_level(None, false), LogLevel::Info);
}

#[test]
fn an_explicit_level_wins_for_chat_and_for_other_commands() {
    assert_eq!(
        resolved_log_level(Some(LogLevel::Debug), true),
        LogLevel::Debug
    );
    assert_eq!(
        resolved_log_level(Some(LogLevel::Error), false),
        LogLevel::Error
    );
    assert_eq!(
        resolved_log_level(Some(LogLevel::Info), true),
        LogLevel::Info
    );
}

#[test]
fn every_level_maps_to_its_lower_case_filter_directive() {
    assert_eq!(LogLevel::Error.as_filter(), "error");
    assert_eq!(LogLevel::Warn.as_filter(), "warn");
    assert_eq!(LogLevel::Info.as_filter(), "info");
    assert_eq!(LogLevel::Debug.as_filter(), "debug");
    assert_eq!(LogLevel::Trace.as_filter(), "trace");
}

fn drained(buffer: &mut buffer::LogBuffer) -> String {
    let mut out = Vec::new();
    assert!(buffer.drain_to(&mut out).is_ok());
    String::from_utf8(out).unwrap_or_default()
}

#[test]
fn held_lines_are_flushed_in_order_and_the_buffer_empties() {
    let mut buffer = buffer::LogBuffer::new();
    buffer.push(b"first\n", 1024);
    buffer.push(b"sec", 1024);
    buffer.push(b"ond\nthird\n", 1024);
    assert_eq!(drained(&mut buffer), "first\nsecond\nthird\n");
    assert_eq!(drained(&mut buffer), "");
}

#[test]
fn the_oldest_lines_are_dropped_at_the_cap_and_counted() {
    let mut buffer = buffer::LogBuffer::new();
    for line in ["aaaa\n", "bbbb\n", "cccc\n", "dddd\n"] {
        buffer.push(line.as_bytes(), 10);
    }
    assert_eq!(
        drained(&mut buffer),
        "cccc\ndddd\natlas-cli: 2 log lines were dropped while the terminal UI was active\n"
    );
    assert_eq!(drained(&mut buffer), "");
}

#[test]
fn a_line_longer_than_the_cap_is_dropped_whole() {
    let mut buffer = buffer::LogBuffer::new();
    buffer.push(b"toolongline\n", 4);
    assert_eq!(
        drained(&mut buffer),
        "atlas-cli: 1 log lines were dropped while the terminal UI was active\n"
    );
}
