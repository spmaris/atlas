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
