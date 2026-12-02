use crate::chat::capacity::parse_mem_available;

#[test]
fn mem_available_is_read_in_bytes() {
    let text = "MemTotal:       32768000 kB\nMemAvailable:   16384000 kB\n";
    assert_eq!(parse_mem_available(text), Some(16_384_000 * 1024));
}

#[test]
fn text_without_mem_available_gives_none() {
    assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
    assert_eq!(parse_mem_available("MemAvailable: lots\n"), None);
    assert_eq!(parse_mem_available(""), None);
}
