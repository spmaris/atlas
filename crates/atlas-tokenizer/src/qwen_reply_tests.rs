use super::{ReplyParser, ReplyPiece};

/// The bytes searched while `reply` arrives `step` bytes at a time.
fn scanned(reply: &str, step: usize) -> (usize, Vec<ReplyPiece>) {
    let mut parser = ReplyParser::new(&[]);
    let mut pieces = Vec::new();
    for part in reply.as_bytes().chunks(step) {
        pieces.extend(parser.push(&String::from_utf8_lossy(part)));
    }
    pieces.extend(parser.finish());
    (parser.scanned, pieces)
}

#[test]
fn a_reply_is_searched_once_however_it_arrives() {
    let open = "<tool_call>\n<function=f>\n<parameter=s>\n";
    let close = "\n</parameter>\n</function>\n</tool_call>";
    let replies = [
        format!("{open}{}{close}", "abcd".repeat(4000)),
        format!("{open}{}{close}", "</function>".repeat(2000)),
        format!("<tool_call>\n<function={}", ">>>>".repeat(4000)),
        "<tool_call> and ".repeat(1000),
        "a < b ".repeat(2000),
    ];
    for reply in &replies {
        for step in [1, 4, 64] {
            let (work, _) = scanned(reply, step);
            // A push looks again only at what a mark could still begin in.
            assert!(
                work <= 40 * reply.len(),
                "{work} bytes for {} in steps of {step}",
                reply.len()
            );
        }
    }
}

#[test]
fn a_search_resumed_inside_a_mark_finds_it() {
    let reply = "<tool_call>\r\n<function=f>\r\n</function>\r\n</tool_call>";
    let call = ReplyPiece::Call {
        name: "f".to_owned(),
        arguments: "{}".to_owned(),
    };
    for step in 1..reply.len() {
        assert_eq!(
            scanned(reply, step).1,
            std::slice::from_ref(&call),
            "{step}"
        );
    }
}
