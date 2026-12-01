use std::io;

use super::*;

#[derive(Debug, thiserror::Error)]
#[error("outer boundary")]
struct Outer {
    #[source]
    source: Middle,
}

#[derive(Debug, thiserror::Error)]
#[error("middle boundary")]
struct Middle {
    #[source]
    source: io::Error,
}

#[test]
fn error_chain_contains_every_source_in_order() {
    let error = Outer {
        source: Middle {
            source: io::Error::new(io::ErrorKind::NotFound, "root cause"),
        },
    };

    assert_eq!(
        format_error_chain(&error),
        "outer boundary: middle boundary: root cause"
    );
}
