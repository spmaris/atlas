pub fn report(error: &dyn std::error::Error) {
    let chain = format_error_chain(error);
    tracing::error!(error_chain = %chain, "Atlas operation failed");
}

#[must_use]
pub fn format_error_chain(error: &dyn std::error::Error) -> String {
    let mut chain = error.to_string();
    let mut source = error.source();
    loop {
        match source {
            Some(value) => {
                chain.push_str(": ");
                chain.push_str(&value.to_string());
                source = value.source();
            }
            None => return chain,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::format_error_chain;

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
}
