pub(crate) fn report(error: &dyn std::error::Error) {
    let chain = format_error_chain(error);
    tracing::error!(error_chain = %chain, "Atlas operation failed");
}

#[must_use]
pub(crate) fn format_error_chain(error: &dyn std::error::Error) -> String {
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
mod tests;
