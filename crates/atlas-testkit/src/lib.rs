//! This crate is dev-only: other crates may list it solely under
//! `[dev-dependencies]`.

pub mod deepseek_adapter_fixture;
pub mod latent_fixture;

#[track_caller]
pub fn ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}
