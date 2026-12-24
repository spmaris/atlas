#![recursion_limit = "256"]
//! The parts of the DeepSeek-V4.1 reference that need no checkpoint.
#[path = "deepseek_v41/attention.rs"]
mod attention;
#[path = "deepseek_v41/hashing.rs"]
mod hashing;
#[path = "deepseek_v41/quantisers.rs"]
mod quantisers;
#[path = "deepseek_v41/roles.rs"]
mod roles;
#[path = "deepseek_v41/selection.rs"]
mod selection;
