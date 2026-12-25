//! The token classes that the Engram tables of a plan are hashed over.

use atlas_backend::DeviceMemoryBackend;
use atlas_runtime::Runtime;
use atlas_tokenizer::Tokenizer;

use crate::error::CliError;

/// Hands the runtime the classes of `tokenizer`. Deriving them walks the whole
/// vocabulary, so a plan without Engram layers is left as it is.
pub fn with_token_classes<B: DeviceMemoryBackend>(
    runtime: Runtime<B>,
    tokenizer: &Tokenizer,
) -> Result<Runtime<B>, CliError> {
    let operations = runtime.plan().operations().iter();
    let expected: Vec<u32> = operations
        .filter_map(|operation| operation.engram())
        .map(|engram| engram.token_classes())
        .collect();
    if expected.is_empty() {
        return Ok(runtime);
    }
    let vocabulary = match tokenizer.compressed_vocabulary() {
        Ok(value) => value,
        Err(source) => return Err(CliError::Tokenizer(source)),
    };
    // Another count means another vocabulary, whose rows would be wrong.
    let count = vocabulary.class_count();
    if let Some(plan) = expected.into_iter().find(|classes| *classes != count) {
        return Err(CliError::TokenClassCount {
            tokenizer: count,
            plan,
        });
    }
    match runtime.with_token_classes(vocabulary.class_of_token().to_vec()) {
        Ok(value) => Ok(value),
        Err(source) => Err(CliError::Runtime(source)),
    }
}
