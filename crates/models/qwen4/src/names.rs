pub(crate) const LANGUAGE_MODEL_PREFIX: &str = "model.language_model.";

pub(crate) fn layer_prefix(layer: u32) -> String {
    format!("{LANGUAGE_MODEL_PREFIX}layers.{layer}.")
}

pub(crate) const DRAFT_PREFIX: &str = "mtp.";
