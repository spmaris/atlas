use std::{collections::BTreeMap, fs, path::Path};

use serde::Deserialize;

use crate::{CheckpointError, unique_map::UniqueStringMap};

#[derive(Deserialize)]
struct ManifestDocument {
    weight_map: Option<UniqueStringMap<String>>,
}

pub(crate) fn read_weight_map(path: &Path) -> Result<BTreeMap<String, String>, CheckpointError> {
    let bytes = match fs::read(path) {
        Ok(value) => value,
        Err(source) => {
            return Err(CheckpointError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let document: ManifestDocument = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(source) => {
            return Err(CheckpointError::MalformedJson {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    match document.weight_map {
        Some(weight_map) => {
            let (weight_map, duplicate) = weight_map.into_parts();
            match duplicate {
                Some(tensor) => Err(CheckpointError::DuplicateTensor { tensor }),
                None => Ok(weight_map),
            }
        }
        None => Err(CheckpointError::MissingWeightMap {
            path: path.to_path_buf(),
        }),
    }
}
