use std::{collections::BTreeMap, fmt, marker::PhantomData};

use serde::{Deserialize, Deserializer, de::MapAccess, de::Visitor};

pub(crate) struct UniqueStringMap<V> {
    entries: BTreeMap<String, V>,
    duplicate: Option<String>,
}

impl<V> UniqueStringMap<V> {
    pub(crate) fn into_parts(self) -> (BTreeMap<String, V>, Option<String>) {
        (self.entries, self.duplicate)
    }
}

impl<'de, V> Deserialize<'de> for UniqueStringMap<V>
where
    V: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(UniqueStringMapVisitor { value: PhantomData })
    }
}

struct UniqueStringMapVisitor<V> {
    value: PhantomData<V>,
}

impl<'de, V> Visitor<'de> for UniqueStringMapVisitor<V>
where
    V: Deserialize<'de>,
{
    type Value = UniqueStringMap<V>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object with unique string keys")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut entries = BTreeMap::new();
        let mut duplicate = None;
        loop {
            let next = match map.next_entry::<String, V>() {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let (key, value) = match next {
                Some(value) => value,
                None => break,
            };
            if entries.contains_key(&key) {
                if duplicate.is_none() {
                    duplicate = Some(key);
                }
                continue;
            }
            entries.insert(key, value);
        }
        Ok(UniqueStringMap { entries, duplicate })
    }
}
