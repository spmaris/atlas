//! JSON that keeps the order of its keys and prints like Python's `json.dumps`
//! with `ensure_ascii=False`. Tool schemas and arguments are part of a prompt,
//! so their text has to be the one the model was trained on.

use std::{collections::HashMap, fmt};

use serde::{
    Deserializer,
    de::{DeserializeSeed, MapAccess, SeqAccess, Visitor},
};

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum OrderedJson {
    Null,
    Bool(bool),
    Integer(i128),
    /// The digits of an integer beyond 64 bits, as they were written.
    LongInteger(String),
    Float(f64),
    Text(String),
    Array(Vec<OrderedJson>),
    Object(Vec<(String, OrderedJson)>),
}

impl OrderedJson {
    /// Reads one JSON value. No integer loses digits.
    pub(crate) fn parse(text: &str) -> Result<Self, serde_json::Error> {
        let mut numbers = Numbers { rest: text };
        let mut deserializer = serde_json::Deserializer::from_str(text);
        let value = match (AnyValue {
            numbers: &mut numbers,
        })
        .deserialize(&mut deserializer)
        {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match deserializer.end() {
            Ok(()) => Ok(value),
            Err(error) => Err(error),
        }
    }

    pub(crate) fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            _ => None,
        }
    }
}

/// Sets `key`, in its old place if it is already there.
pub(crate) fn set(entries: &mut Vec<(String, OrderedJson)>, key: &str, value: OrderedJson) {
    match entries.iter_mut().find(|(name, _)| name == key) {
        Some((_, slot)) => *slot = value,
        None => entries.push((key.to_owned(), value)),
    }
}

pub(crate) fn get<'a>(entries: &'a [(String, OrderedJson)], key: &str) -> Option<&'a OrderedJson> {
    let entry = entries.iter().find(|(name, _)| name == key);
    entry.map(|(_, value)| value)
}

/// The number literals of a JSON text in order. A number beyond 64 bits
/// reaches a visitor as a float, so its digits are read from the text.
struct Numbers<'t> {
    rest: &'t str,
}

impl<'t> Numbers<'t> {
    /// The next literal outside a string.
    fn next(&mut self) -> &'t str {
        let text = self.rest;
        let mut in_string = false;
        let mut escaped = false;
        for (at, byte) in text.bytes().enumerate() {
            match byte {
                _ if escaped => escaped = false,
                b'\\' if in_string => escaped = true,
                b'"' => in_string = !in_string,
                b'-' | b'0'..=b'9' if !in_string => {
                    let part = |byte: u8| byte.is_ascii_digit() || b"-+.eE".contains(&byte);
                    let tail = &text[at..];
                    let length = tail.bytes().position(|byte| !part(byte));
                    let (literal, rest) = tail.split_at(length.unwrap_or(tail.len()));
                    self.rest = rest;
                    return literal;
                }
                _ => {}
            }
        }
        self.rest = "";
        ""
    }
}

struct AnyValue<'n, 't> {
    numbers: &'n mut Numbers<'t>,
}

impl<'de> DeserializeSeed<'de> for AnyValue<'_, '_> {
    type Value = OrderedJson;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<OrderedJson, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for AnyValue<'_, '_> {
    type Value = OrderedJson;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_unit<E>(self) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Null)
    }

    fn visit_bool<E>(self, value: bool) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Bool(value))
    }

    fn visit_u64<E>(self, value: u64) -> Result<OrderedJson, E> {
        self.numbers.next();
        Ok(OrderedJson::Integer(i128::from(value)))
    }

    fn visit_i64<E>(self, value: i64) -> Result<OrderedJson, E> {
        self.numbers.next();
        Ok(OrderedJson::Integer(i128::from(value)))
    }

    fn visit_f64<E>(self, value: f64) -> Result<OrderedJson, E> {
        let literal = self.numbers.next();
        Ok(match literal.contains(['.', 'e', 'E']) {
            // Correctly rounded, as Python reads it.
            true => OrderedJson::Float(literal.parse().unwrap_or(value)),
            // Python reads `-0` as the integer 0, not as a negative float.
            false if literal == "-0" => OrderedJson::Integer(0),
            false => OrderedJson::LongInteger(literal.to_owned()),
        })
    }

    fn visit_str<E>(self, value: &str) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Text(value.to_owned()))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<OrderedJson, A::Error> {
        let mut array = Vec::new();
        loop {
            let item = AnyValue {
                numbers: &mut *self.numbers,
            };
            match items.next_element_seed(item) {
                Ok(Some(item)) => array.push(item),
                Ok(None) => return Ok(OrderedJson::Array(array)),
                Err(error) => return Err(error),
            }
        }
    }

    fn visit_map<A: MapAccess<'de>>(self, mut items: A) -> Result<OrderedJson, A::Error> {
        let mut entries = Members::default();
        loop {
            let key = match items.next_key::<String>() {
                Ok(Some(key)) => key,
                Ok(None) => return Ok(OrderedJson::Object(entries.list)),
                Err(error) => return Err(error),
            };
            let value = AnyValue {
                numbers: &mut *self.numbers,
            };
            match items.next_value_seed(value) {
                Ok(value) => entries.set(key, value),
                Err(error) => return Err(error),
            }
        }
    }
}

/// The members of an object being read. Like a Python dictionary, the last of
/// equal keys counts, in the place of the first.
#[derive(Default)]
pub(crate) struct Members {
    pub(crate) list: Vec<(String, OrderedJson)>,
    places: HashMap<String, usize>,
}

impl Members {
    pub(crate) fn set(&mut self, key: String, value: OrderedJson) {
        match self.places.get(&key).and_then(|at| self.list.get_mut(*at)) {
            Some((_, slot)) => *slot = value,
            None => {
                self.places.insert(key.clone(), self.list.len());
                self.list.push((key, value));
            }
        }
    }
}

impl fmt::Display for OrderedJson {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => formatter.write_str("null"),
            Self::Bool(value) => write!(formatter, "{value}"),
            Self::Integer(value) => write!(formatter, "{value}"),
            Self::LongInteger(digits) => formatter.write_str(digits),
            Self::Float(value) => formatter.write_str(&float_text(*value)),
            Self::Text(text) => write_text(formatter, text),
            Self::Array(items) => {
                formatter.write_str("[")?;
                for (index, item) in items.iter().enumerate() {
                    let separator = if index == 0 { "" } else { ", " };
                    write!(formatter, "{separator}{item}")?;
                }
                formatter.write_str("]")
            }
            Self::Object(entries) => {
                formatter.write_str("{")?;
                for (index, (key, value)) in entries.iter().enumerate() {
                    formatter.write_str(if index == 0 { "" } else { ", " })?;
                    write_text(formatter, key)?;
                    write!(formatter, ": {value}")?;
                }
                formatter.write_str("}")
            }
        }
    }
}

fn write_text(formatter: &mut fmt::Formatter<'_>, text: &str) -> fmt::Result {
    formatter.write_str("\"")?;
    for character in text.chars() {
        match character {
            '"' => formatter.write_str("\\\"")?,
            '\\' => formatter.write_str("\\\\")?,
            '\n' => formatter.write_str("\\n")?,
            '\r' => formatter.write_str("\\r")?,
            '\t' => formatter.write_str("\\t")?,
            '\u{8}' => formatter.write_str("\\b")?,
            '\u{c}' => formatter.write_str("\\f")?,
            control if control < ' ' => write!(formatter, "\\u{:04x}", u32::from(control))?,
            other => write!(formatter, "{other}")?,
        }
    }
    formatter.write_str("\"")
}

/// Python's `repr` of a float: the shortest digits, with an exponent of at
/// least two digits below 1e-4 and from 1e16 up.
fn float_text(value: f64) -> String {
    let scientific = format!("{value:e}");
    let exponent = scientific
        .split_once('e')
        .and_then(|(digits, exponent)| Some((digits, exponent.parse::<i32>().ok()?)));
    match exponent {
        Some((digits, exponent)) if value != 0.0 && !(-4..16).contains(&exponent) => {
            let sign = if exponent < 0 { '-' } else { '+' };
            format!("{digits}e{sign}{:02}", exponent.abs())
        }
        _ => format!("{value:?}"),
    }
}
