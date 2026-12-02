use std::collections::HashMap;

pub(crate) struct ByteAlphabet {
    chars: [char; 256],
    bytes: HashMap<char, u8>,
}

fn is_printable_byte(byte: u8) -> bool {
    matches!(byte, 33..=126 | 161..=172 | 174..=255)
}

impl ByteAlphabet {
    pub(crate) fn new() -> Self {
        let mut chars = ['\0'; 256];
        let mut bytes = HashMap::with_capacity(256);
        let mut next_extra: u32 = 256;
        for byte in 0..=255u8 {
            let code = if is_printable_byte(byte) {
                u32::from(byte)
            } else {
                let code = next_extra;
                next_extra = next_extra.saturating_add(1);
                code
            };
            // Codes are below 0x200, so they are always valid scalar values.
            let character = char::from_u32(code).unwrap_or('\u{FFFD}');
            chars[usize::from(byte)] = character;
            bytes.insert(character, byte);
        }
        Self { chars, bytes }
    }

    pub(crate) fn char_of(&self, byte: u8) -> char {
        self.chars[usize::from(byte)]
    }

    pub(crate) fn byte_of(&self, character: char) -> Option<u8> {
        self.bytes.get(&character).copied()
    }
}
