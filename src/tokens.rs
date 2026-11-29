//! Pure numeric Token IDs (u16) + `@`-prefixed internal meta-tokens.
//! IDs 0..31 are reserved for native internal control/meta signals (`@S1`, `@E1`, `@REQ`, `@OK`, `@WIPE`).
//! IDs 32.. map cleanly to character/byte vocabulary tokens.

pub const META_S1: u16 = 0;    // @S1   — Start of turn
pub const META_E1: u16 = 1;    // @E1   — End of turn
pub const META_REQ: u16 = 2;   // @REQ  — Internal recall request to knowledge.rs
pub const META_OK: u16 = 3;    // @OK   — Flush complete acknowledgment to knowledge.rs
pub const META_WIPE: u16 = 4;  // @WIPE — Native model-controlled context compaction trigger
pub const CONTENT_OFFSET: u16 = 8; // First content token ID (leaves 0..7 for @ meta-tokens)

pub struct NumericVocab {
    pub id_to_char: Vec<char>,
    pub char_to_id: [u16; 256],
    pub vocab_size: usize,
}

impl NumericVocab {
    /// Build a compact deterministic numeric vocabulary from raw ASCII training text.
    pub fn from_text(text: &str) -> Self {
        let mut seen = [false; 256];
        for b in text.bytes() {
            if b == b'\n' || b == b'\t' || (32..=126).contains(&b) {
                seen[b as usize] = true;
            }
        }
        let mut id_to_char = vec!['\0'; CONTENT_OFFSET as usize];
        let mut char_to_id = [CONTENT_OFFSET; 256];
        for b in 0..256usize {
            if seen[b] {
                let id = id_to_char.len() as u16;
                id_to_char.push(b as u8 as char);
                char_to_id[b] = id;
            }
        }
        let vocab_size = id_to_char.len();
        Self { id_to_char, char_to_id, vocab_size }
    }

    pub fn encode(&self, text: &str) -> Vec<u16> {
        let mut out = Vec::with_capacity(text.len() + 2);
        out.push(META_S1);
        for b in text.bytes() {
            if b == b'\n' || b == b'\t' || (32..=126).contains(&b) {
                out.push(self.char_to_id[b as usize]);
            }
        }
        out
    }

    pub fn format_token(&self, id: u16) -> String {
        match id {
            META_S1 => "@S1".to_string(),
            META_E1 => "@E1".to_string(),
            META_REQ => "@REQ".to_string(),
            META_OK => "@OK".to_string(),
            META_WIPE => "@WIPE".to_string(),
            _ if (id as usize) < self.vocab_size => self.id_to_char[id as usize].to_string(),
            _ => format!("@U{}", id),
        }
    }
}
