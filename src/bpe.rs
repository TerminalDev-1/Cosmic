//! Pure-Rust Byte-Level BPE Tokenizer (ZERO external crates!).
//! Reserves IDs 0..7 for Cosmic `@` meta-tokens (@S1, @E1, @REQ, @OK, @WIPE),
//! IDs 8..263 for raw bytes 0..255, and 264..vocab_size for learned BPE merges.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};

#[allow(dead_code)]
pub const BPE_META_OFFSET: u16 = 8;
pub const BPE_BYTE_BASE: u16 = 8;
pub const BPE_MERGE_BASE: u16 = 264; // 8 + 256

pub struct BpeTokenizer {
    pub vocab_size: usize,
    pub merges: Vec<(u16, u16)>,             // index i -> new token ID (264 + i)
    pub merge_map: HashMap<(u16, u16), u16>, // (a, b) -> merged_id
    pub id_to_bytes: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    /// Train a fast byte-level BPE tokenizer on a sample slice of text (up to 8,192 vocab!).
    pub fn train(sample: &[u8], target_vocab: usize) -> Self {
        let target_vocab = target_vocab.clamp(BPE_MERGE_BASE as usize, 8192);
        let num_merges = target_vocab - BPE_MERGE_BASE as usize;

        let mut id_to_bytes: Vec<Vec<u8>> = Vec::with_capacity(target_vocab);
        let meta_labels = ["@S1", "@E1", "@REQ", "@OK", "@WIPE", "@M5", "@M6", "@M7"];
        for m in meta_labels {
            id_to_bytes.push(m.as_bytes().to_vec());
        }
        for b in 0u8..=255u8 {
            id_to_bytes.push(vec![b]);
        }

        // Convert sample bytes into token IDs (capped at 250K bytes for rich 6K-8K merges)
        let cap = sample.len().min(250_000);
        let mut seq: Vec<u16> = sample[..cap].iter().map(|&b| BPE_BYTE_BASE + b as u16).collect();
        let mut merges = Vec::with_capacity(num_merges);
        let mut merge_map = HashMap::with_capacity(num_merges * 2);

        let mut counts: HashMap<(u16, u16), u32> = HashMap::with_capacity(32768);
        for m_idx in 0..num_merges {
            counts.clear();
            for w in seq.windows(2) {
                *counts.entry((w[0], w[1])).or_insert(0) += 1;
            }
            let best = counts.iter().max_by_key(|&(_, &c)| c);
            let Some((&(a, b), &cnt)) = best else { break; };
            if cnt < 2 {
                break;
            }
            let new_id = BPE_MERGE_BASE + m_idx as u16;
            merges.push((a, b));
            merge_map.insert((a, b), new_id);

            let mut combined = id_to_bytes[a as usize].clone();
            combined.extend_from_slice(&id_to_bytes[b as usize]);
            id_to_bytes.push(combined);

            // In-place merge pass
            let mut dst = 0usize;
            let mut i = 0usize;
            let len = seq.len();
            while i < len {
                if i + 1 < len && seq[i] == a && seq[i + 1] == b {
                    seq[dst] = new_id;
                    dst += 1;
                    i += 2;
                } else {
                    seq[dst] = seq[i];
                    dst += 1;
                    i += 1;
                }
            }
            seq.truncate(dst);
        }

        Self {
            vocab_size: id_to_bytes.len(),
            merges,
            merge_map,
            id_to_bytes,
        }
    }

    /// Fast greedy priority-merge BPE encoding in chunks so 40M chars encodes in ~2s!
    pub fn encode(&self, text: &[u8]) -> Vec<u16> {
        // Split on whitespace-attached words (simple fast pre-tokenization cache!)
        let mut word_cache: HashMap<&[u8], Vec<u16>> = HashMap::with_capacity(16384);
        let mut out = Vec::with_capacity(text.len() / 3);
        let mut start = 0usize;
        let n = text.len();

        while start < n {
            // Group up to 24 bytes per piece, breaking right before spaces/newlines
            let mut end = start + 1;
            while end < n && (end - start) < 24 && text[end] != b' ' && text[end] != b'\n' {
                end += 1;
            }
            let piece = &text[start..end];
            if let Some(cached) = word_cache.get(piece) {
                out.extend_from_slice(cached);
            } else {
                let mut ids: Vec<u16> = piece.iter().map(|&b| BPE_BYTE_BASE + b as u16).collect();
                loop {
                    let mut best_rank = u16::MAX;
                    let mut best_pos = usize::MAX;
                    for i in 0..ids.len().saturating_sub(1) {
                        if let Some(&rank) = self.merge_map.get(&(ids[i], ids[i + 1])) {
                            if rank < best_rank {
                                best_rank = rank;
                                best_pos = i;
                            }
                        }
                    }
                    if best_pos == usize::MAX {
                        break;
                    }
                    ids[best_pos] = best_rank;
                    ids.remove(best_pos + 1);
                }
                if word_cache.len() < 65536 {
                    word_cache.insert(piece, ids.clone());
                }
                out.extend_from_slice(&ids);
            }
            start = end;
        }
        out
    }

    /// Number of bytes token `id` decodes to (0 for an unknown id). Byte-level BPE: the decoded bytes of an
    /// encoding concatenate to the input exactly, so summing these gives each token's byte offset.
    pub fn token_byte_len(&self, id: u16) -> usize {
        self.id_to_bytes.get(id as usize).map_or(0, |b| b.len())
    }

    pub fn decode(&self, ids: &[u16]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if (id as usize) < self.id_to_bytes.len() {
                bytes.extend_from_slice(&self.id_to_bytes[id as usize]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(b"CBPE")?;
        w.write_all(&(self.merges.len() as u32).to_le_bytes())?;
        for &(a, b) in &self.merges {
            w.write_all(&a.to_le_bytes())?;
            w.write_all(&b.to_le_bytes())?;
        }
        w.flush()
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"CBPE" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Bad CBPE magic"));
        }
        let mut nbuf = [0u8; 4];
        r.read_exact(&mut nbuf)?;
        let n_merges = u32::from_le_bytes(nbuf) as usize;

        let mut id_to_bytes: Vec<Vec<u8>> = Vec::with_capacity(BPE_MERGE_BASE as usize + n_merges);
        let meta_labels = ["@S1", "@E1", "@REQ", "@OK", "@WIPE", "@M5", "@M6", "@M7"];
        for m in meta_labels {
            id_to_bytes.push(m.as_bytes().to_vec());
        }
        for b in 0u8..=255u8 {
            id_to_bytes.push(vec![b]);
        }

        let mut merges = Vec::with_capacity(n_merges);
        let mut merge_map = HashMap::with_capacity(n_merges * 2);
        let mut pbuf = [0u8; 4];
        for i in 0..n_merges {
            r.read_exact(&mut pbuf)?;
            let a = u16::from_le_bytes([pbuf[0], pbuf[1]]);
            let b = u16::from_le_bytes([pbuf[2], pbuf[3]]);
            let new_id = BPE_MERGE_BASE + i as u16;
            merges.push((a, b));
            merge_map.insert((a, b), new_id);
            let mut comb = id_to_bytes[a as usize].clone();
            comb.extend_from_slice(&id_to_bytes[b as usize]);
            id_to_bytes.push(comb);
        }

        Ok(Self {
            vocab_size: id_to_bytes.len(),
            merges,
            merge_map,
            id_to_bytes,
        })
    }
}
