"""
cosmic_bpe.py - Pure-Python mirror of src/bpe.rs (encode/decode only).
Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)

Used by the corpus builders to measure EXACT token lengths, so no training example is
silently truncated by the 512-token window of `--aligned` training.

Mirrors the Rust tokenizer exactly:
  - IDs 0..7 are meta tokens, 8..263 raw bytes, 264.. learned merges (merge i -> id 264 + i)
  - text is cut into pieces of up to 24 bytes, breaking right before ' ' and '\n'
  - inside a piece, repeatedly apply the merge with the lowest id until none applies
"""

import struct

BYTE_BASE = 8
MERGE_BASE = 264
META = ["@S1", "@E1", "@REQ", "@OK", "@WIPE", "@M5", "@M6", "@M7"]


class CosmicBPE:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            data = f.read()
        if data[:4] != b"CBPE":
            raise ValueError("Bad CBPE magic")
        (n,) = struct.unpack_from("<I", data, 4)
        self.merge_map = {}
        self.id_to_bytes = [m.encode() for m in META] + [bytes([b]) for b in range(256)]
        off = 8
        for i in range(n):
            a, b = struct.unpack_from("<HH", data, off)
            off += 4
            self.merge_map[(a, b)] = MERGE_BASE + i
            self.id_to_bytes.append(self.id_to_bytes[a] + self.id_to_bytes[b])
        self.vocab_size = len(self.id_to_bytes)
        self._cache = {}

    def _encode_piece(self, piece: bytes) -> list:
        ids = [BYTE_BASE + b for b in piece]
        mm = self.merge_map
        while True:
            best_rank, best_pos = None, -1
            for i in range(len(ids) - 1):
                r = mm.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pos = r, i
            if best_pos < 0:
                return ids
            ids[best_pos : best_pos + 2] = [best_rank]

    def encode(self, text) -> list:
        data = text.encode("utf-8") if isinstance(text, str) else text
        out = []
        n = len(data)
        start = 0
        cache = self._cache
        while start < n:
            end = start + 1
            while end < n and (end - start) < 24 and data[end] != 0x20 and data[end] != 0x0A:
                end += 1
            piece = data[start:end]
            ids = cache.get(piece)
            if ids is None:
                ids = self._encode_piece(piece)
                if len(cache) < 200000:
                    cache[piece] = ids
            out.extend(ids)
            start = end
        return out

    def decode(self, ids) -> str:
        return b"".join(self.id_to_bytes[i] for i in ids if i < self.vocab_size).decode("utf-8", "replace")

    def sft_lengths(self, example: str):
        """(prompt_tokens, answer_tokens) exactly as src/main.rs parse_sft_examples splits them."""
        key = "\nAssistant: "
        pos = example.find(key)
        if pos < 0:
            return None
        split = pos + len(key)
        return len(self.encode(example[:split])), len(self.encode(example[split:]))


if __name__ == "__main__":
    import sys

    tok = CosmicBPE(sys.argv[1])
    for s in sys.argv[2:]:
        ids = tok.encode(s)
        assert tok.decode(ids) == s
        print(len(ids), ids[:24])
