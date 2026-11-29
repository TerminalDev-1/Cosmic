"""
Receipt #1: 100% Fair Head-to-Head Baseline — Modern FlashRoPE-TF (53.42M params)
vs. Cosmic v0.5 [50M] (53.43M params) on EXACT SAME FineWeb-Edu 120M/4M split
and EXACT SAME Pure-Rust cosmic_bpe_2048.cbpe tokenizer (15.0 min on RTX 4060 Ti).
"""
import math
import os
import struct
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device = torch.device("cuda")


# ---------------------------------------------------------------------------
# 1. Exact Loader + Fast Word-Cached Encoder for cosmic_bpe_2048.cbpe
# ---------------------------------------------------------------------------
class CosmicBpePy:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            magic = f.read(4)
            assert magic == b"CBPE", f"Bad magic: {magic}"
            n_merges = struct.unpack("<I", f.read(4))[0]
            self.id_to_bytes = [
                b"@S1", b"@E1", b"@REQ", b"@OK", b"@WIPE", b"@M5", b"@M6", b"@M7"
            ] + [bytes([b]) for b in range(256)]
            self.merge_map = {}
            for i in range(n_merges):
                a, b = struct.unpack("<HH", f.read(4))
                nid = 264 + i
                self.merge_map[(a, b)] = nid
                self.id_to_bytes.append(self.id_to_bytes[a] + self.id_to_bytes[b])
        self.vocab_size = len(self.id_to_bytes)

    def encode(self, data: bytes) -> np.ndarray:
        cache = {}
        out = []
        n = len(data)
        start = 0
        merge_map = self.merge_map
        while start < n:
            end = start + 1
            lim = min(n, start + 24)
            while end < lim and data[end] != 32 and data[end] != 10:
                end += 1
            piece = data[start:end]
            cached = cache.get(piece)
            if cached is not None:
                out.extend(cached)
            else:
                ids = [8 + b for b in piece]
                while len(ids) > 1:
                    best_rank = 65535
                    best_pos = -1
                    for i in range(len(ids) - 1):
                        r = merge_map.get((ids[i], ids[i + 1]))
                        if r is not None and r < best_rank:
                            best_rank = r
                            best_pos = i
                    if best_pos == -1:
                        break
                    ids[best_pos] = best_rank
                    del ids[best_pos + 1]
                if len(cache) < 65536:
                    cache[piece] = ids
                out.extend(ids)
            start = end
        return np.array(out, dtype=np.uint16)

    def decode(self, ids) -> str:
        return b"".join(self.id_to_bytes[int(i)] for i in ids if int(i) < self.vocab_size).decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 2. Modern FlashAttention + RoPE + RMSNorm + SwiGLU Transformer (53.42M)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x, cos, sin):
    # x: (B, H, T, Dh)
    dh = x.shape[-1] // 2
    x1, x2 = x[..., :dh], x[..., dh:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class FlashRoPEBlock(nn.Module):
    def __init__(self, d=640, n_heads=10, f=1792):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ln1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ln2 = RMSNorm(d)
        self.gu = nn.Linear(d, 2 * f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.ln2(x)
        g, u = self.gu(h2).chunk(2, dim=-1)
        x = x + self.down(F.silu(g) * u)
        return x


class FlashRoPETF(nn.Module):
    def __init__(self, vocab=2048, l=10, d=640, n_heads=10, f=1792, max_t=512):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([FlashRoPEBlock(d, n_heads, f) for _ in range(l)])
        self.ln_f = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

        hd = d // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2).float() / hd))
        pos = torch.arange(max_t).float()
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for blk in self.blocks:
            nn.init.normal_(blk.o_proj.weight, std=0.02 / math.sqrt(2 * l))
            nn.init.normal_(blk.down.weight, std=0.02 / math.sqrt(2 * l))

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb(idx)
        cos = self.cos[:, :, :T, :]
        sin = self.sin[:, :, :T, :]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.lm_head(self.ln_f(x))


def wsd_lr(frac, max_lr=1.0e-3, min_lr=4.0e-5):
    if frac < 0.05:
        return max_lr * (frac / 0.05)
    elif frac < 0.70:
        return max_lr
    p = (frac - 0.70) / 0.30
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * p))


@torch.no_grad()
def verify_strict_causality(model, vocab, T=512):
    model.eval()
    x = torch.randint(0, vocab, (2, T), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1 = model(x).float()
    x2 = x.clone()
    x2[:, T // 2:] = (x2[:, T // 2:] + 17) % vocab
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y2 = model(x2).float()
    past_diff = (y1[:, :T // 2] - y2[:, :T // 2]).abs().max().item()
    fut_diff = (y1[:, T // 2:] - y2[:, T // 2:]).abs().max().item()
    model.train()
    return past_diff, fut_diff


def main():
    t_prep = time.time()
    bpe = CosmicBpePy("cosmic_bpe_2048.cbpe")
    with open("../data/fineweb_edu_train_120m.txt", "rb") as f:
        tr_bytes = f.read()
    with open("../data/fineweb_edu_val_4m.txt", "rb") as f:
        va_bytes = f.read()
    tr_ids = bpe.encode(tr_bytes)
    va_ids = bpe.encode(va_bytes)
    chars_per_tok = len(tr_bytes) / len(tr_ids)
    print(f"BPE Corpus: train={len(tr_ids)/1e6:.2f}M toks ({chars_per_tok:.2f} chars/tok) | val={len(va_ids)/1e6:.2f}M toks | prep={time.time()-t_prep:.2f}s", flush=True)

    B, T = 16, 512
    model = FlashRoPETF(vocab=bpe.vocab_size, l=10, d=640, n_heads=10, f=1792, max_t=T).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, betas=(0.9, 0.95), weight_decay=0.02, fused=True)

    print("=============================================================================", flush=True)
    print(f"RECEIPT #1 BASELINE: FlashRoPE-TF [50M] (PyTorch BF16 + FlashAttention + RoPE)", flush=True)
    print(f"  Exact Params: {n_params} ({n_params/1e6:.2f}M) vs Cosmic v0.5 [50M]: 53.43M", flush=True)
    print(f"  Batch={B}x{T} ({B*T} toks/step) | Exact same FineWeb-Edu + BPE-2048!", flush=True)
    print("=============================================================================", flush=True)

    pd, fd = verify_strict_causality(model, bpe.vocab_size, T)
    assert pd == 0.0 and fd > 1e-4, f"Causality FAIL: {pd}, {fd}"
    print(f"  [QA PASS] FlashRoPE-TF [50M]: past_diff={pd:.2e}, future_diff={fd:.4f}", flush=True)

    def get_batch(arr, rng):
        ix = rng.integers(0, len(arr) - T - 2, size=B)
        x = np.stack([arr[i:i + T] for i in ix]).astype(np.int64)
        y = np.stack([arr[i + 1:i + T + 1] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)

    @torch.no_grad()
    def eval_bpc(batches=8):
        model.eval()
        vrng = np.random.default_rng(999)
        tot = 0.0
        for _ in range(batches):
            x, y = get_batch(va_ids, vrng)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            tot += loss.item() / math.log(2.0)
        model.train()
        return (tot / batches) / chars_per_tok

    print(f"  [t=0.00m] initial val_BPC = {eval_bpc(4):.4f}", flush=True)

    rng = np.random.default_rng(2026)
    budget_sec = 900.0
    t0 = time.time()
    step = 0
    total_toks = 0
    next_log = 30.0
    peak_sys_mb = 0.0

    while (time.time() - t0) < budget_sec:
        el = time.time() - t0
        lr = wsd_lr(min(el / budget_sec, 1.0))
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y = get_batch(tr_ids, rng)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        step += 1
        total_toks += B * T
        if step == 5:
            free_b, tot_b = torch.cuda.mem_get_info()
            peak_sys_mb = (tot_b - free_b) / (1024.0 * 1024.0)

        el = time.time() - t0
        if el >= next_log:
            tps = total_toks / el
            cps = tps * chars_per_tok
            tr_bpc = (loss.item() / math.log(2.0)) / chars_per_tok
            vbpc = eval_bpc(8)
            print(
                f"  [FlashRoPE-TF 50m] t={el/60.0:4.2f}m | step={step:4d} | {tps:6.0f} tok/s ({cps:7.0f} chars/s) | tr_BPC={tr_bpc:.4f} | val_BPC={vbpc:.4f}",
                flush=True,
            )
            next_log += 30.0

    total_sec = time.time() - t0
    final_val = eval_bpc(24)
    avg_tps = total_toks / total_sec
    avg_cps = avg_tps * chars_per_tok
    alloc_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    print(
        f"\n>>> [FlashRoPE-TF 50M] DONE @ {total_sec/60.0:.2f}m | {step} steps | {total_toks/1e6:.2f}M toks ({avg_tps:.0f} tok/s = {avg_cps:.0f} chars/s) | FINAL val_BPC = {final_val:.4f} | Peak PyTorch VRAM = {alloc_mb:.1f} MB | System GPU VRAM = {peak_sys_mb:.1f} MB ({peak_sys_mb/1024.0:.2f} GB)",
        flush=True,
    )

    print("\n=== FlashRoPE-TF [50M] Live Unseen Completions ===", flush=True)
    model.eval()
    prompts = [
        "Photosynthesis is the biological process by which green plants ",
        "In computer science, an operating system manages hardware resources by ",
        "The history of ancient civilizations shows that rivers were important because ",
    ]
    for i, pr in enumerate(prompts):
        ids = list(bpe.encode(pr.encode("utf-8")))
        torch.manual_seed(100 + i)
        with torch.no_grad():
            for _ in range(96):
                inp = torch.tensor([ids[-T:]], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(inp)[0, -1].float() / 0.55
                nxt = torch.multinomial(F.softmax(lg, dim=-1), 1).item()
                ids.append(nxt)
        print(f"\n[Sample {i+1}]\n{bpe.decode(ids)}", flush=True)


if __name__ == "__main__":
    main()
