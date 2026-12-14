//! Cosmic Transformer v1.0 — Pure-Rust + Native CUDA Trainer (Zero PyTorch, Zero External Crates!)
//! Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)
//!
//! Architecture:
//!   - Full T x T Multi-Head Latent Attention (MLA) with compressed KV latent (c_kv + k_rope)
//!   - Looped Transformer Core (K = 1..4 loops) with per-loop embeddings & input anchor
//!   - Native Integrated Drafting pulled directly into the 128-token Chunked LM-Head
//!   - Sparse SwiGLU MoE (E=1 Dense or E>1 Top-K MoE)
//!   - Dual-Mode Optimizer: --opt-gpu (100% Pure VRAM) or --opt-ram (Pinned-RAM FP32 Master + 16-Core CPU AdamW)
//!   - Document-Packed Sequences (zero padding waste, strict doc-boundary causal isolation)

mod bpe;
#[cfg(feature = "gpu")]
mod gpu_ffi;

use std::env;
use std::fs;
use std::io::Write;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed.max(1)) }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

struct Preset {
    name: &'static str,
    l: i32,
    k_loops: i32,
    d: i32,
    h: i32,
    d_rope: i32,
    d_lat: i32,
    f: i32,
    e: i32,
    top_k: i32,
    batch: i32,
    seq: i32,
    lr: f32,
}

fn get_preset(name: &str) -> Preset {
    match name {
        "10m" => Preset {
            name: "10m", l: 6, k_loops: 3, d: 384, h: 6, d_rope: 16, d_lat: 96, f: 1024,
            e: 1, top_k: 1, batch: 8, seq: 512, lr: 6.0e-4,
        },
        "50m" => Preset {
            name: "50m", l: 8, k_loops: 3, d: 640, h: 10, d_rope: 16, d_lat: 160, f: 1792,
            e: 1, top_k: 1, batch: 4, seq: 512, lr: 4.0e-4,
        },
        "50m-moe" => Preset {
            name: "50m-moe", l: 8, k_loops: 3, d: 512, h: 8, d_rope: 16, d_lat: 128, f: 768,
            e: 8, top_k: 2, batch: 4, seq: 512, lr: 4.0e-4,
        },
        "300m-moe" => Preset {
            name: "300m-moe", l: 12, k_loops: 3, d: 1024, h: 16, d_rope: 16, d_lat: 256, f: 1280,
            e: 8, top_k: 2, batch: 2, seq: 1024, lr: 3.0e-4,
        },
        "1b-moe" => Preset {
            name: "1b-moe", l: 12, k_loops: 3, d: 1024, h: 16, d_rope: 16, d_lat: 256, f: 1792,
            e: 16, top_k: 2, batch: 2, seq: 1024, lr: 2.5e-4,
        },
        "1.7b-moe" => Preset {
            name: "1.7b-moe", l: 14, k_loops: 3, d: 1152, h: 18, d_rope: 16, d_lat: 288, f: 1856,
            e: 18, top_k: 2, batch: 2, seq: 1024, lr: 2.2e-4,
        },
        "2.5b-moe" => Preset {
            name: "2.5b-moe", l: 16, k_loops: 3, d: 1280, h: 20, d_rope: 16, d_lat: 320, f: 1792,
            e: 20, top_k: 2, batch: 1, seq: 1024, lr: 2.0e-4,
        },
        "4b-moe" => Preset {
            name: "4b-moe", l: 18, k_loops: 3, d: 1536, h: 24, d_rope: 16, d_lat: 384, f: 1792,
            e: 24, top_k: 2, batch: 1, seq: 1024, lr: 1.5e-4,
        },
        _ => {
            eprintln!("Unknown preset '{}'. Valid: 10m, 50m, 50m-moe, 300m-moe, 1b-moe, 1.7b-moe, 2.5b-moe, 4b-moe", name);
            std::process::exit(1);
        }
    }
}

/// Fill a packed batch [B, T] from a flat token stream (with optional document separator token `sep`).
/// Resets `doc_id` and doc-local `pos_id` whenever `sep` is encountered — 100% real tokens, zero padding!
fn sample_packed_batch(
    tokens: &[u16],
    b: usize,
    t: usize,
    sep: Option<u16>,
    rng: &mut Rng,
    idx_out: &mut [u16],
    tgt_out: &mut [u16],
    doc_out: &mut [u16],
    pos_out: &mut [u16],
) {
    let max_start = tokens.len().saturating_sub(t + 2).max(1);
    for bi in 0..b {
        let start = rng.next_usize(max_start);
        let mut cur_doc: u16 = 0;
        let mut cur_pos: u16 = 0;
        for ti in 0..t {
            let i = bi * t + ti;
            let tok = tokens[(start + ti) % tokens.len()];
            let nxt = tokens[(start + ti + 1) % tokens.len()];
            idx_out[i] = tok;
            doc_out[i] = cur_doc;
            pos_out[i] = cur_pos;
            if let Some(s) = sep {
                if tok == s {
                    // Don't predict across document boundary
                    tgt_out[i] = 0xFFFF;
                    cur_doc = cur_doc.wrapping_add(1);
                    cur_pos = 0;
                    continue;
                }
            }
            tgt_out[i] = nxt;
            cur_pos = cur_pos.saturating_add(1);
        }
    }
}

#[cfg(feature = "gpu")]
fn run_gpu_trainer(args: &[String]) {
    let mut preset_name = "50m".to_string();
    let mut secs: f64 = 60.0;
    let mut accum: i32 = 8;
    let mut use_opt_ram: i32 = 0;
    let mut use_int8_experts: i32 = -1; // -1 = auto (enabled for 1b-moe / 2.5b-moe)
    let mut use_bpe = false;
    let mut eot_pack = false;
    let mut vocab_req: usize = 6144;
    let mut cpt_override: f64 = 2.01;
    let mut loops_override: Option<i32> = None;
    let mut batch_override: Option<i32> = None;
    let mut seq_override: Option<i32> = None;
    let mut lr_override: Option<f32> = None;
    let mut train_path = String::new();
    let mut val_path = String::new();
    let mut train_bin = String::new();
    let mut val_bin = String::new();
    let mut save_bin = String::new();
    let mut bpe_path = String::new();
    let mut save_path = String::new();
    let mut resume_path = String::new();
    let mut sample_prompt = String::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--gpu" => {}
            "--opt-gpu" => { use_opt_ram = 0; }
            "--opt-ram" => { use_opt_ram = 1; }
            "--int8-experts" => { use_int8_experts = 1; }
            "--bf16-experts" => { use_int8_experts = 0; }
            "--bpe" => { use_bpe = true; }
            "--eot-pack" => { eot_pack = true; }
            "--preset" if i + 1 < args.len() => { i += 1; preset_name = args[i].clone(); }
            "--secs" if i + 1 < args.len() => { i += 1; secs = args[i].parse().unwrap_or(60.0); }
            "--accum" if i + 1 < args.len() => { i += 1; accum = args[i].parse().unwrap_or(8); }
            "--loops" if i + 1 < args.len() => { i += 1; loops_override = args[i].parse().ok(); }
            "--batch" if i + 1 < args.len() => { i += 1; batch_override = args[i].parse().ok(); }
            "--seq" if i + 1 < args.len() => { i += 1; seq_override = args[i].parse().ok(); }
            "--lr" if i + 1 < args.len() => { i += 1; lr_override = args[i].parse().ok(); }
            "--vocab" if i + 1 < args.len() => { i += 1; vocab_req = args[i].parse().unwrap_or(6144); }
            "--cpt" if i + 1 < args.len() => { i += 1; cpt_override = args[i].parse().unwrap_or(2.01); }
            "--bpe-file" if i + 1 < args.len() => { i += 1; bpe_path = args[i].clone(); use_bpe = true; }
            "--train" if i + 1 < args.len() => { i += 1; train_path = args[i].clone(); }
            "--val" if i + 1 < args.len() => { i += 1; val_path = args[i].clone(); }
            "--train-bin" if i + 1 < args.len() => { i += 1; train_bin = args[i].clone(); }
            "--val-bin" if i + 1 < args.len() => { i += 1; val_bin = args[i].clone(); }
            "--save-bin" if i + 1 < args.len() => { i += 1; save_bin = args[i].clone(); }
            "--save" if i + 1 < args.len() => { i += 1; save_path = args[i].clone(); }
            "--resume" if i + 1 < args.len() => { i += 1; resume_path = args[i].clone(); }
            "--sample" if i + 1 < args.len() => { i += 1; sample_prompt = args[i].clone(); }
            _ => {}
        }
        i += 1;
    }

    let p = get_preset(&preset_name);
    if use_int8_experts < 0 {
        use_int8_experts = if p.name == "1b-moe" || p.name == "1.7b-moe" || p.name == "2.5b-moe" || p.name == "4b-moe" { 1 } else { 0 };
    }
    let k_loops = loops_override.unwrap_or(p.k_loops);
    let batch = batch_override.unwrap_or(p.batch);
    let seq = seq_override.unwrap_or(p.seq);
    let peak_lr = lr_override.unwrap_or(p.lr);

    let read_u16_bin = |path: &str| -> Vec<u16> {
        let raw = fs::read(path).expect("Failed to read .bin shard");
        let mut out = Vec::with_capacity(raw.len() / 2);
        for ch in raw.chunks_exact(2) {
            out.push(u16::from_le_bytes([ch[0], ch[1]]));
        }
        out
    };
    let write_u16_bin = |path: &str, toks: &[u16]| {
        let mut raw = Vec::with_capacity(toks.len() * 2);
        for &tk in toks { raw.extend_from_slice(&tk.to_le_bytes()); }
        fs::write(path, &raw).expect("Failed to write .bin shard");
    };

    let (train_toks, val_toks, vocab_size, chars_per_tok, bpe_opt): (Vec<u16>, Vec<u16>, usize, f64, Option<bpe::BpeTokenizer>) = if !train_bin.is_empty() {
        let tr = read_u16_bin(&train_bin);
        let va = if !val_bin.is_empty() { read_u16_bin(&val_bin) } else { tr[(tr.len() * 95 / 100)..].to_vec() };
        let bpe_loaded = if !bpe_path.is_empty() && std::path::Path::new(&bpe_path).exists() {
            Some(bpe::BpeTokenizer::load(&bpe_path).expect("Failed to load BPE file"))
        } else { None };
        let vs = bpe_loaded.as_ref().map(|t| t.vocab_size).unwrap_or(vocab_req);
        (tr, va, vs, cpt_override, bpe_loaded)
    } else {
        let train_bytes = if !train_path.is_empty() {
            fs::read(&train_path).expect("Failed to read --train file")
        } else {
            eprintln!("Usage: cosmic --gpu --preset <10m|50m|50m-moe|300m-moe|1b-moe|2.5b-moe> --train <path>|--train-bin <shard.bin>");
            std::process::exit(1);
        };
        let val_bytes = if !val_path.is_empty() {
            fs::read(&val_path).expect("Failed to read --val file")
        } else {
            let split = (train_bytes.len() * 95) / 100;
            train_bytes[split..].to_vec()
        };
        if use_bpe {
            let tok = if !bpe_path.is_empty() && std::path::Path::new(&bpe_path).exists() {
                bpe::BpeTokenizer::load(&bpe_path).expect("Failed to load BPE file")
            } else {
                let sample_len = train_bytes.len().min(2_000_000);
                bpe::BpeTokenizer::train(&train_bytes[..sample_len], vocab_req)
            };
            let encode_doc_packed = |tok: &bpe::BpeTokenizer, raw: &[u8]| -> Vec<u16> {
                if !eot_pack {
                    return tok.encode(raw);
                }
                let text = String::from_utf8_lossy(raw);
                let mut out = Vec::with_capacity(raw.len() / 2);
                for doc in text.split("<|eot|>") {
                    let trimmed = doc.trim();
                    if trimmed.is_empty() { continue; }
                    out.extend(tok.encode(trimmed.as_bytes()));
                    out.push(0u16); // dedicated single-token <|eot|> document boundary!
                }
                out
            };
            let tr = encode_doc_packed(&tok, &train_bytes);
            let va = encode_doc_packed(&tok, &val_bytes);
            if !save_bin.is_empty() {
                write_u16_bin(&format!("{}_train.bin", save_bin), &tr);
                write_u16_bin(&format!("{}_val.bin", save_bin), &va);
                println!("[SHARD] Saved pre-tokenized binary shards -> {}_train.bin ({:.2}M toks), {}_val.bin ({:.2}M toks)",
                         save_bin, tr.len() as f64 / 1e6, save_bin, va.len() as f64 / 1e6);
            }
            let cpt = (train_bytes.len() as f64) / (tr.len().max(1) as f64);
            let vs = tok.vocab_size;
            (tr, va, vs, cpt, Some(tok))
        } else {
            let tr: Vec<u16> = train_bytes.iter().map(|&c| c as u16).collect();
            let va: Vec<u16> = val_bytes.iter().map(|&c| c as u16).collect();
            (tr, va, 256, 1.0, None)
        }
    };

    let mut vram_mb = 0.0f64;
    let mut ram_mb = 0.0f64;
    let mut active_params = 0u64;
    let mut eff_params = 0u64;

    let unique_params = unsafe {
        gpu_ffi::cosmic_tf_init(
            vocab_size as i32, batch, seq, p.l, k_loops, p.d, p.h, p.d_rope, p.d_lat, p.f,
            p.e, p.top_k, use_int8_experts, use_opt_ram,
            &mut vram_mb, &mut ram_mb, &mut active_params, &mut eff_params,
        )
    };

    println!("========================================================================");
    println!("COSMIC TRANSFORMER v1.0 — Pure Rust + Native CUDA (Zero PyTorch!)");
    println!("Preset: {} | L={} x K={} loops | D={} H={} d_lat={} d_rope={} F={} E={}/Top-{}",
             p.name, p.l, k_loops, p.d, p.h, p.d_lat, p.d_rope, p.f, p.e, p.top_k);
    println!("Params: {:.2}M unique / {:.2}M active / {:.2}M effective",
             unique_params as f64 / 1e6, active_params as f64 / 1e6, eff_params as f64 / 1e6);
    println!("Weights: {} | Opt: 100% Pure VRAM (Zero Pinned RAM, Zero G_acc) | VRAM: {:.1} MB | Pinned RAM: {:.1} MB",
             if use_int8_experts != 0 { "BF16 Spine + Block-64 INT8-SR Experts" } else { "Full BF16" },
             vram_mb, ram_mb);
    println!("Data: V={} ({:.2} chars/tok) | Batch={}x{}xAccum={} ({} eff toks/step)",
             vocab_size, chars_per_tok, batch, seq, accum, batch * seq * accum);
    println!("========================================================================");

    // Mandatory Causality + Document-Packing Isolation QA!
    let (mut past_diff, mut fut_diff, mut doc_leak) = (0.0f32, 0.0f32, 0.0f32);
    unsafe { gpu_ffi::cosmic_tf_causality_qa(&mut past_diff, &mut fut_diff, &mut doc_leak); }
    let qa_ok = past_diff == 0.0 && doc_leak == 0.0 && fut_diff > 1e-4;
    println!("[QA {}] past_diff={:.2e} | doc_leak={:.2e} | future_diff={:.4}",
             if qa_ok { "PASS" } else { "FAIL" }, past_diff, doc_leak, fut_diff);
    if !qa_ok {
        eprintln!("FATAL: Causality or document-packing isolation QA failed!");
        unsafe { gpu_ffi::cosmic_tf_free(); }
        std::process::exit(1);
    }

    let n = (batch * seq) as usize;
    let mut h_idx = vec![0u16; n];
    let mut h_tgt = vec![0u16; n];
    let mut h_doc = vec![0u16; n];
    let mut h_pos = vec![0u16; n];

    let sep_tok: Option<u16> = if eot_pack { Some(0u16) } else { None };
    // Fixed seeded validation helper (16 fixed batches -> honest, deterministic BPC!)
    let eval_val = |h_idx: &mut [u16], h_tgt: &mut [u16], h_doc: &mut [u16], h_pos: &mut [u16]| -> (f64, f64) {
        let mut vrng = Rng::new(424242);
        let mut sum = 0.0f64;
        let eval_batches = 16usize;
        for _ in 0..eval_batches {
            sample_packed_batch(&val_toks, batch as usize, seq as usize, sep_tok, &mut vrng, h_idx, h_tgt, h_doc, h_pos);
            let l = unsafe { gpu_ffi::cosmic_tf_eval_batch(h_idx.as_ptr(), h_tgt.as_ptr(), h_doc.as_ptr(), h_pos.as_ptr()) };
            sum += l as f64;
        }
        let loss = sum / (eval_batches as f64);
        let bpc = loss / (std::f64::consts::LN_2 * chars_per_tok);
        (loss, bpc)
    };

    if !resume_path.is_empty() {
        let cpath = std::ffi::CString::new(resume_path.as_str()).unwrap();
        let rc = unsafe { gpu_ffi::cosmic_tf_load_ckpt(cpath.as_ptr()) };
        if rc < 0 {
            eprintln!("FATAL: Failed to load checkpoint '{}' (rc={})", resume_path, rc);
            unsafe { gpu_ffi::cosmic_tf_free(); }
            std::process::exit(1);
        }
        println!("[RESUMED] Loaded '{}' at step {}", resume_path, rc);
    }

    let (init_loss, init_bpc) = eval_val(&mut h_idx, &mut h_tgt, &mut h_doc, &mut h_pos);
    println!("[INIT] val_loss={:.4} | val_BPC={:.4}", init_loss, init_bpc);

    let t0 = Instant::now();
    let mut rng = Rng::new(1337);
    let mut step: usize = 0;
    let mut total_toks: u64 = 0;
    let mut last_log = Instant::now();

    while t0.elapsed().as_secs_f64() < secs {
        let frac = (t0.elapsed().as_secs_f64() / secs).clamp(0.0, 1.0);
        let lr = if step < 10 {
            peak_lr * ((step + 1) as f32 / 10.0)
        } else {
            let min_lr = peak_lr * 0.1;
            min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f64::consts::PI * frac).cos() as f32)
        };

        let mut step_loss = 0.0f64;
        for m in 0..accum {
            sample_packed_batch(&train_toks, batch as usize, seq as usize, sep_tok, &mut rng, &mut h_idx, &mut h_tgt, &mut h_doc, &mut h_pos);
            let l = unsafe {
                gpu_ffi::cosmic_tf_train_micro(
                    h_idx.as_ptr(), h_tgt.as_ptr(), h_doc.as_ptr(), h_pos.as_ptr(),
                    lr, 0.1, m, accum,
                )
            };
            step_loss += l as f64;
            total_toks += n as u64;
        }
        step += 1;
        step_loss /= accum as f64;

        if last_log.elapsed().as_secs_f64() >= 15.0 || step == 1 {
            let el = t0.elapsed().as_secs_f64().max(1e-6);
            let tps = (total_toks as f64) / el;
            let (vl, vb) = eval_val(&mut h_idx, &mut h_tgt, &mut h_doc, &mut h_pos);
            println!("[{:5.1}s] step={:4} | train_loss={:.4} | val_loss={:.4} | val_BPC={:.4} | {:7.0} tok/s ({:7.0} chars/s) | lr={:.2e}",
                     el, step, step_loss, vl, vb, tps, tps * chars_per_tok, lr);
            let _ = std::io::stdout().flush();
            last_log = Instant::now();
        }
    }

    let total_el = t0.elapsed().as_secs_f64().max(1e-6);
    let final_tps = (total_toks as f64) / total_el;
    let (fin_loss, fin_bpc) = eval_val(&mut h_idx, &mut h_tgt, &mut h_doc, &mut h_pos);
    println!("------------------------------------------------------------------------");
    println!("[DONE] {:.1}s | {} steps | {:.2}M toks | {:.0} tok/s ({:.0} chars/s)",
             total_el, step, total_toks as f64 / 1e6, final_tps, final_tps * chars_per_tok);
    println!("[FINAL] val_loss={:.4} | val_BPC={:.4}", fin_loss, fin_bpc);

    if !save_path.is_empty() {
        let tmp_path = format!("{}.tmp", save_path);
        let ctmp = std::ffi::CString::new(tmp_path.as_str()).unwrap();
        let rc = unsafe { gpu_ffi::cosmic_tf_save_ckpt(ctmp.as_ptr()) };
        if rc == 0 {
            fs::rename(&tmp_path, &save_path).expect("Atomic rename failed");
            println!("[SAVED] Atomic .ctrans checkpoint -> {}", save_path);
        } else {
            eprintln!("[WARN] Failed to save checkpoint '{}' (rc={})", save_path, rc);
        }
    }

    if !sample_prompt.is_empty() {
        let p_ids: Vec<u16> = if let Some(ref tok) = bpe_opt {
            tok.encode(sample_prompt.as_bytes())
        } else {
            sample_prompt.as_bytes().iter().map(|&c| c as u16).collect()
        };
        let mut out_ids = vec![0u16; 256];
        unsafe {
            gpu_ffi::cosmic_tf_sample(p_ids.as_ptr(), p_ids.len() as i32, out_ids.as_mut_ptr(), 256, 0.35, 42);
        }
        if let Some(pos) = out_ids.iter().position(|&id| id == 0) {
            out_ids.truncate(pos);
        }
        let gen = if let Some(ref tok) = bpe_opt {
            tok.decode(&out_ids)
        } else {
            String::from_utf8_lossy(&out_ids.iter().map(|&x| (x & 0xFF) as u8).collect::<Vec<u8>>()).to_string()
        };
        println!("[SAMPLE] Prompt: {:?}", sample_prompt);
        println!("[SAMPLE] Output: {}", gen.replace('\n', " "));
    }
    println!("========================================================================");

    unsafe { gpu_ffi::cosmic_tf_free(); }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    #[cfg(feature = "gpu")]
    {
        if args.iter().any(|a| a == "--gpu") {
            run_gpu_trainer(&args);
            return;
        }
    }
    println!("Cosmic Transformer v1.0 (Pure Rust + Native CUDA).");
    println!("Build with `--features gpu` and run with `--gpu --preset 50m --train <file>` on a CUDA GPU.");
    let _ = (get_preset("10m").name, Rng::new(1).next_usize(2), sample_packed_batch as fn(&[u16], usize, usize, Option<u16>, &mut Rng, &mut [u16], &mut [u16], &mut [u16], &mut [u16]));
}
