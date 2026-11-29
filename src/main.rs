//! Cosmic v0.5 — Pure-Rust, Zero-PyTorch, Zero-Attention Streaming Architecture.
//! Supports 16-core CPU + Ultra-Low-VRAM Rust/CUDA GPU (10M -> 300M -> 1.0B on 8 GB!)
//! with Pure-Rust 2048-vocab BPE tokenizer & native `.ccosmic` checkpoint save/resume!

mod bpe;
mod core;
#[cfg(feature = "gpu")]
mod gpu_ffi;
mod grid_context;
mod knowledge;
mod scoped_attention;
mod tokens;
mod wipe;

use std::env;
use std::ffi::CString;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::bpe::BpeTokenizer;
use crate::core::{CosmicConfig, CosmicModel, Rng};
use crate::tokens::NumericVocab;

fn wsd_lr(frac: f32, max_lr: f32, min_lr: f32) -> f32 {
    if frac < 0.05 {
        max_lr * (frac / 0.05)
    } else if frac < 0.70 {
        max_lr
    } else {
        let p = (frac - 0.70) / 0.30;
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
    }
}

#[cfg(feature = "gpu")]
fn run_gpu_mode(
    train_ids: &[u16],
    val_ids: &[u16],
    vocab_size: usize,
    chars_per_tok: f64,
    bpe: Option<&BpeTokenizer>,
    char_vocab: Option<&NumericVocab>,
    budget_sec: f64,
    preset: &str,
    save_path: &str,
    resume_path: &str,
) {
    // Full 17-rung Cosmic Scaling Ladder: 1M -> 1B (all Tensor-Core-aligned multiples of 64!)
    let (l, d, f, kn_d, b, t, max_lr, min_lr) = match preset {
        "1m"   => ( 4usize,  128usize,  448usize,  64usize, 32usize, 1024usize, 3.0e-3f32, 1.0e-4f32),
        "5m"   => ( 5usize,  256usize,  960usize,  64usize, 24usize, 1024usize, 2.2e-3f32, 8.0e-5f32),
        "10m"  => ( 5usize,  384usize, 1408usize,  96usize, 16usize, 1024usize, 1.8e-3f32, 6.0e-5f32),
        "15m"  => ( 6usize,  448usize, 1344usize,  96usize, 16usize, 1024usize, 1.5e-3f32, 5.0e-5f32),
        "25m"  => ( 8usize,  512usize, 1472usize,  96usize, 16usize,  512usize, 1.2e-3f32, 5.0e-5f32),
        "50m"  => (10usize,  640usize, 1920usize, 128usize, 16usize,  512usize, 1.0e-3f32, 4.0e-5f32),
        "75m"  => (12usize,  768usize, 1920usize, 128usize, 12usize,  512usize, 9.0e-4f32, 4.0e-5f32),
        "100m" => (12usize,  896usize, 2176usize, 128usize, 12usize,  512usize, 8.5e-4f32, 3.5e-5f32),
        "200m" => (16usize, 1024usize, 2944usize, 128usize,  8usize,  512usize, 8.0e-4f32, 3.0e-5f32),
        "300m" => (16usize, 1280usize, 3584usize, 128usize,  8usize,  512usize, 8.0e-4f32, 3.0e-5f32),
        "400m" => (18usize, 1408usize, 3712usize, 128usize,  6usize,  512usize, 7.0e-4f32, 2.5e-5f32),
        "500m" => (18usize, 1536usize, 4352usize, 128usize,  6usize,  512usize, 6.0e-4f32, 2.5e-5f32),
        "600m" => (20usize, 1664usize, 4224usize, 128usize,  6usize,  512usize, 5.5e-4f32, 2.0e-5f32),
        "700m" => (20usize, 1792usize, 4608usize, 128usize,  4usize,  512usize, 5.0e-4f32, 2.0e-5f32),
        "800m" => (22usize, 1792usize, 4992usize, 128usize,  4usize,  512usize, 4.5e-4f32, 2.0e-5f32),
        "900m" => (22usize, 1920usize, 5120usize, 128usize,  4usize,  512usize, 4.2e-4f32, 2.0e-5f32),
        "1b"   => (22usize, 2048usize, 5376usize, 128usize,  4usize,  512usize, 4.0e-4f32, 2.0e-5f32),
        other  => panic!(
            "Unknown --preset '{}'. Valid presets: 1m, 5m, 10m, 15m, 25m, 50m, 75m, 100m, 200m, 300m, 400m, 500m, 600m, 700m, 800m, 900m, 1b",
            other
        ),
    };
    let n = b * t;
    let tok_mode = if bpe.is_some() { format!("BPE-{} ({:.2} chars/tok)", vocab_size, chars_per_tok) } else { format!("RawChar-{}", vocab_size) };

    println!("=============================================================================");
    println!("COSMIC v0.5 [{}] — THROUGHPUT MONSTER Rust + CUDA (ZERO PyTorch!)", preset.to_uppercase());
    println!("  Tokenizer: {} | BF16-SR + V-Opt v3 (INT8) + 1-Layer Ckpt", tok_mode);
    println!("  Shape: L={} | D={} | F={} | KN_D={} | Batch={}x{} ({} toks/step)", l, d, f, kn_d, b, t, n);
    println!("=============================================================================");

    let mut vram_mb = 0.0f64;
    let mut opt_mb = 0.0f64;
    let n_params = unsafe {
        gpu_ffi::cosmic_gpu_init(
            vocab_size as i32, b as i32, t as i32,
            l as i32, d as i32, f as i32, kn_d as i32,
            &mut vram_mb, &mut opt_mb,
        )
    };
    let opt_bpp = (opt_mb * 1024.0 * 1024.0) / (n_params as f64);
    println!(
        "Exact Params: {} ({:.2}M) | V-Optimizer v3: {:.2} MB ({:.2} B/param!) | Total GPU VRAM: {:.1} MB ({:.2} GB)",
        n_params, n_params as f64 / 1e6, opt_mb, opt_bpp, vram_mb, vram_mb / 1024.0
    );

    if !resume_path.is_empty() {
        let cpath = CString::new(resume_path).expect("Invalid resume path");
        let loaded_step = unsafe { gpu_ffi::cosmic_gpu_load_ckpt(cpath.as_ptr()) };
        assert!(loaded_step >= 0, "Failed to resume checkpoint {} (code {})", resume_path, loaded_step);
        println!("  [RESUMED] Loaded checkpoint {} @ step={}", resume_path, loaded_step);
    }

    println!("\n=== 1. Strict Causality QA (Rust -> CUDA FFI) ===");
    let mut past_diff = 0.0f32;
    let mut fut_diff = 0.0f32;
    unsafe { gpu_ffi::cosmic_gpu_causality_qa(&mut past_diff, &mut fut_diff); }
    let qa_ok = past_diff == 0.0 && fut_diff > 1e-4;
    println!(
        "  [{}] Cosmic v0.5 [{}] GPU: past_diff={:.2e}, future_diff={:.4}",
        if qa_ok { "QA PASS" } else { "QA FAIL" }, preset, past_diff, fut_diff
    );
    assert!(qa_ok, "Strict causality QA FAILED!");

    println!("\n=== 2. {:.0}s Live Training Sprint [{}] ===", budget_sec, preset.to_uppercase());
    let mut rng = Rng::new(2026);
    let max_tr = train_ids.len().saturating_sub(t + 2).max(1);
    let max_va = val_ids.len().saturating_sub(t + 2).max(1);

    let mut h_idx = vec![0u16; n];
    let mut h_tgt = vec![0u16; n];

    let eval_gpu = |batches: usize, idx_buf: &mut [u16], tgt_buf: &mut [u16]| -> f32 {
        let mut vrng = Rng::new(999);
        let mut sum = 0.0f32;
        for _ in 0..batches {
            for bi in 0..b {
                let s = vrng.usize_range(max_va);
                idx_buf[bi * t..(bi + 1) * t].copy_from_slice(&val_ids[s..s + t]);
                tgt_buf[bi * t..(bi + 1) * t].copy_from_slice(&val_ids[s + 1..s + t + 1]);
            }
            sum += unsafe { gpu_ffi::cosmic_gpu_eval_batch(idx_buf.as_ptr(), tgt_buf.as_ptr()) };
        }
        sum / (batches as f32)
    };

    let init_bpt = eval_gpu(2, &mut h_idx, &mut h_tgt);
    println!(
        "  [t=0.00m] initial val_BPT = {:.4} | equiv val_BPC = {:.4}",
        init_bpt, init_bpt as f64 / chars_per_tok
    );

    let t0 = Instant::now();
    let mut step = 0usize;
    let mut total_toks = 0u64;
    let mut total_recalls = 0u64;
    let mut total_wipes = 0u64;
    let log_every = if budget_sec <= 60.0 { 15.0 } else { 30.0 };
    let mut next_log = log_every;

    while t0.elapsed().as_secs_f64() < budget_sec {
        let elapsed = t0.elapsed().as_secs_f64();
        let lr = wsd_lr((elapsed / budget_sec).min(1.0) as f32, max_lr, min_lr);

        for bi in 0..b {
            let s = rng.usize_range(max_tr);
            h_idx[bi * t..(bi + 1) * t].copy_from_slice(&train_ids[s..s + t]);
            h_tgt[bi * t..(bi + 1) * t].copy_from_slice(&train_ids[s + 1..s + t + 1]);
        }

        let mut rec = 0i32;
        let mut wip = 0i32;
        let tr_bpt = unsafe {
            gpu_ffi::cosmic_gpu_train_step(h_idx.as_ptr(), h_tgt.as_ptr(), lr, 0.02, &mut rec, &mut wip)
        };
        step += 1;
        total_toks += n as u64;
        total_recalls += rec as u64;
        total_wipes += wip as u64;

        let el = t0.elapsed().as_secs_f64();
        if el >= next_log {
            let tps = (total_toks as f64) / el;
            let cps = tps * chars_per_tok;
            let eval_b = if preset == "10m" { 8 } else { 3 };
            let vbpt = eval_gpu(eval_b, &mut h_idx, &mut h_tgt);
            println!(
                "  [Cosmic v0.5 {}] t={:4.2}m | step={:4} | {:6.0} tok/s ({:7.0} chars/s!) | tr_BPC={:.4} | val_BPC={:.4} | recalls={}K | WIPEs={}",
                preset, el / 60.0, step, tps, cps, tr_bpt as f64 / chars_per_tok, vbpt as f64 / chars_per_tok, total_recalls / 1_000, total_wipes
            );
            next_log += log_every;
        }
    }

    let total_sec = t0.elapsed().as_secs_f64();
    let final_eval_b = if preset == "10m" { 24 } else { 6 };
    let final_bpt = eval_gpu(final_eval_b, &mut h_idx, &mut h_tgt);
    let final_bpc = final_bpt as f64 / chars_per_tok;
    let avg_tps = (total_toks as f64) / total_sec;
    let avg_cps = avg_tps * chars_per_tok;
    println!(
        "\n>>> [Cosmic v0.5 {}] DONE @ {:.2}m | {} steps | {:.2}M toks ({:.0} tok/s = {:.0} chars/s!) | FINAL val_BPC = {:.4} | VRAM = {:.1} MB ({:.2} GB)",
        preset.to_uppercase(), total_sec / 60.0, step, total_toks as f64 / 1e6, avg_tps, avg_cps, final_bpc, vram_mb, vram_mb / 1024.0
    );

    if !save_path.is_empty() {
        let cpath = CString::new(save_path).expect("Invalid save path");
        let rc = unsafe { gpu_ffi::cosmic_gpu_save_ckpt(cpath.as_ptr()) };
        assert!(rc == 0, "Failed to save checkpoint {} (code {})", save_path, rc);
        let sz_mb = fs::metadata(save_path).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
        println!("  [SAVED] Native checkpoint {} ({:.1} MB, weights + V-Opt v3 state!)", save_path, sz_mb);
    }

    if budget_sec >= 25.0 {
        println!("\n=== 3. Cosmic v0.5 [{}] Live Unseen Completions ===", preset.to_uppercase());
        let is_chat = if let Some(bpe_tok) = bpe {
            bpe_tok.decode(&train_ids[..train_ids.len().min(500)]).contains("User:")
        } else {
            false
        };
        let prompts: Vec<&str> = if is_chat {
            vec![
                "User: Maya has 14 apples. Liam gives Maya 9 more apples at the park. How many apples does Maya have now?\nAssistant: <think>\n",
                "User: Noah is taller than Kate, and Kate is taller than Sam. Who is the tallest?\nAssistant: <think>\n",
                "User: Why is the sky blue during the day?\nAssistant: <think>\n",
                "User: Hello! How are you today?\nAssistant: <think>\n",
            ]
        } else {
            vec![
                "Photosynthesis is the biological process by which green plants ",
                "In computer science, an operating system manages hardware resources by ",
                "The history of ancient civilizations shows that rivers were important because ",
            ]
        };
        for (i, pr) in prompts.iter().enumerate() {
            let p_ids = if let Some(bpe_tok) = bpe {
                bpe_tok.encode(pr.as_bytes())
            } else {
                char_vocab.unwrap().encode(pr)
            };
            let max_new = if bpe.is_some() { 96usize } else { 240usize };
            let mut out_buf = vec![0u16; p_ids.len() + max_new + 4];
            unsafe {
                gpu_ffi::cosmic_gpu_sample(p_ids.as_ptr(), p_ids.len() as i32, out_buf.as_mut_ptr(), max_new as i32, 0.55, 100 + i as u64);
            }
            let txt = if let Some(bpe_tok) = bpe {
                bpe_tok.decode(&out_buf[..p_ids.len() + max_new])
            } else {
                out_buf[1..p_ids.len() + max_new].iter().map(|&id| char_vocab.unwrap().format_token(id)).collect()
            };
            println!("\n[Sample {}]\n{}", i + 1, txt);
        }
    }
    unsafe { gpu_ffi::cosmic_gpu_free(); }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let gpu_flag = args.iter().any(|a| a == "--gpu");
    let bpe_flag = args.iter().any(|a| a == "--bpe");
    let mut preset = "10m".to_string();
    let mut save_path = String::new();
    let mut resume_path = String::new();
    let mut pos: Vec<&str> = Vec::new();
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--gpu" || args[i] == "--bpe" {
            i += 1;
        } else if args[i] == "--preset" && i + 1 < args.len() {
            preset = args[i + 1].to_lowercase();
            i += 2;
        } else if args[i] == "--save" && i + 1 < args.len() {
            save_path = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--resume" && i + 1 < args.len() {
            resume_path = args[i + 1].clone();
            i += 2;
        } else {
            pos.push(args[i].as_str());
            i += 1;
        }
    }

    let train_path = pos.first().copied().unwrap_or("../AGENTS.md");
    let val_path = pos.get(1).copied().unwrap_or("");
    let budget_sec: f64 = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(180.0);
    let batch_size: usize = pos.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);
    let seg_len: usize = pos.get(4).and_then(|s| s.parse().ok()).unwrap_or(256);

    let train_text = fs::read_to_string(train_path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {}", train_path, e));
    let val_text_opt = if !val_path.is_empty() {
        Some(fs::read_to_string(val_path).unwrap_or_else(|e| panic!("Failed to read {}: {}", val_path, e)))
    } else {
        None
    };

    if bpe_flag {
        let bpe_cache = "cosmic_bpe_2048.cbpe";
        let t_bpe = Instant::now();
        let bpe_tok = if Path::new(bpe_cache).exists() {
            BpeTokenizer::load(bpe_cache).expect("Failed to load cached BPE")
        } else {
            let tok = BpeTokenizer::train(train_text.as_bytes(), 2048);
            let _ = tok.save(bpe_cache);
            tok
        };
        let (train_ids, val_ids) = if let Some(ref vt) = val_text_opt {
            (bpe_tok.encode(train_text.as_bytes()), bpe_tok.encode(vt.as_bytes()))
        } else {
            let all = bpe_tok.encode(train_text.as_bytes());
            let split = (all.len() * 9) / 10;
            (all[..split].to_vec(), all[split..].to_vec())
        };
        let chars_per_tok = (train_text.len() as f64) / (train_ids.len().max(1) as f64);
        println!(
            "BPE Corpus: {} | train={:.2}M toks ({:.2} chars/tok) | val={:.2}M toks | vocab={} | prep={:.2}s",
            train_path, train_ids.len() as f64 / 1e6, chars_per_tok, val_ids.len() as f64 / 1e6, bpe_tok.vocab_size, t_bpe.elapsed().as_secs_f64()
        );
        #[cfg(feature = "gpu")]
        if gpu_flag {
            run_gpu_mode(&train_ids, &val_ids, bpe_tok.vocab_size, chars_per_tok, Some(&bpe_tok), None, budget_sec, &preset, &save_path, &resume_path);
            return;
        }
        panic!("--bpe requires --gpu --features gpu");
    }

    let vocab_sample = &train_text[..train_text.len().min(2_000_000)];
    let vocab = NumericVocab::from_text(vocab_sample);
    let (train_ids, val_ids) = if let Some(ref vt) = val_text_opt {
        (vocab.encode(&train_text), vocab.encode(vt))
    } else {
        let all = vocab.encode(&train_text);
        let split = (all.len() * 9) / 10;
        (all[..split].to_vec(), all[split..].to_vec())
    };

    println!(
        "Corpus: {} | train={:.2}M tokens | val={:.2}M tokens | vocab={} (0..7 @ meta-tokens)",
        train_path, train_ids.len() as f64 / 1e6, val_ids.len() as f64 / 1e6, vocab.vocab_size
    );

    #[cfg(feature = "gpu")]
    if gpu_flag {
        run_gpu_mode(&train_ids, &val_ids, vocab.vocab_size, 1.0, None, Some(&vocab), budget_sec, &preset, &save_path, &resume_path);
        return;
    }
    if gpu_flag {
        panic!("Rebuild with `--features gpu` to enable Rust + CUDA FFI mode!");
    }

    // Pure-Rust CPU mode (v0.2)
    let cfg = CosmicConfig { vocab_size: vocab.vocab_size, dim: 96, hidden: 384 };
    let mut model = CosmicModel::new(cfg, 1337);
    let (past_diff, fut_diff) = model.verify_strict_causality(64);
    assert!(past_diff == 0.0 && fut_diff > 1e-4, "Strict causality QA FAILED!");
    println!("[QA PASS] Cosmic CPU: past_diff={:.2e}, future_diff={:.4}", past_diff, fut_diff);

    let mut rng = Rng::new(2026);
    let max_start = train_ids.len().saturating_sub(seg_len + 2).max(1);
    let t0 = Instant::now();
    let mut step = 0usize;
    let mut total_tokens = 0usize;
    let mut next_log = 30.0f64;
    while t0.elapsed().as_secs_f64() < budget_sec {
        let lr = wsd_lr((t0.elapsed().as_secs_f64() / budget_sec).min(1.0) as f32, 3.5e-3, 1.5e-4);
        let starts: Vec<usize> = (0..batch_size).map(|_| rng.usize_range(max_start)).collect();
        let segs: Vec<&[u16]> = starts.iter().map(|&s| &train_ids[s..s + seg_len + 1]).collect();
        let (tr_bpc, _, _, _) = model.train_batch_parallel(&segs, lr, 0.01);
        step += 1;
        total_tokens += batch_size * seg_len;
        let el = t0.elapsed().as_secs_f64();
        if el >= next_log {
            let vbpc = model.eval_bpc_parallel(&val_ids, 16, seg_len);
            println!("  [Cosmic CPU] t={:4.2}m | step={:4} | {:.0} tok/s | tr={:.4} | val={:.4}", el/60.0, step, total_tokens as f64 / el, tr_bpc, vbpc);
            next_log += 30.0;
        }
    }
}
