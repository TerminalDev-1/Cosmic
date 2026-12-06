//! Cosmic v0.7 — Pure-Rust, Zero-PyTorch, Zero-Attention Streaming Architecture.
//! Active-Brain Sparse MoE + Cosmic Optimizer v4 (Zero-VRAM Grad Accum)
//! + Cosmic Compression + 6K–8K Pure-Rust BPE!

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
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use crate::bpe::BpeTokenizer;
use crate::core::{CosmicConfig, CosmicModel, Rng};
use crate::tokens::NumericVocab;

/// --decay-frac F: share of the run spent in the cosine decay at the end of the WSD schedule (default 0.30: warmup 5%,
/// flat until 70%, cosine to min_lr over the last 30%). A larger F leaves the peak LR sooner.
static DECAY_FRAC_BITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0x3E99_999A); // 0.30f32
/// --eval-running N: how many fixed val examples the running evals during --aligned training score (default 24).
static EVAL_RUNNING_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(24);

fn wsd_lr(frac: f32, max_lr: f32, min_lr: f32) -> f32 {
    let decay = f32::from_bits(DECAY_FRAC_BITS.load(std::sync::atomic::Ordering::Relaxed));
    let hold_end = (1.0 - decay).max(0.05);
    if frac < 0.05 {
        max_lr * (frac / 0.05)
    } else if frac < hold_end {
        max_lr
    } else {
        let p = ((frac - hold_end) / (1.0 - hold_end)).min(1.0);
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
    }
}

/// Attribute markers (`--attr-weight`): the corpus builder wraps attribute spans of an answer (hex colours, counts,
/// geometry / material names) in ATTR_OPEN ... ATTR_CLOSE. They are always stripped before tokenizing; with
/// --attr-weight on, every answer token overlapping a span gets bit 15 (ATTR_TOKEN_FLAG) on its id, which the CE
/// kernel reads as "scale this target's gradient". Ids stay < 8192, so the flag never collides with a real id.
const ATTR_OPEN: char = '\u{1}';
const ATTR_CLOSE: char = '\u{2}';
#[cfg(feature = "gpu")]
const ATTR_TOKEN_FLAG: u16 = 0x8000;
static ATTR_W_BITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn strip_attr_markers(s: &str) -> String {
    if s.contains(ATTR_OPEN) || s.contains(ATTR_CLOSE) { s.replace([ATTR_OPEN, ATTR_CLOSE], "") } else { s.to_string() }
}

/// Strips the markers of one answer and returns (clean text, byte spans of the marked attribute text).
#[cfg(feature = "gpu")]
fn attr_spans(s: &str) -> (String, Vec<(usize, usize)>) {
    let mut out = String::with_capacity(s.len());
    let mut spans = Vec::new();
    let mut open: Option<usize> = None;
    for ch in s.chars() {
        if ch == ATTR_OPEN { open = Some(out.len()); }
        else if ch == ATTR_CLOSE { if let Some(o) = open.take() { if out.len() > o { spans.push((o, out.len())); } } }
        else { out.push(ch); }
    }
    (out, spans)
}

#[cfg(feature = "gpu")]
fn parse_sft_examples(text: &str, bpe: &BpeTokenizer, max_seq: usize, mark: bool) -> Vec<(usize, Vec<u16>)> {
    let norm = text.replace("\r\n", "\n");
    let mut out = Vec::new();
    for raw in norm.split("\n\nUser: ") {
        let trimmed = raw.trim();
        if trimmed.is_empty() { continue; }
        let full_str = if trimmed.starts_with("User: ") {
            trimmed.to_string()
        } else {
            format!("User: {}", trimmed)
        };
        if let Some(pos) = full_str.find("\nAssistant: ") {
            let split_at = pos + "\nAssistant: ".len();
            let p_ids = bpe.encode(strip_attr_markers(&full_str[..split_at]).as_bytes());
            let (a_text, spans) = attr_spans(&full_str[split_at..]);
            let mut a_ids = bpe.encode(a_text.as_bytes());
            if mark && !spans.is_empty() {
                let (mut off, mut si) = (0usize, 0usize);
                for id in a_ids.iter_mut() {
                    let end = off + bpe.token_byte_len(*id);
                    while si < spans.len() && spans[si].1 <= off { si += 1; }
                    if si < spans.len() && spans[si].0 < end && off < spans[si].1 { *id |= ATTR_TOKEN_FLAG; }
                    off = end;
                }
            }
            if p_ids.len() >= 2 && a_ids.len() >= 2 && p_ids.len() + 4 < max_seq {
                let mut combined = Vec::with_capacity((p_ids.len() + a_ids.len()).min(max_seq + 1));
                combined.extend_from_slice(&p_ids);
                let rem = (max_seq + 1).saturating_sub(combined.len());
                combined.extend_from_slice(&a_ids[..a_ids.len().min(rem)]);
                out.push((p_ids.len(), combined));
            }
        }
    }
    out
}

#[cfg(feature = "gpu")]
fn fill_sft_slot(ex: &(usize, Vec<u16>), t: usize, idx_slot: &mut [u16], tgt_slot: &mut [u16]) {
    let (p_len, full) = ex;
    idx_slot.fill(0);
    tgt_slot.fill(0xFFFFu16);
    let max_pos = full.len().saturating_sub(1).min(t);
    for pos in 0..max_pos {
        idx_slot[pos] = full[pos] & !ATTR_TOKEN_FLAG;
        if pos + 1 >= *p_len {
            tgt_slot[pos] = full[pos + 1];
        }
    }
}

// --seq / --batch overrides (0 = use the preset). Same tokens per step with B*T held constant,
// e.g. --batch 2 --seq 1024 on the 4B lets whole Three.js modules fit in one aligned window.
// --temp for --infer (stored as f32 bits; 0 = default 0.25).
static TEMP_BITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
// Cosmic Inference Engine flags: --fast-infer (stateful decoder), --decode-check (equivalence gate on the first
// prompt), --rep-penalty X (repetition penalty over the last 64 tokens, fast decoder only).
static FAST_INFER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true); // --infer uses the Cosmic Inference Engine; --infer-slow = old full-context sampler
static DECODE_CHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static REP_BITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
const PROMPT_SEP: &str = "<<<COSMIC_PROMPT>>>";
static SEQ_OVERRIDE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static BATCH_OVERRIDE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
// --eval-examples N: how many val examples the initial / final / 4-bit evals score in --aligned mode
// (0 = the whole val set). Default 256. Running evals during training score a fixed 24-example subset.
static EVAL_EXAMPLES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(256);
// --slots M / --slot-dim S: Cosmic Attention (Cosmic V2) memory slots per layer. 0 = off (exact v0.7 model).
static SLOTS_M: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SLOTS_S: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(64);
// --pack: sequence packing in --aligned training (several examples per row, every carried state reset at each
// example start). Evals stay one example per row, so val numbers remain comparable with unpacked runs.
static PACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// --cq (alias --sq): Cosmic Quantization (4-bit learned-palette FFN/expert codes on the GPU, INT8 masters in pinned RAM). On by default.
static CQ: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// --sq-refit N: optimizer steps between palette re-fits (0 = only at start-up / load).
static NO_CQ: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// True when a checkpoint file stores FFN/expert weights in the Block-64 INT8 layout (CSM7 / CSK7 / CSV3).
fn ckpt_is_int8_layout(path: &str) -> bool {
    use std::io::Read;
    let mut m = [0u8; 4];
    match std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut m)) {
        Ok(()) => matches!(u32::from_le_bytes(m), 0x43534D37 | 0x43534B37 | 0x43535633),
        Err(_) => true, // let the loader report the missing file
    }
}
/// Default expert count (Top-2) of the big Sparse MoE presets, 0 for every other preset.
/// One (layer, expert) pair = 3 x 1536 x 1792 = 8.26M params; trunk ~0.17B.
fn big_moe_experts(preset: &str) -> usize {
    match preset { "1.5b" => 14, "2b" => 16, "3b" => 22, "4b" => 24, "5b" => 24, "6b" => 30, _ => 0 }
}
static CQ_REFIT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(100);

/// Fills one row with whole examples back to back (packing). `pending` keeps examples that did not fit, so they
/// open the next row: every drawn example is trained, none is dropped or truncated (except one longer than the
/// row, which is cut exactly as in unpacked mode). Returns the number of real (non-padding) positions.
#[cfg(feature = "gpu")]
fn fill_packed_row(
    sft: &[(usize, Vec<u16>)], rng: &mut Rng, pending: &mut std::collections::VecDeque<usize>, t: usize,
    idx: &mut [u16], tgt: &mut [u16], lpos: &mut [u16],
) -> usize {
    idx.fill(0);
    tgt.fill(0xFFFFu16);
    let mut off = 0usize;
    let mut misses = 0usize;
    let mut from_pending = pending.len();
    while off < t && misses < 8 {
        let e = if from_pending > 0 { from_pending -= 1; pending.pop_front().unwrap() } else { rng.usize_range(sft.len()) };
        let (p_len, full) = &sft[e];
        let occ = full.len().saturating_sub(1);
        if off > 0 && off + occ > t {
            pending.push_back(e);
            misses += 1;
            continue;
        }
        let take = occ.min(t - off);
        for pos in 0..take {
            idx[off + pos] = full[pos] & !ATTR_TOKEN_FLAG;
            lpos[off + pos] = pos as u16;
            if pos + 1 >= *p_len { tgt[off + pos] = full[pos + 1]; }
        }
        off += take;
    }
    for (k, p) in (off..t).enumerate() { lpos[p] = k as u16; } // padding tail: its own (masked) segment
    off
}

#[cfg(feature = "gpu")]
fn apply_slots() -> (usize, usize) {
    let m = SLOTS_M.load(std::sync::atomic::Ordering::Relaxed);
    let s = SLOTS_S.load(std::sync::atomic::Ordering::Relaxed);
    unsafe { gpu_ffi::cosmic_gpu_set_slots(m as i32, s as i32); }
    (m, s)
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn run_gpu_mode(
    train_ids: &[u16],
    val_ids: &[u16],
    sft_train: &[(usize, Vec<u16>)],
    sft_val: &[(usize, Vec<u16>)],
    vocab_size: usize,
    chars_per_tok: f64,
    bpe: Option<&BpeTokenizer>,
    char_vocab: Option<&NumericVocab>,
    budget_sec: f64,
    preset: &str,
    save_path: &str,
    resume_path: &str,
    accum_steps: usize,
    num_experts: usize,
    top_k: usize,
    export_cb_path: &str,
    cb_bits: i32,
    lr_override: Option<f32>,
    infer_only: bool,
    offset_sec: f64,
    save_at_mins: &[f64],
    save_prefix: &str,
    custom_prompt: &str,
    max_gen_tokens: usize,
    use_int8_w_flag: bool,
    use_pinned_opt_flag: bool,
    kn_legacy_flag: bool,
    kn_upgrade_flag: bool,
) {
    // Full 18-rung Cosmic Scaling Ladder: 1M -> 4B (all Tensor-Core-aligned multiples of 64!)
    let (l, d, f_base, kn_d, b_preset, t_preset, base_max_lr, base_min_lr) = match preset {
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
        // Big Sparse MoE ladder (2026-12-05): same D/F trunk as 4b, size set by L and the default expert count
        // (see big_moe_experts). They default to CQ + 4-bit momentum + INT8 masters in pinned RAM.
        "1.5b" => (12usize, 1536usize, 3584usize, 128usize,  4usize,  512usize, 6.0e-4f32, 2.0e-5f32),
        "2b"   => (14usize, 1536usize, 3584usize, 128usize,  4usize,  512usize, 6.0e-4f32, 2.0e-5f32),
        "3b"   => (16usize, 1536usize, 3584usize, 128usize,  4usize,  512usize, 6.0e-4f32, 2.0e-5f32),
        "4b"   => (20usize, 1536usize, 3584usize, 128usize,  4usize,  512usize, 6.0e-4f32, 2.0e-5f32),
        "5b"   => (24usize, 1536usize, 3584usize, 128usize,  4usize,  512usize, 6.0e-4f32, 2.0e-5f32),
        "6b"   => (24usize, 1536usize, 3584usize, 128usize,  4usize,  512usize, 6.0e-4f32, 2.0e-5f32),
        other  => panic!(
            "Unknown --preset '{}'. Valid presets: 1m, 5m, 10m, 15m, 25m, 50m, 75m, 100m, 200m, 300m, 400m, 500m, 600m, 700m, 800m, 900m, 1b, 1.5b, 2b, 3b, 4b, 5b, 6b",
            other
        ),
    };
    // Big presets (1.5b..6b) default to their expert count (Top-2) + Block-64 INT8 weights + Pinned-RAM Opt + CQ.
    let b = match BATCH_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) { 0 => b_preset, v => v };
    let t = match SEQ_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) { 0 => t_preset, v => v };
    let big = big_moe_experts(preset);
    let e = if big > 0 && num_experts <= 1 { big } else { num_experts.max(1) };
    let k = if e > 1 { top_k.clamp(1, e) } else { 1 };
    // Cosmic Quantization (CQ) is on by default for every preset: FFN / expert weights train as 4-bit learned-palette
    // codes on the GPU with INT8 masters in pinned RAM (needs the INT8 weight layout + pinned-RAM optimizer, so those
    // turn on with it). Off with --no-cq, or automatically when resuming a BF16-weight checkpoint (CSM6/CSK6/CSV2),
    // which cannot load into the INT8 layout. The big presets (2b..6b) also force 4-bit momentum: CQ masters + INT8
    // momentum overflow gpupc's 16 GB RAM from ~4B up.
    let resume_bf16 = !resume_path.is_empty() && !ckpt_is_int8_layout(resume_path);
    let cq_on = !NO_CQ.load(std::sync::atomic::Ordering::Relaxed) && !resume_bf16;
    if resume_bf16 && CQ.load(std::sync::atomic::Ordering::Relaxed) {
        panic!("--cq cannot resume {}: it is a BF16-weight checkpoint (CQ needs the INT8 layout: CSM7/CSK7/CSV3)", resume_path);
    }
    if resume_bf16 { println!("[CQ] off: {} is a BF16-weight checkpoint", resume_path); }
    if cq_on {
        if !CQ.load(std::sync::atomic::Ordering::Relaxed) {
            println!("[CQ] Cosmic Quantization on by default (--no-cq to turn off){}", if big > 0 { " + 4-bit momentum" } else { "" });
        }
        CQ.store(true, std::sync::atomic::Ordering::Relaxed);
        if big > 0 { unsafe { gpu_ffi::cosmic_gpu_set_m4(1); } }
    }
    let use_int8_w = use_int8_w_flag || big > 0 || cq_on;
    let use_pinned_opt = use_pinned_opt_flag || big > 0 || cq_on;
    // For Active-Brain Sparse MoE, each expert has F_exp = F_base / top_k (64-aligned)
    // so ACTIVE compute per token matches the base preset while TOTAL brain scales by ~E / top_k!
    let f = if e > 1 {
        ((f_base / k).max(128) + 63) & !63
    } else {
        f_base
    };
    // Auto-scale LR down for Sparse MoE (by 1 / sqrt(E / K)) so 8E/Top-2 ~1B runs smoothly at 4e-4 instead of 8e-4!
    let moe_lr_scale = if e > 1 { 1.0f32 / ((e as f32) / (k as f32)).sqrt() } else { 1.0f32 };
    let max_lr = lr_override.unwrap_or(base_max_lr * moe_lr_scale);
    let min_lr = (base_min_lr * moe_lr_scale).min(max_lr * 0.1);
    let accum = accum_steps.max(1);
    let n = b * t;
    let tok_mode = if bpe.is_some() { format!("BPE-{} ({:.2} chars/tok)", vocab_size, chars_per_tok) } else { format!("RawChar-{}", vocab_size) };
    let moe_tag = if e > 1 { format!("Sparse MoE {}E/Top-{}", e, k) } else { "Dense".to_string() };

    let cq_flag = CQ.load(std::sync::atomic::Ordering::Relaxed);
    let w_tag = if cq_flag { "Cosmic Quantization: 4-bit palette FFN/experts (0.53 B/p GPU) + INT8 masters in host RAM" }
        else if use_int8_w { "Block-64 INT8-SR Weights (1.03 B/p)" } else { "BF16-SR Weights (2.00 B/p)" };
    let opt_loc = if use_pinned_opt { "Pinned-RAM" } else { "GPU-VRAM" };
    println!("=============================================================================");
    println!("COSMIC v0.7 [{} | {}] — Pure Rust + Native CUDA (ZERO PyTorch!)", preset.to_uppercase(), moe_tag);
    println!("  Tokenizer: {} | {} | Cosmic Opt v4 ({}, Accum={}, LR={:.1e}->{:.1e})", tok_mode, w_tag, opt_loc, accum, max_lr, min_lr);
    println!("  Shape: L={} | D={} | F_exp={} | KN_D={} | Batch={}x{}x{} ({} eff toks/step)", l, d, f, kn_d, b, t, accum, n * accum);
    println!("=============================================================================");

    let mut vram_mb = 0.0f64;
    let mut opt_mb = 0.0f64;
    let mut active_params = 0u64;
    let (slots_m, slots_s) = apply_slots();
    if slots_m > 0 {
        println!("  Cosmic Attention: {} memory slots x {} per layer (read & written by content, zero token-to-token attention)", slots_m, slots_s);
    }
    unsafe { gpu_ffi::cosmic_gpu_set_sq(if cq_flag { 1 } else { 0 }, CQ_REFIT.load(std::sync::atomic::Ordering::Relaxed)); }
    let n_params = unsafe {
        gpu_ffi::cosmic_gpu_init(
            vocab_size as i32, b as i32, t as i32,
            l as i32, d as i32, f as i32, kn_d as i32,
            e as i32, k as i32,
            if use_int8_w { 1 } else { 0 },
            if use_pinned_opt { 1 } else { 0 },
            &mut vram_mb, &mut opt_mb, &mut active_params,
        )
    };
    let opt_bpp = (opt_mb * 1024.0 * 1024.0) / (n_params as f64);
    println!(
        "Total Params: {} ({:.2}M) | Active/Tok: {:.2}M | Cosmic Opt v4: {:.2} MB ({:.2} B/p) | VRAM: {:.1} MB ({:.2} GB)",
        n_params, n_params as f64 / 1e6, active_params as f64 / 1e6, opt_mb, opt_bpp, vram_mb, vram_mb / 1024.0
    );

    unsafe { gpu_ffi::cosmic_gpu_set_kn_legacy(if kn_legacy_flag { 1 } else { 0 }); }

    let mut resumed_step = 0usize;
    if !resume_path.is_empty() {
        let cpath = CString::new(resume_path).expect("Invalid resume path");
        let loaded_step = unsafe { gpu_ffi::cosmic_gpu_load_ckpt(cpath.as_ptr()) };
        assert!(loaded_step >= 0, "Failed to resume checkpoint {} (code {})", resume_path, loaded_step);
        resumed_step = loaded_step as usize;
        println!("  [RESUMED] Loaded checkpoint {} @ step={}", resume_path, loaded_step);
        // The checkpoint header says which knowledge.rs lookup it was trained with.
        if kn_legacy_flag {
            unsafe { gpu_ffi::cosmic_gpu_set_kn_legacy(1); }
        } else if kn_upgrade_flag {
            unsafe { gpu_ffi::cosmic_gpu_set_kn_legacy(0); }
        }
    }
    let kn_legacy_now = unsafe { gpu_ffi::cosmic_gpu_get_kn_legacy() } != 0;
    println!(
        "  knowledge.rs lookup: {}",
        if kn_legacy_now {
            "LEGACY (state at the previous occurrence; pre-fix checkpoints. Pass --kn-upgrade to switch)"
        } else {
            "INDUCTION (state right after the previous occurrence; fixed)"
        }
    );

    if infer_only {
        println!("\n=== Live Inference Mode [{} | {}] ===", preset.to_uppercase(), moe_tag);
        // --prompts-file: prompts separated by `<<<COSMIC_PROMPT>>>` lines; each sample is printed
        // between `<<<COSMIC_SAMPLE i>>>` / `<<<COSMIC_END>>>` markers so scripts can parse them.
        let batch_file = custom_prompt.contains(PROMPT_SEP);
        let prompts: Vec<String> = if batch_file {
            custom_prompt.split(PROMPT_SEP).map(|p| p.trim_start_matches(['\r', '\n']).to_string())
                .filter(|p| !p.trim().is_empty()).collect()
        } else if !custom_prompt.is_empty() {
            vec![custom_prompt.replace("\\n", "\n")]
        } else {
            vec![
                "User: Hey there, who are you?\nAssistant: ".to_string(),
                "User: Maya has 14 apples. Liam gives Maya 9 more apples at the park. How many apples does Maya have now?\nAssistant: <think>\n".to_string(),
                "User: Noah is taller than Kate, and Kate is taller than Sam. Who is the tallest?\nAssistant: <think>\n".to_string(),
                "User: Write a Python function to reverse a string.\nAssistant: <think>\n".to_string(),
                "User: Write a JavaScript function that returns the sum of all numbers in an array.\nAssistant: <think>\n".to_string(),
                "User: Write a complete Three.js ES module that renders a 3D cube in cyan with OrbitControls, soft shadows, and responsive window resizing.\nAssistant: <think>\n".to_string(),
                "User: My Three.js MeshStandardMaterial object renders completely black even though I set its color. Why?\nAssistant: <think>\n".to_string(),
            ]
        };
        for (i, pr) in prompts.iter().enumerate() {
            let p_ids = if let Some(bpe_tok) = bpe {
                bpe_tok.encode(pr.as_bytes())
            } else {
                char_vocab.unwrap().encode(pr)
            };
            // The sampler runs at most T-1 tokens of context. Sliding that window would drop the start of the
            // prompt (and the recurrent state restarts from the cut), so generation is capped to fit instead.
            if p_ids.len() + 1 >= t {
                eprintln!("  [WARN] prompt {} is {} tokens, longer than --seq {} allows: skipped (raise --seq)", i, p_ids.len(), t);
                if batch_file { println!("
<<<COSMIC_SAMPLE {}>>>
{}
<<<COSMIC_END>>>", i, pr); }
                continue;
            }
            let room = t - 1 - p_ids.len();
            let max_new = max_gen_tokens.max(16).min(room);
            if max_gen_tokens > room {
                eprintln!("  [WARN] prompt {}: --max-tokens {} capped to {} so the prompt stays in context (raise --seq to allow more)", i, max_gen_tokens, room);
            }
            // Generate in short chunks and stop as soon as `<|eot|>` appears (it is
            // multi-token under BPE, so the CUDA sampler can't detect it itself).
            const CHUNK: usize = 32;
            let ctx_max = t - 1; // sampler keeps at most T-1 prompt tokens
            let infer_temp = match TEMP_BITS.load(std::sync::atomic::Ordering::Relaxed) { 0 => 0.25f32, b => f32::from_bits(b) };
            let mut seq: Vec<u16> = p_ids.clone();
            let mut generated = 0usize;
            let mut chunk_idx = 0u64;
            if DECODE_CHECK.load(std::sync::atomic::Ordering::Relaxed) {
                let (mut md, mut ae, mut ml) = (0f32, 0i32, 0f32);
                unsafe { gpu_ffi::cosmic_gpu_dec_check(p_ids.as_ptr(), p_ids.len() as i32, &mut md, &mut ae, &mut ml); }
                println!("[DECODE CHECK] prompt {} ({} tokens): max |logit diff| = {:.3e} (largest logit {:.2}), argmax {} -> {}",
                    i, p_ids.len(), md, ml, if ae == 1 { "equal" } else { "DIFFERENT" }, if ae == 1 && md <= 0.05 * ml.max(1.0) { "PASS" } else { "FAIL" });
                continue;
            }
            if FAST_INFER.load(std::sync::atomic::Ordering::Relaxed) {
                // Stateful decoder: prefill once, then one O(1) step per generated token.
                let rep = match REP_BITS.load(std::sync::atomic::Ordering::Relaxed) { 0 => 1.0f32, b => f32::from_bits(b) };
                let t0 = std::time::Instant::now();
                let ok = unsafe { gpu_ffi::cosmic_gpu_dec_begin(p_ids.as_ptr(), p_ids.len() as i32, 200 + i as u64 * 1000) };
                let t_pre = t0.elapsed().as_secs_f32();
                if ok > 0 {
                    for _ in 0..max_new {
                        let from = seq.len().saturating_sub(64).max(p_ids.len()); // generated tokens only: the prompt's own words must stay allowed
                        let nxt = unsafe { gpu_ffi::cosmic_gpu_dec_next(infer_temp, rep, seq[from..].as_ptr(), (seq.len() - from) as i32) };
                        if nxt < 0 { break; }
                        seq.push(nxt as u16);
                        generated += 1;
                        if let Some(bpe_tok) = bpe {
                            let tail = &seq[seq.len().saturating_sub(12).max(p_ids.len())..];
                            if bpe_tok.decode(tail).contains("<|eot|>") { break; }
                        }
                    }
                }
                unsafe { gpu_ffi::cosmic_gpu_dec_end(); }
                let t_all = t0.elapsed().as_secs_f32();
                eprintln!("  [ENGINE] prompt {}: prefill {} tokens {:.2}s, generated {} tokens in {:.2}s ({:.1} tok/s)",
                    i, p_ids.len(), t_pre, generated, t_all - t_pre, generated as f32 / (t_all - t_pre).max(1e-3));
                generated = max_new; // skip the slow sampler below
            }
            while generated < max_new {
                let n = CHUNK.min(max_new - generated);
                debug_assert!(seq.len() <= ctx_max);
                let ctx = &seq[..];
                let mut out_buf = vec![0u16; ctx.len() + n + 4];
                unsafe {
                    gpu_ffi::cosmic_gpu_sample(ctx.as_ptr(), ctx.len() as i32, out_buf.as_mut_ptr(), n as i32, infer_temp, 200 + i as u64 * 1000 + chunk_idx);
                }
                seq.extend_from_slice(&out_buf[ctx.len()..ctx.len() + n]);
                generated += n;
                chunk_idx += 1;
                if let Some(bpe_tok) = bpe {
                    if bpe_tok.decode(&seq[p_ids.len()..]).contains("<|eot|>") { break; }
                }
            }
            let txt = if let Some(bpe_tok) = bpe {
                bpe_tok.decode(&seq)
            } else {
                seq[1..].iter().map(|&id| char_vocab.unwrap().format_token(id)).collect()
            };
            let clean_txt = if let Some(pos) = txt.find("<|eot|>") {
                &txt[..pos]
            } else {
                &txt
            };
            if batch_file {
                println!("\n<<<COSMIC_SAMPLE {}>>>\n{}\n<<<COSMIC_END>>>", i, clean_txt);
                let _ = std::io::stdout().flush();
            } else {
                println!("\n[Sample {}]\n{}", i + 1, clean_txt);
            }
        }
        unsafe { gpu_ffi::cosmic_gpu_free(); }
        return;
    }

    run_knowledge_selftest();

    println!("\n=== 1. Strict Causality QA (Rust -> CUDA FFI) ===");
    let mut past_diff = 0.0f32;
    let mut fut_diff = 0.0f32;
    unsafe { gpu_ffi::cosmic_gpu_causality_qa(&mut past_diff, &mut fut_diff); }
    // Dense models have fixed GEMM batch M=B*T (bit-exact 0.0); trained Sparse MoE has dynamic per-expert M_e
    // so cuBLAS tile selection can differ by ~1 ULP in FP32 (~1e-6) while future_diff is >1.0.
    let past_tol = if e > 1 { 1e-4f32 } else { 0.0f32 };
    let qa_ok = past_diff <= past_tol && fut_diff > 1e-4;
    println!(
        "  [{}] Cosmic v0.7 [{} | {}] GPU: past_diff={:.2e}, future_diff={:.4}",
        if qa_ok { "QA PASS" } else { "QA FAIL" }, preset, moe_tag, past_diff, fut_diff
    );
    let _ = std::io::stdout().flush();
    assert!(qa_ok, "Strict causality QA FAILED!");

    println!("\n=== 2. {:.0}s Live Training Sprint [{} | {}] (offset={:.1}m -> total={:.1}m) ===",
        budget_sec, preset.to_uppercase(), moe_tag, offset_sec / 60.0, (offset_sec + budget_sec) / 60.0);
    let mut rng = Rng::new(2026u64.wrapping_add((resumed_step as u64).wrapping_mul(1000003)));
    let max_tr = train_ids.len().saturating_sub(t + 2).max(1);
    let max_va = val_ids.len().saturating_sub(t + 2).max(1);

    let mut h_idx = vec![0u16; n];
    let mut h_tgt = vec![0u16; n];
    let mut h_lpos = vec![0u16; n];
    let pack = PACK.load(std::sync::atomic::Ordering::Relaxed);
    let mut pending: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let mut real_toks = 0u64; // non-padding positions trained on (aligned mode)

    let use_sft = !sft_train.is_empty();
    // Fixed evaluation order: one seeded permutation of the val set, so every eval (running, final, 4-bit,
    // and across checkpoints) scores the SAME examples, each at most once. An eval of `examples` scores the
    // first `examples` of that order (0 = all), rounded up to whole batches.
    let val_order: Vec<usize> = {
        let mut o: Vec<usize> = (0..sft_val.len()).collect();
        let mut prng = Rng::new(999);
        for i in (1..o.len()).rev() { o.swap(i, prng.usize_range(i + 1)); }
        o
    };
    let eval_gpu = |examples: usize, idx_buf: &mut [u16], tgt_buf: &mut [u16]| -> f32 {
        let mut vrng = Rng::new(999);
        let mut sum = 0.0f32;
        let pool = if use_sft && !sft_val.is_empty() { sft_val.len() } else { usize::MAX };
        let want = if examples == 0 { pool } else { examples.min(pool) };
        // Raw-text (non --aligned) evals score random windows: keep at least 8 batches so they stay stable.
        let batches = if pool == usize::MAX { ((want + b - 1) / b).max(8) } else { ((want + b - 1) / b).max(1) };
        for bt in 0..batches {
            for bi in 0..b {
                if use_sft && !sft_val.is_empty() {
                    let ex = &sft_val[val_order[(bt * b + bi) % val_order.len()]];
                    fill_sft_slot(ex, t, &mut idx_buf[bi * t..(bi + 1) * t], &mut tgt_buf[bi * t..(bi + 1) * t]);
                } else {
                    let s = vrng.usize_range(max_va);
                    idx_buf[bi * t..(bi + 1) * t].copy_from_slice(&val_ids[s..s + t]);
                    tgt_buf[bi * t..(bi + 1) * t].copy_from_slice(&val_ids[s + 1..s + t + 1]);
                }
            }
            sum += unsafe { gpu_ffi::cosmic_gpu_eval_batch(idx_buf.as_ptr(), tgt_buf.as_ptr()) };
        }
        sum / (batches as f32)
    };
    // CQ: share of (layer, token) top-k expert sets that match between the CQ experts and their INT8 masters,
    // over the first `examples` fixed eval examples (diagnostic; a sudden collapse would flag a bug).
    let route_agreement = |examples: usize, idx_buf: &mut [u16], tgt_buf: &mut [u16]| {
        if !cq_flag || e <= 1 { return; }
        let mut vrng = Rng::new(999);
        let pool = if use_sft && !sft_val.is_empty() { sft_val.len() } else { usize::MAX };
        let want = examples.min(pool);
        let batches = ((want + b - 1) / b).max(1);
        let (mut m_all, mut t_all) = (0i64, 0i64);
        for bt in 0..batches {
            for bi in 0..b {
                if use_sft && !sft_val.is_empty() {
                    let ex = &sft_val[val_order[(bt * b + bi) % val_order.len()]];
                    fill_sft_slot(ex, t, &mut idx_buf[bi * t..(bi + 1) * t], &mut tgt_buf[bi * t..(bi + 1) * t]);
                } else {
                    let s = vrng.usize_range(max_va);
                    idx_buf[bi * t..(bi + 1) * t].copy_from_slice(&val_ids[s..s + t]);
                    tgt_buf[bi * t..(bi + 1) * t].copy_from_slice(&val_ids[s + 1..s + t + 1]);
                }
            }
            let (mut m, mut tt) = (0i64, 0i64);
            unsafe { gpu_ffi::cosmic_gpu_sq_route_agreement(idx_buf.as_ptr(), tgt_buf.as_ptr(), &mut m, &mut tt); }
            m_all += m; t_all += tt;
        }
        let pct = 100.0 * m_all as f64 / (t_all.max(1) as f64);
        // Diagnostic only (the >= 99% gate was dropped 2026-12-05): CQ is judged on val BPC vs INT8 and benchmarks.
        println!("  [CQ] routing agreement vs INT8 masters (diagnostic): {:.2}% ({} / {} layer-token top-{} sets, {} batches)",
            pct, m_all, t_all, k, batches);
    };
    if use_sft {
        println!(
            "  [ALIGNED MODE] Example-aligned t=0 state reset + Answer-only loss ({} train / {} val examples)",
            sft_train.len(), sft_val.len()
        );
        if pack {
            println!("  [PACKING] several examples per training row, every state reset at each example start (evals stay one example per row)");
        }
    }

    let eval_full = EVAL_EXAMPLES.load(std::sync::atomic::Ordering::Relaxed);
    let eval_running = EVAL_RUNNING_N.load(std::sync::atomic::Ordering::Relaxed);
    if use_sft {
        let n_full = if eval_full == 0 { sft_val.len() } else { eval_full.min(sft_val.len()) };
        println!("  [EVAL] initial / final / 4-bit evals score {} fixed val examples; running evals score the first {} of them", n_full, eval_running.min(n_full));
        let decay = f32::from_bits(DECAY_FRAC_BITS.load(std::sync::atomic::Ordering::Relaxed));
        println!("  [LR] WSD: warmup 5%, peak until {:.0}%, cosine decay over the last {:.0}% of the run", (1.0 - decay).max(0.05) * 100.0, (1.0 - (1.0 - decay).max(0.05)) * 100.0);
    }
    let init_bpt = eval_gpu(eval_full, &mut h_idx, &mut h_tgt);
    println!(
        "  [t={:.2}m] initial val_BPT = {:.4} | equiv val_BPC = {:.4}",
        offset_sec / 60.0, init_bpt, init_bpt as f64 / chars_per_tok
    );
    route_agreement(64, &mut h_idx, &mut h_tgt);

    let t0 = Instant::now();
    let total_budget_sec = (offset_sec + budget_sec).max(1.0);
    let mut step = resumed_step;
    let mut total_toks = 0u64;
    let mut total_recalls = 0u64;
    let mut total_wipes = 0u64;
    let log_every = if budget_sec <= 60.0 { 15.0 } else { 30.0 };
    let mut next_log = log_every;
    let mut next_milestone_idx = 0usize;

    while t0.elapsed().as_secs_f64() < budget_sec {
        let elapsed = t0.elapsed().as_secs_f64();
        let total_el = offset_sec + elapsed;
        let lr = wsd_lr((total_el / total_budget_sec).min(1.0) as f32, max_lr, min_lr);

        let mut tr_bpt_sum = 0.0f32;
        for micro in 0..accum {
            for bi in 0..b {
                if use_sft && pack {
                    real_toks += fill_packed_row(sft_train, &mut rng, &mut pending, t,
                        &mut h_idx[bi * t..(bi + 1) * t], &mut h_tgt[bi * t..(bi + 1) * t], &mut h_lpos[bi * t..(bi + 1) * t]) as u64;
                } else if use_sft {
                    let ex = &sft_train[rng.usize_range(sft_train.len())];
                    fill_sft_slot(ex, t, &mut h_idx[bi * t..(bi + 1) * t], &mut h_tgt[bi * t..(bi + 1) * t]);
                    real_toks += ex.1.len().saturating_sub(1).min(t) as u64;
                } else {
                    let s = rng.usize_range(max_tr);
                    h_idx[bi * t..(bi + 1) * t].copy_from_slice(&train_ids[s..s + t]);
                    h_tgt[bi * t..(bi + 1) * t].copy_from_slice(&train_ids[s + 1..s + t + 1]);
                }
            }
            let mut rec = 0i32;
            let mut wip = 0i32;
            if use_sft && pack { unsafe { gpu_ffi::cosmic_gpu_set_packing(h_lpos.as_ptr()); } }
            tr_bpt_sum += unsafe {
                gpu_ffi::cosmic_gpu_train_micro_step(
                    h_idx.as_ptr(), h_tgt.as_ptr(), lr, 0.02,
                    micro as i32, accum as i32, &mut rec, &mut wip,
                )
            };
            if use_sft && pack { unsafe { gpu_ffi::cosmic_gpu_set_packing(std::ptr::null()); } }
            total_toks += n as u64;
            total_recalls += rec as u64;
            total_wipes += wip as u64;
        }
        let tr_bpt = tr_bpt_sum / (accum as f32);
        step += 1;

        let el = t0.elapsed().as_secs_f64();
        let tot_m = (offset_sec + el) / 60.0;
        if el >= next_log {
            let tps = (total_toks as f64) / el;
            let cps = tps * chars_per_tok;
            let vbpt = eval_gpu(eval_running, &mut h_idx, &mut h_tgt);
            let fill = if use_sft { format!(" | real {:.0} tok/s ({:.1}% of rows)", real_toks as f64 / el, 100.0 * real_toks as f64 / total_toks.max(1) as f64) } else { String::new() };
            println!(
                "  [Cosmic v0.7 {}] t={:5.2}m | step={:4} | lr={:.2e} | {:6.0} tok/s ({:7.0} chars/s!){} | tr_BPC={:.4} | val_BPC={:.4} | recalls={}K | WIPEs={}",
                preset, tot_m, step, lr, tps, cps, fill, tr_bpt as f64 / chars_per_tok, vbpt as f64 / chars_per_tok, total_recalls / 1_000, total_wipes
            );
            let _ = std::io::stdout().flush();
            next_log += log_every;
        }

        if next_milestone_idx < save_at_mins.len() && tot_m >= save_at_mins[next_milestone_idx] && !save_prefix.is_empty() {
            let m_val = save_at_mins[next_milestone_idx];
            let m_tag = format!("{:.0}m", m_val);
            let ckpt_final = format!("{}_{}.ccosmic", save_prefix, m_tag);
            let ckpt_tmp = format!("{}.tmp", ckpt_final);
            let cpath = CString::new(ckpt_tmp.as_str()).expect("Invalid milestone path");
            let rc = unsafe { gpu_ffi::cosmic_gpu_save_ckpt(cpath.as_ptr()) };
            assert!(rc == 0, "Failed to save milestone {} (code {})", ckpt_tmp, rc);
            fs::rename(&ckpt_tmp, &ckpt_final).expect("Failed atomic rename for milestone ckpt");
            let sz_mb = fs::metadata(&ckpt_final).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);

            let cb_final = format!("{}_{}_cb{}.ccosmic-cb", save_prefix, m_tag, cb_bits);
            let cb_tmp = format!("{}.tmp", cb_final);
            let cb_cpath = CString::new(cb_tmp.as_str()).expect("Invalid milestone cb path");
            let mut rmse = 0.0f64;
            let mut cb_mb = 0.0f64;
            let rc_cb = unsafe { gpu_ffi::cosmic_gpu_export_codebook(cb_cpath.as_ptr(), cb_bits, &mut rmse, &mut cb_mb) };
            assert!(rc_cb == 0, "Failed to export milestone codebook {} (code {})", cb_tmp, rc_cb);
            fs::rename(&cb_tmp, &cb_final).expect("Failed atomic rename for milestone cb");

            let vbpt_m = eval_gpu(eval_running, &mut h_idx, &mut h_tgt);
            println!(
                "  [MILESTONE {} SAVED] t={:.2}m | step={} | val_BPC={:.4} | ckpt={} ({:.1} MB) | cb{}={} ({:.1} MB, RMSE={:.5})",
                m_tag, tot_m, step, vbpt_m as f64 / chars_per_tok, ckpt_final, sz_mb, cb_bits, cb_final, cb_mb, rmse
            );
            let _ = std::io::stdout().flush();
            next_milestone_idx += 1;
        }
    }

    let total_sec = t0.elapsed().as_secs_f64();
    let final_bpt = eval_gpu(eval_full, &mut h_idx, &mut h_tgt);
    let final_bpc = final_bpt as f64 / chars_per_tok;
    route_agreement(64, &mut h_idx, &mut h_tgt);
    let avg_tps = (total_toks as f64) / total_sec;
    let avg_cps = avg_tps * chars_per_tok;
    println!(
        "\n>>> [Cosmic v0.7 {} | {}] DONE @ {:.2}m | {} steps | {:.2}M toks ({:.0} tok/s = {:.0} chars/s!) | FINAL val_BPC = {:.4} | VRAM = {:.1} MB ({:.2} GB)",
        preset.to_uppercase(), moe_tag, total_sec / 60.0, step, total_toks as f64 / 1e6, avg_tps, avg_cps, final_bpc, vram_mb, vram_mb / 1024.0
    );
    if use_sft {
        println!("  [REAL TOKENS] {:.2}M non-padding tokens trained = {:.0} real tok/s ({:.1}% of row positions){}",
            real_toks as f64 / 1e6, real_toks as f64 / total_sec, 100.0 * real_toks as f64 / total_toks.max(1) as f64,
            if pack { " | packed" } else { "" });
    }
    {
        let (mut zf, mut zl) = (0u64, 0u64);
        unsafe { gpu_ffi::cosmic_gpu_zero_tok_stats(&mut zf, &mut zl); }
        if zf + zl > 0 {
            println!("  [MOE] zero-token expert optimizer steps: {} first-micro (momentum/v decay) + {} last-micro (weight update) — skipped before the 2026-12-05 spike fix", zf, zl);
        }
    }

    if !save_path.is_empty() {
        let save_tmp = format!("{}.tmp", save_path);
        let cpath = CString::new(save_tmp.as_str()).expect("Invalid save path");
        let rc = unsafe { gpu_ffi::cosmic_gpu_save_ckpt(cpath.as_ptr()) };
        assert!(rc == 0, "Failed to save checkpoint {} (code {})", save_tmp, rc);
        fs::rename(&save_tmp, save_path).expect("Failed atomic rename for final ckpt");
        let sz_mb = fs::metadata(save_path).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
        println!("  [SAVED] Native .ccosmic checkpoint {} ({:.1} MB, weights + Cosmic Optimizer v4 state)", save_path, sz_mb);
    }

    if !export_cb_path.is_empty() {
        let cb_tmp = format!("{}.tmp", export_cb_path);
        let cpath = CString::new(cb_tmp.as_str()).expect("Invalid codebook export path");
        let mut rmse = 0.0f64;
        let mut cb_mb = 0.0f64;
        let rc = unsafe { gpu_ffi::cosmic_gpu_export_codebook(cpath.as_ptr(), cb_bits, &mut rmse, &mut cb_mb) };
        assert!(rc == 0, "Failed to export Cosmic Codebook {} (code {})", cb_tmp, rc);
        fs::rename(&cb_tmp, export_cb_path).expect("Failed atomic rename for final codebook");
        let bf16_mb = (n_params as f64 * 2.0) / (1024.0 * 1024.0);
        let ratio = bf16_mb / cb_mb.max(1e-6);
        let cpath_final = CString::new(export_cb_path).expect("Invalid codebook reload path");
        let rc_load = unsafe { gpu_ffi::cosmic_gpu_load_codebook(cpath_final.as_ptr()) };
        assert!(rc_load == 0, "Failed to reload Cosmic Codebook {} (code {})", export_cb_path, rc_load);
        let cb_bpt = eval_gpu(eval_full, &mut h_idx, &mut h_tgt);
        let cb_bpc = cb_bpt as f64 / chars_per_tok;
        println!(
            "  [COSMIC COMPRESSION {}-bit] Exported {} ({:.2} MB vs {:.2} MB BF16 = {:.2}x smaller!) | RMSE={:.5} | Post-Compression val_BPC = {:.4} (delta={:+.4})",
            cb_bits, export_cb_path, cb_mb, bf16_mb, ratio, rmse, cb_bpc, cb_bpc - final_bpc
        );
    }

    if budget_sec >= 25.0 {
        println!("\n=== 3. Cosmic v0.7 [{} | {}] Live Unseen Completions ===", preset.to_uppercase(), moe_tag);
        let is_chat = if let Some(bpe_tok) = bpe {
            bpe_tok.decode(&train_ids[..train_ids.len().min(500)]).contains("User:")
        } else {
            false
        };
        let prompts: Vec<&str> = if is_chat {
            vec![
                "User: Maya has 14 apples. Liam gives Maya 9 more apples at the park. How many apples does Maya have now?\nAssistant: <think>\n",
                "User: Why is the sky blue during the day?\nAssistant: ",
                "User: Write a Three.js snippet that creates a spinning cyan cube with OrbitControls and a directional light.\nAssistant: <think>\n",
                "User: Write a Python function to check if a string is a palindrome.\nAssistant: ",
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
            let clean_txt = if let Some(pos) = txt.find("<|eot|>") {
                &txt[..pos]
            } else {
                &txt
            };
            println!("\n[Sample {}]\n{}", i + 1, clean_txt);
        }
    }
    unsafe { gpu_ffi::cosmic_gpu_free(); }
}

/// Known-answer test of the knowledge.rs CUDA kernels (both lookup modes). Panics on failure.
#[cfg(feature = "gpu")]
fn run_knowledge_selftest() {
    println!("\n=== 0. knowledge.rs Kernel Self-Test (CUDA vs CPU reference) ===");
    for (legacy, name) in [(0, "INDUCTION (fixed)"), (1, "LEGACY (pre-fix)")] {
        let (mut fe, mut be, mut hits) = (0.0f32, 0.0f32, 0i32);
        let fails = unsafe { gpu_ffi::cosmic_gpu_knowledge_selftest(legacy, &mut fe, &mut be, &mut hits) };
        println!(
            "  [{}] {:<18} | recalls={} | max fwd err={:.2e} | max bwd err={:.2e} | failed checks={}",
            if fails == 0 { "PASS" } else { "FAIL" }, name, hits, fe, be, fails
        );
        assert!(fails == 0, "knowledge.rs kernel self-test FAILED ({})", name);
    }
    {
        let mut err = [0.0f32; 2];
        let mut wipes = 0i32;
        let fails = unsafe { gpu_ffi::cosmic_gpu_pack_selftest(err.as_mut_ptr(), &mut wipes) };
        println!(
            "  [{}] PACKING RESETS     | packed row vs one example per row: max err={:.2e} | without resets={:.2e} (leak visible) | WIPEs={} | failed checks={}",
            if fails == 0 { "PASS" } else { "FAIL" }, err[0], err[1], wipes, fails
        );
        assert!(fails == 0, "sequence packing self-test FAILED");
    }
    {
        let (mut mz, mut rz) = (0.0f32, 0.0f32);
        let fails = unsafe { gpu_ffi::cosmic_gpu_m4_selftest(&mut mz, &mut rz) };
        println!(
            "  [{}] 4-BIT MOMENTUM     | unbiased rounding (16,384 values x 4,096 seeds): max |z| = {:.2}, RMS z = {:.3} (unbiased: < 6, ~1) | level + checkpoint round trips | failed checks={}",
            if fails == 0 { "PASS" } else { "FAIL" }, mz, rz, fails
        );
        assert!(fails == 0, "4-bit momentum codec self-test FAILED");
    }
    {
        let (mut diff, mut chunks) = (0i64, 0i32);
        let fails = unsafe { gpu_ffi::cosmic_gpu_opt_overlap_selftest(&mut diff, &mut chunks) };
        if chunks > 0 {
            println!(
                "  [{}] OPTIMIZER OVERLAP  | serial vs overlapped update: {} differing bytes (largest tensor in {} chunks) | failed checks={}",
                if fails == 0 { "PASS" } else { "FAIL" }, diff, chunks, fails
            );
            assert!(fails == 0, "optimizer overlap self-test FAILED");
        }
    }
    if CQ.load(std::sync::atomic::Ordering::Relaxed) {
        let (mut dq, mut cb, mut rr, mut mv) = (0i64, 0i64, 0.0f64, 0i32);
        let fails = unsafe { gpu_ffi::cosmic_gpu_sq_selftest(&mut dq, &mut cb, &mut rr, &mut mv) };
        println!(
            "  [{}] COSMIC QUANTIZATION | dequant vs CPU reference: {} mismatches | codes vs nearest palette value (start-up + after a real update moving {} masters): {} mismatches | CQ vs INT8 master rel RMSE={:.4} | failed checks={}",
            if fails == 0 { "PASS" } else { "FAIL" }, dq, mv, cb, rr, fails
        );
        assert!(fails == 0, "Cosmic Quantization self-test FAILED");
    }
    let m = SLOTS_M.load(std::sync::atomic::Ordering::Relaxed);
    if m > 0 {
        let s = SLOTS_S.load(std::sync::atomic::Ordering::Relaxed);
        let (mut fe, mut be) = (0.0f32, 0.0f32);
        let fails = unsafe { gpu_ffi::cosmic_gpu_slots_selftest(m as i32, s as i32, &mut fe, &mut be) };
        println!(
            "  [{}] COSMIC ATTENTION   | M={} S={} | max fwd err={:.2e} | max rel grad err (vs finite diff)={:.2e} | failed checks={}",
            if fails == 0 { "PASS" } else { "FAIL" }, m, s, fe, be, fails
        );
        assert!(fails == 0, "Cosmic Attention kernel self-test FAILED");
    }
    let _ = std::io::stdout().flush();
}

/// Needle-in-a-haystack recall probe run through the REAL Rust + CUDA engine (same task layout
/// as receipt2_needle_recall.py): 16 key -> value pairs buried in the first ~460 tokens of a
/// 4,096-token sequence of noise, then queried at the very end (3,500+ tokens later).
/// Only the 16 value predictions per sequence are trained and scored.
#[cfg(feature = "gpu")]
fn run_needle_mode(budget_sec: f64, kn_legacy: bool) {
    const V: usize = 160;
    const KEY_START: usize = 8;
    const KEY_END: usize = 72;
    const VAL_START: usize = 72;
    const VAL_END: usize = 136;
    const NOISE_START: usize = 136;
    const NOISE_END: usize = 160;
    const QUERY_TOK: u16 = 2;
    const NEEDLES: usize = 16;
    let (b, t, l, d, f, kn_d) = (4usize, 4096usize, 3usize, 192usize, 512usize, 96usize);
    let n = b * t;

    let fill = |rng: &mut Rng, idx: &mut [u16], tgt: &mut [u16]| {
        for bi in 0..b {
            let xi = &mut idx[bi * t..(bi + 1) * t];
            let yi = &mut tgt[bi * t..(bi + 1) * t];
            for p in 0..t {
                xi[p] = (NOISE_START + rng.usize_range(NOISE_END - NOISE_START)) as u16;
                yi[p] = 0xFFFF;
            }
            let mut keys: Vec<usize> = (KEY_START..KEY_END).collect();
            for i in (1..keys.len()).rev() { let j = rng.usize_range(i + 1); keys.swap(i, j); }
            let keys = &keys[..NEEDLES];
            let vals: Vec<usize> = (0..NEEDLES).map(|_| VAL_START + rng.usize_range(VAL_END - VAL_START)).collect();
            let mut slots: Vec<usize> = (0..220).collect();
            for i in (1..slots.len()).rev() { let j = rng.usize_range(i + 1); slots.swap(i, j); }
            let mut pos: Vec<usize> = slots[..NEEDLES].to_vec();
            pos.sort_unstable();
            for i in 0..NEEDLES {
                let p = pos[i] * 2 + 10;
                xi[p] = keys[i] as u16;
                xi[p + 1] = vals[i] as u16;
            }
            let mut order: Vec<usize> = (0..NEEDLES).collect();
            for i in (1..order.len()).rev() { let j = rng.usize_range(i + 1); order.swap(i, j); }
            let q_start = t - NEEDLES * 3;
            for (jq, &k) in order.iter().enumerate() {
                let qp = q_start + jq * 3;
                xi[qp] = QUERY_TOK;
                xi[qp + 1] = keys[k] as u16;
                xi[qp + 2] = vals[k] as u16;
                yi[qp + 1] = vals[k] as u16; // must predict the value right after seeing the key
            }
        }
    };

    let mode = if kn_legacy { "LEGACY (pre-fix)" } else { "INDUCTION (fixed)" };
    println!("=============================================================================");
    println!("COSMIC NEEDLE RECALL PROBE (real Rust + CUDA engine) | knowledge.rs lookup: {}", mode);
    println!("  {} needles/seq buried 3,500+ tokens back | T={} | B={} | L={} D={} F={} KN_D={} | budget={:.0}s", NEEDLES, t, b, l, d, f, kn_d, budget_sec);
    println!("=============================================================================");
    let (mut vram, mut opt_mb, mut active) = (0.0f64, 0.0f64, 0u64);
    apply_slots();
    let params = unsafe {
        gpu_ffi::cosmic_gpu_init(V as i32, b as i32, t as i32, l as i32, d as i32, f as i32, kn_d as i32,
            1, 1, 0, 0, &mut vram, &mut opt_mb, &mut active)
    };
    unsafe { gpu_ffi::cosmic_gpu_set_kn_legacy(if kn_legacy { 1 } else { 0 }); }
    println!("  Params: {} ({:.2}M) | VRAM {:.0} MB", params, params as f64 / 1e6, vram);
    run_knowledge_selftest();
    let (mut pd, mut fd) = (0.0f32, 0.0f32);
    unsafe { gpu_ffi::cosmic_gpu_causality_qa(&mut pd, &mut fd); }
    let qa_ok = pd == 0.0 && fd > 1e-4;
    println!("  [{}] causality: past_diff={:.2e}, future_diff={:.4}", if qa_ok { "QA PASS" } else { "QA FAIL" }, pd, fd);
    assert!(qa_ok, "Strict causality QA FAILED!");

    let mut idx = vec![0u16; n];
    let mut tgt = vec![0u16; n];
    let recall = |batches: usize, seed: u64, idx: &mut [u16], tgt: &mut [u16]| -> (i32, i32) {
        let mut r = Rng::new(seed);
        let (mut c, mut tot) = (0i32, 0i32);
        for _ in 0..batches {
            fill(&mut r, idx, tgt);
            let (mut cc, mut tt) = (0i32, 0i32);
            unsafe { gpu_ffi::cosmic_gpu_eval_accuracy(idx.as_ptr(), tgt.as_ptr(), &mut cc, &mut tt); }
            c += cc;
            tot += tt;
        }
        (c, tot)
    };

    let mut rng = Rng::new(7);
    let t0 = Instant::now();
    let mut step = 0usize;
    let mut next_log = 15.0f64;
    while t0.elapsed().as_secs_f64() < budget_sec {
        let lr = wsd_lr((t0.elapsed().as_secs_f64() / budget_sec) as f32, 2.0e-3, 1.0e-4);
        fill(&mut rng, &mut idx, &mut tgt);
        let (mut rc, mut wc) = (0i32, 0i32);
        let loss = unsafe { gpu_ffi::cosmic_gpu_train_micro_step(idx.as_ptr(), tgt.as_ptr(), lr, 0.01, 0, 1, &mut rc, &mut wc) };
        step += 1;
        let el = t0.elapsed().as_secs_f64();
        if el >= next_log {
            let (c, tot) = recall(2, 4242, &mut idx, &mut tgt);
            println!("  t={:5.1}s | step={:4} | lr={:.2e} | needle loss={:.3} bits | held-out recall {}/{} = {:.1}%",
                el, step, lr, loss, c, tot, 100.0 * c as f64 / tot.max(1) as f64);
            let _ = std::io::stdout().flush();
            next_log += 15.0;
        }
    }
    let (c, tot) = recall(16, 1_000_003, &mut idx, &mut tgt);
    println!(
        "\n>>> NEEDLE RESULT [{}]: {} / {} unseen recalls = {:.2}% (chance = 1/64 = 1.56%) after {} steps",
        mode, c, tot, 100.0 * c as f64 / tot.max(1) as f64, step
    );
    unsafe { gpu_ffi::cosmic_gpu_free(); }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let gpu_flag = args.iter().any(|a| a == "--gpu");
    let bpe_flag = args.iter().any(|a| a == "--bpe");
    let infer_flag = args.iter().any(|a| a == "--infer");
    let int8_w_flag = args.iter().any(|a| a == "--int8-weights");
    let pinned_opt_flag = args.iter().any(|a| a == "--pinned-opt");
    let sft_flag = args.iter().any(|a| a == "--sft" || a == "--aligned");
    let kn_legacy_flag = args.iter().any(|a| a == "--kn-legacy");
    let kn_upgrade_flag = args.iter().any(|a| a == "--kn-upgrade");
    let needle_flag = args.iter().any(|a| a == "--needle");
    PACK.store(args.iter().any(|a| a == "--pack"), std::sync::atomic::Ordering::Relaxed);
    #[cfg(feature = "gpu")]
    if args.iter().any(|a| a == "--no-opt-overlap") { unsafe { gpu_ffi::cosmic_gpu_set_opt_overlap(0); } }
    #[cfg(feature = "gpu")]
    if args.iter().any(|a| a == "--no-moe-async") { unsafe { gpu_ffi::cosmic_gpu_set_moe_async(0); } }
    #[cfg(feature = "gpu")]
    // --sq / --no-sq / --sq-refit: old Space Quantization names, kept as aliases so earlier scripts still run.
    if args.iter().any(|a| a == "--cq" || a == "--sq") {
        CQ.store(true, std::sync::atomic::Ordering::Relaxed);
        println!("[CQ] Cosmic Quantization: FFN/expert weights trained as 4-bit learned-palette codes on the GPU, INT8 masters in pinned RAM");
    }
    if args.iter().any(|a| a == "--no-cq" || a == "--no-sq") {
        NO_CQ.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(feature = "gpu")]
    if args.iter().any(|a| a == "--opt4") {
        unsafe { gpu_ffi::cosmic_gpu_set_m4(1); }
        println!("[OPT4] Cosmic Optimizer v4 momentum stored at 4 bits (sign + (k/7)^2 levels, stochastic rounding)");
    }
    let mut preset = "10m".to_string();
    let mut save_path = String::new();
    let mut resume_path = String::new();
    let mut export_cb_path = String::new();
    let mut cb_bits = 4i32;
    let mut bpe_vocab = 6144usize;
    let mut accum_steps = 1usize;
    let mut num_experts = 1usize;
    let mut top_k = 2usize;
    let mut lr_override: Option<f32> = None;
    let mut offset_min = 0.0f64;
    let mut save_at_mins: Vec<f64> = Vec::new();
    let mut save_prefix = String::new();
    let mut custom_prompt = String::new();
    let mut max_gen_tokens = 240usize;
    let mut pos: Vec<&str> = Vec::new();
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--gpu" || args[i] == "--bpe" || args[i] == "--infer" || args[i] == "--int8-weights" || args[i] == "--pinned-opt" || args[i] == "--sft" || args[i] == "--aligned"
            || args[i] == "--kn-legacy" || args[i] == "--kn-upgrade" || args[i] == "--needle" || args[i] == "--pack" || args[i] == "--no-opt-overlap" || args[i] == "--opt4" || args[i] == "--no-moe-async" || args[i] == "--sq" || args[i] == "--no-sq" || args[i] == "--cq" || args[i] == "--no-cq" {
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
        } else if args[i] == "--export-cb" && i + 1 < args.len() {
            export_cb_path = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--cb-bits" && i + 1 < args.len() {
            cb_bits = args[i + 1].parse().unwrap_or(4);
            i += 2;
        } else if args[i] == "--vocab" && i + 1 < args.len() {
            bpe_vocab = args[i + 1].parse().unwrap_or(6144);
            i += 2;
        } else if args[i] == "--seq" && i + 1 < args.len() {
            SEQ_OVERRIDE.store(args[i + 1].parse().unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if args[i] == "--slots" && i + 1 < args.len() {
            SLOTS_M.store(args[i + 1].parse().unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if args[i] == "--slot-dim" && i + 1 < args.len() {
            SLOTS_S.store(args[i + 1].parse().unwrap_or(64), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if args[i] == "--eval-examples" && i + 1 < args.len() {
            EVAL_EXAMPLES.store(args[i + 1].parse().unwrap_or(256), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if args[i] == "--batch" && i + 1 < args.len() {
            BATCH_OVERRIDE.store(args[i + 1].parse().unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if args[i] == "--accum" && i + 1 < args.len() {
            accum_steps = args[i + 1].parse().unwrap_or(1);
            i += 2;
        } else if args[i] == "--experts" && i + 1 < args.len() {
            num_experts = args[i + 1].parse().unwrap_or(1);
            i += 2;
        } else if args[i] == "--top-k" && i + 1 < args.len() {
            top_k = args[i + 1].parse().unwrap_or(2);
            i += 2;
        } else if args[i] == "--lr" && i + 1 < args.len() {
            lr_override = args[i + 1].parse().ok();
            i += 2;
        } else if args[i] == "--offset-min" && i + 1 < args.len() {
            offset_min = args[i + 1].parse().unwrap_or(0.0);
            i += 2;
        } else if args[i] == "--save-at" && i + 1 < args.len() {
            save_at_mins = args[i + 1]
                .split(',')
                .filter_map(|s| s.trim().parse::<f64>().ok())
                .collect();
            save_at_mins.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            i += 2;
        } else if args[i] == "--save-prefix" && i + 1 < args.len() {
            save_prefix = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--prompts-file" && i + 1 < args.len() {
            custom_prompt = fs::read_to_string(&args[i + 1]).expect("Failed to read --prompts-file");
            if !custom_prompt.contains(PROMPT_SEP) { custom_prompt = format!("{}\n{}", PROMPT_SEP, custom_prompt); }
            i += 2;
        } else if args[i] == "--prompt" && i + 1 < args.len() {
            custom_prompt = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--fast-infer" {
            FAST_INFER.store(true, std::sync::atomic::Ordering::Relaxed);
            i += 1;
        } else if args[i] == "--infer-slow" {
            FAST_INFER.store(false, std::sync::atomic::Ordering::Relaxed);
            i += 1;
        } else if args[i] == "--decode-check" {
            DECODE_CHECK.store(true, std::sync::atomic::Ordering::Relaxed);
            i += 1;
        } else if args[i] == "--rep-penalty" && i + 1 < args.len() {
            let rv: f32 = args[i + 1].parse().unwrap_or(1.0);
            REP_BITS.store(rv.to_bits(), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if args[i] == "--temp" && i + 1 < args.len() {
            let tv: f32 = args[i + 1].parse().unwrap_or(0.25);
            TEMP_BITS.store(tv.max(1e-4).to_bits(), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if (args[i] == "--route-balance" || args[i] == "--router-lr") && i + 1 < args.len() {
            #[cfg(feature = "gpu")]
            {
                let v: f32 = args[i + 1].parse().expect("bad value");
                let (g, r) = if args[i] == "--route-balance" { (v, -1.0) } else { (-1.0, v) };
                unsafe { gpu_ffi::cosmic_gpu_set_route_balance(g, r); }
            }
            i += 2;
        } else if args[i] == "--step-stats" && i + 1 < args.len() {
            #[cfg(feature = "gpu")]
            {
                let cp = std::ffi::CString::new(args[i + 1].as_str()).expect("bad --step-stats path");
                unsafe { gpu_ffi::cosmic_gpu_set_step_stats(cp.as_ptr()); }
            }
            i += 2;
        } else if (args[i] == "--cq-refit" || args[i] == "--sq-refit") && i + 1 < args.len() {
            CQ_REFIT.store(args[i + 1].parse().unwrap_or(100), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if args[i] == "--decay-frac" && i + 1 < args.len() {
            let f: f32 = args[i + 1].parse().expect("bad --decay-frac");
            assert!((0.05..=0.95).contains(&f), "--decay-frac must be in 0.05..0.95");
            DECAY_FRAC_BITS.store(f.to_bits(), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if args[i] == "--eval-running" && i + 1 < args.len() {
            EVAL_RUNNING_N.store(args[i + 1].parse::<usize>().expect("bad --eval-running").max(1), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if args[i] == "--attr-weight" && i + 1 < args.len() {
            let w: f32 = args[i + 1].parse().expect("bad --attr-weight");
            ATTR_W_BITS.store(w.to_bits(), std::sync::atomic::Ordering::Relaxed);
            i += 2;
        } else if args[i] == "--max-tokens" && i + 1 < args.len() {
            max_gen_tokens = args[i + 1].parse().unwrap_or(240);
            i += 2;
        } else {
            pos.push(args[i].as_str());
            i += 1;
        }
    }

    // `--bpe-dump <tokenizer.cbpe> <file>`: print the exact token count and ids (one per line)
    // so external tools (tools/cosmic_bpe.py) can be checked token-for-token against Rust.
    if let Some(p) = args.iter().position(|a| a == "--bpe-dump") {
        let tok = BpeTokenizer::load(&args[p + 1]).expect("Failed to load tokenizer");
        let text = fs::read(&args[p + 2]).expect("Failed to read file");
        let ids = tok.encode(&text);
        println!("{}", ids.len());
        let mut out = String::with_capacity(ids.len() * 5);
        for id in &ids { out.push_str(&id.to_string()); out.push('\n'); }
        print!("{}", out);
        return;
    }

    if needle_flag {
        #[cfg(feature = "gpu")]
        {
            let budget: f64 = pos.first().and_then(|s| s.parse().ok()).unwrap_or(60.0);
            run_needle_mode(budget, kn_legacy_flag);
            return;
        }
        #[cfg(not(feature = "gpu"))]
        panic!("--needle requires --features gpu");
    }

    let train_path = pos.first().copied().unwrap_or("../AGENTS.md");
    let val_path = pos.get(1).copied().unwrap_or("");
    let budget_sec: f64 = pos.get(2).and_then(|s| s.parse().ok()).unwrap_or(180.0);
    let batch_size: usize = pos.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);
    let seg_len: usize = pos.get(4).and_then(|s| s.parse().ok()).unwrap_or(256);

    let marked_train = fs::read_to_string(train_path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {}", train_path, e));
    // Attribute markers only matter to the --aligned example parser; every other use sees clean text.
    let train_text = strip_attr_markers(&marked_train);
    let val_text_opt = if !val_path.is_empty() {
        Some(strip_attr_markers(&fs::read_to_string(val_path).unwrap_or_else(|e| panic!("Failed to read {}: {}", val_path, e))))
    } else {
        None
    };

    if bpe_flag {
        let bpe_cache = format!("cosmic_bpe_{}.cbpe", bpe_vocab);
        let t_bpe = Instant::now();
        let bpe_tok = if Path::new(&bpe_cache).exists() {
            BpeTokenizer::load(&bpe_cache).expect("Failed to load cached BPE")
        } else {
            let tok = BpeTokenizer::train(train_text.as_bytes(), bpe_vocab);
            let _ = tok.save(&bpe_cache);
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
            let (sft_tr, sft_va) = if sft_flag {
                let sft_seq = match SEQ_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) { 0 => 512, v => v };
                let attr_w = f32::from_bits(ATTR_W_BITS.load(std::sync::atomic::Ordering::Relaxed));
                let mark = attr_w > 0.0 && attr_w != 1.0;
                let s_tr = parse_sft_examples(&marked_train, &bpe_tok, sft_seq, mark);
                if mark {
                    let err = unsafe { gpu_ffi::cosmic_gpu_attr_weight_selftest(attr_w) };
                    let pass = (0.0..=1e-6).contains(&err);
                    println!("  [ATTR] self-test {} (flagged grads = {:.2} x plain, loss unchanged; max err {:.2e})",
                        if pass { "[PASS]" } else { "[FAIL]" }, attr_w, err);
                    if !pass { panic!("attribute-weight self-test failed"); }
                    let (mut flagged, mut ans, mut shown) = (0usize, 0usize, Vec::new());
                    for (p_len, full) in &s_tr {
                        for &id in &full[*p_len..] {
                            ans += 1;
                            if id & ATTR_TOKEN_FLAG != 0 {
                                flagged += 1;
                                if shown.len() < 24 { shown.push(bpe_tok.decode(&[id & !ATTR_TOKEN_FLAG])); }
                            }
                        }
                    }
                    println!("  [ATTR] --attr-weight {:.2}: {} of {} answer tokens flagged ({:.2}%); first: {:?}",
                        attr_w, flagged, ans, 100.0 * flagged as f64 / ans.max(1) as f64, shown);
                    unsafe { gpu_ffi::cosmic_gpu_set_attr_weight(attr_w); }
                }
                let s_va = if let Some(ref vt) = val_text_opt {
                    parse_sft_examples(vt, &bpe_tok, sft_seq, false)
                } else {
                    Vec::new()
                };
                (s_tr, s_va)
            } else {
                (Vec::new(), Vec::new())
            };
            run_gpu_mode(
                &train_ids, &val_ids, &sft_tr, &sft_va, bpe_tok.vocab_size, chars_per_tok, Some(&bpe_tok), None,
                budget_sec, &preset, &save_path, &resume_path,
                accum_steps, num_experts, top_k, &export_cb_path, cb_bits, lr_override, infer_flag,
                offset_min * 60.0, &save_at_mins, &save_prefix, &custom_prompt, max_gen_tokens,
                int8_w_flag, pinned_opt_flag, kn_legacy_flag, kn_upgrade_flag,
            );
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
        run_gpu_mode(
            &train_ids, &val_ids, &[], &[], vocab.vocab_size, 1.0, None, Some(&vocab),
            budget_sec, &preset, &save_path, &resume_path,
            accum_steps, num_experts, top_k, &export_cb_path, cb_bits, lr_override, infer_flag,
            offset_min * 60.0, &save_at_mins, &save_prefix, &custom_prompt, max_gen_tokens,
            int8_w_flag, pinned_opt_flag, kn_legacy_flag, kn_upgrade_flag,
        );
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
