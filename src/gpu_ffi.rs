//! Rust FFI bindings to `cosmic_gpu.dll` (ZERO PyTorch, ZERO external crates!).
//! Cosmic v0.6: Active-Brain Sparse Cosmic + Cosmic Optimizer v4 + Cosmic Compression!

#[cfg(feature = "gpu")]
extern "C" {
    pub fn cosmic_gpu_init(
        v: i32,
        b: i32,
        t: i32,
        l: i32,
        d: i32,
        f: i32,
        kn_d: i32,
        e: i32,
        top_k: i32,
        use_int8_w: i32,
        use_pinned_opt: i32,
        out_vram_mb: *mut f64,
        out_opt_mb: *mut f64,
        out_active_params: *mut u64,
    ) -> u64;
    pub fn cosmic_gpu_free();
    pub fn cosmic_gpu_causality_qa(out_past_diff: *mut f32, out_fut_diff: *mut f32);
    pub fn cosmic_gpu_train_micro_step(
        h_idx: *const u16,
        h_tgt: *const u16,
        lr: f32,
        wd: f32,
        micro_idx: i32,
        accum_steps: i32,
        out_recalls: *mut i32,
        out_wipes: *mut i32,
    ) -> f32;
    pub fn cosmic_gpu_eval_batch(h_idx: *const u16, h_tgt: *const u16) -> f32;
    pub fn cosmic_gpu_sample(
        prompt: *const u16,
        prompt_len: i32,
        out_buf: *mut u16,
        max_new: i32,
        temp: f32,
        seed: u64,
    );
    // Cosmic Inference Engine (COSMIC_ENGINE.md): stateful one-token decoding
    pub fn cosmic_gpu_dec_begin(prompt: *const u16, prompt_len: i32, seed: u64) -> i32;
    pub fn cosmic_gpu_dec_next(temp: f32, rep_penalty: f32, recent: *const u16, n_recent: i32) -> i32;
    pub fn cosmic_gpu_dec_logits(out: *mut f32);
    pub fn cosmic_gpu_dec_end();
    pub fn cosmic_gpu_dec_check(ctx: *const u16, n: i32, max_abs_diff: *mut f32, argmax_equal: *mut i32, max_logit: *mut f32);
    pub fn cosmic_gpu_save_ckpt(path: *const std::os::raw::c_char) -> i32;
    pub fn cosmic_gpu_load_ckpt(path: *const std::os::raw::c_char) -> i32;
    pub fn cosmic_gpu_export_codebook(
        path: *const std::os::raw::c_char,
        bits: i32,
        out_rmse: *mut f64,
        out_mb: *mut f64,
    ) -> i32;
    pub fn cosmic_gpu_load_codebook(path: *const std::os::raw::c_char) -> i32;
    /// knowledge.rs lookup mode: 0 = induction (fixed), 1 = legacy (pre-fix checkpoints).
    pub fn cosmic_gpu_set_kn_legacy(legacy: i32);
    pub fn cosmic_gpu_get_kn_legacy() -> i32;
    /// Known-answer test of the knowledge.rs CUDA kernels; returns the number of failed checks.
    pub fn cosmic_gpu_knowledge_selftest(
        legacy: i32,
        out_fwd_err: *mut f32,
        out_bwd_err: *mut f32,
        out_hits: *mut i32,
    ) -> i32;
    /// Cosmic Attention (Cosmic V2) slots: M per layer (0 = off), width S. Call before cosmic_gpu_init.
    pub fn cosmic_gpu_set_slots(m: i32, s: i32);
    /// Self-test of the Cosmic Attention kernels (CPU reference + finite differences); returns failed checks.
    pub fn cosmic_gpu_slots_selftest(m: i32, s: i32, out_fwd_err: *mut f32, out_bwd_err: *mut f32) -> i32;
    /// Optimizer overlap switch (1 = chunked multi-stream PCIe overlap, 0 = old serial path).
    pub fn cosmic_gpu_set_opt_overlap(on: i32);
    /// Serial vs overlapped optimizer update on real tensors; returns failed checks (pinned-RAM optimizer only).
    pub fn cosmic_gpu_opt_overlap_selftest(out_bytes_diff: *mut i64, out_chunks: *mut i32) -> i32;
    /// 4-bit momentum (--opt4). Call before cosmic_gpu_init.
    pub fn cosmic_gpu_set_m4(on: i32);
    pub fn cosmic_gpu_set_moe_async(on: i32);
    /// --attr-weight W: gradient multiplier for attribute-flagged targets (bit 15 of a target id). 1 = off.
    pub fn cosmic_gpu_set_attr_weight(w: f32);
    /// Self-test of the attribute weighting in the CE kernel; returns the max abs error (0 = pass, < 0 = CUDA error).
    pub fn cosmic_gpu_attr_weight_selftest(w: f32) -> f32;
    /// Expert balance bias step (gamma, < 0 = keep) and router LR multiplier (<= 0 = keep). Defaults 0.01 / 0.1.
    pub fn cosmic_gpu_set_route_balance(gamma: f32, router_lr_scale: f32);
    /// --step-stats: per-step optimizer / logit / expert-load diagnostics CSV (null or empty = off).
    pub fn cosmic_gpu_set_step_stats(path: *const std::os::raw::c_char);
    /// Optimizer steps taken by experts that got zero tokens on the first / last micro-step (spike-fix diagnostic).
    pub fn cosmic_gpu_zero_tok_stats(first: *mut u64, last: *mut u64);
    /// 4-bit momentum codec test (unbiasedness, level round trip, checkpoint conversion); returns failed checks.
    pub fn cosmic_gpu_m4_selftest(out_max_z: *mut f32, out_rms_z: *mut f32) -> i32;
    /// Sequence packing: per-token position inside its own example (B*T values, 0 = example start), or null = off.
    pub fn cosmic_gpu_set_packing(h_lpos: *const u16);
    /// Packed row vs one-example-per-row equality test of every state kernel; returns failed checks.
    /// out_err[0] = worst mismatch with resets, out_err[1] = mismatch without resets (must be large).
    pub fn cosmic_gpu_pack_selftest(out_err: *mut f32, out_wipes: *mut i32) -> i32;
    /// Cosmic Quantization (--cq, formerly Space Quantization --sq) switch and palette re-fit interval in optimizer steps (-1 = keep). Before init.
    pub fn cosmic_gpu_set_sq(on: i32, refit: i32);
    /// SQ self-test (palettes, dequant vs CPU, codes vs nearest palette value, RMSE); returns failed checks.
    pub fn cosmic_gpu_sq_selftest(out_dq_bad: *mut i64, out_code_bad: *mut i64, out_rel_rmse: *mut f64, out_moved: *mut i32) -> i32;
    /// SQ routing agreement on one batch: matching (layer, token) top-k sets vs the INT8 masters.
    pub fn cosmic_gpu_sq_route_agreement(h_idx: *const u16, h_tgt: *const u16, out_match: *mut i64, out_total: *mut i64) -> i32;
    /// Greedy argmax exact-match accuracy over unmasked targets of one batch.
    pub fn cosmic_gpu_eval_accuracy(
        h_idx: *const u16,
        h_tgt: *const u16,
        out_correct: *mut i32,
        out_total: *mut i32,
    );
}
