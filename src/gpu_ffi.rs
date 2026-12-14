//! Rust FFI bindings to `cosmic_gpu.dll` — Cosmic Transformer v1.0 (Zero PyTorch, Zero External Crates!)

#[cfg(feature = "gpu")]
extern "C" {
    pub fn cosmic_tf_init(
        v: i32,
        b: i32,
        t: i32,
        l: i32,
        k_loops: i32,
        d: i32,
        h: i32,
        d_rope: i32,
        d_lat: i32,
        f: i32,
        e: i32,
        top_k: i32,
        use_int8_experts: i32,
        use_opt_ram: i32,
        out_vram_mb: *mut f64,
        out_ram_mb: *mut f64,
        out_active_params: *mut u64,
        out_eff_params: *mut u64,
    ) -> u64;

    pub fn cosmic_tf_train_micro(
        h_idx: *const u16,
        h_tgt: *const u16,
        h_doc: *const u16,
        h_pos: *const u16,
        lr: f32,
        wd: f32,
        micro_idx: i32,
        accum_steps: i32,
    ) -> f32;

    pub fn cosmic_tf_eval_batch(
        h_idx: *const u16,
        h_tgt: *const u16,
        h_doc: *const u16,
        h_pos: *const u16,
    ) -> f32;

    pub fn cosmic_tf_causality_qa(
        out_past_diff: *mut f32,
        out_fut_diff: *mut f32,
        out_doc_leak: *mut f32,
    );

    pub fn cosmic_tf_save_ckpt(path: *const std::os::raw::c_char) -> i32;
    pub fn cosmic_tf_load_ckpt(path: *const std::os::raw::c_char) -> i32;
    pub fn cosmic_tf_sample(
        prompt: *const u16,
        prompt_len: i32,
        out_buf: *mut u16,
        max_new: i32,
        temp: f32,
        seed: u64,
    );

    pub fn cosmic_tf_free();
}
