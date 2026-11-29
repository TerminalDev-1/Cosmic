//! Scoped Attention — O(1) Token-Kind Lookup Cache (v0.2: Dual-Timescale Fast + Slow Scope).
//! Instead of scanning a growing T-length history window, every flushed token updates
//! its dedicated slot in a bounded lookup table indexed directly by `token_id`.

#[allow(dead_code)]
#[derive(Clone)]
pub struct ScopedEntry {
    pub seen: bool,
    pub count: u32,
    pub last_step: usize,
    pub recency_weight: f32,
}

#[derive(Clone)]
pub struct ScopedAttention {
    pub entries: Vec<ScopedEntry>,
    pub fast_decay: f32,
    pub slow_decay: f32,
    pub fast_summary: Vec<f32>, // Sharp local word/syllable flow (decay ~0.55)
    pub slow_summary: Vec<f32>, // Overarching story/topic scope   (decay ~0.92)
}

#[allow(dead_code)]
impl ScopedAttention {
    pub fn new(vocab_size: usize, dim: usize, fast_decay: f32, slow_decay: f32) -> Self {
        Self {
            entries: vec![
                ScopedEntry { seen: false, count: 0, last_step: 0, recency_weight: 0.0 };
                vocab_size
            ],
            fast_decay,
            slow_decay,
            fast_summary: vec![0.0; dim],
            slow_summary: vec![0.0; dim],
        }
    }

    pub fn reset(&mut self) {
        for e in &mut self.entries {
            e.seen = false;
            e.count = 0;
            e.last_step = 0;
            e.recency_weight = 0.0;
        }
        self.fast_summary.fill(0.0);
        self.slow_summary.fill(0.0);
    }

    /// Record a flushed token into the O(1) Scoped Lookup Table and update both
    /// fast (word-level) and slow (story-level) bounded scope summaries.
    pub fn record_flushed(&mut self, token_id: u16, step: usize, tok_vec: &[f32]) {
        let idx = token_id as usize;
        if idx < self.entries.len() {
            let e = &mut self.entries[idx];
            e.seen = true;
            e.count += 1;
            e.last_step = step;
            e.recency_weight = 1.0;
        }
        let af = self.fast_decay;
        let bf = 1.0 - af;
        let as_ = self.slow_decay;
        let bs = 1.0 - as_;
        for i in 0..tok_vec.len() {
            let v = tok_vec[i];
            self.fast_summary[i] = af * self.fast_summary[i] + bf * v;
            self.slow_summary[i] = as_ * self.slow_summary[i] + bs * v;
        }
    }

    pub fn lookup(&self, token_id: u16, current_step: usize) -> (bool, u32, f32) {
        let idx = token_id as usize;
        if idx >= self.entries.len() || !self.entries[idx].seen {
            return (false, 0, 0.0);
        }
        let e = &self.entries[idx];
        let age = current_step.saturating_sub(e.last_step) as f32;
        (true, e.count, self.slow_decay.powf(age))
    }
}
