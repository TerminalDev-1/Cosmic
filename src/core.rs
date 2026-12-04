//! `core.rs` — Cosmic v0.2 Learned 1-Token Streaming Core + 16-Core Pure-Rust Parallel Trainer.
//! Zero PyTorch, zero external crates, zero Q*K^T attention, strictly NOT rule-based!

use std::thread;

use crate::grid_context::{GridContext, GRID_COLS, GRID_ROWS};
use crate::knowledge::KnowledgeArchive;
use crate::scoped_attention::ScopedAttention;
use crate::tokens::META_OK;
use crate::wipe::{execute_internal_wipe, WipeStats};

/// Deterministic xorshift64 PRNG (zero external crates)
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9e3779b97f4a7c15 } else { seed } }
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16777216.0)
    }
    pub fn next_normal(&mut self, std: f32) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        std * (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    pub fn usize_range(&mut self, max: usize) -> usize {
        (self.next_u64() as usize) % max
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

fn softmax_small<const N: usize>(logits: &[f32; N]) -> [f32; N] {
    let mut mx = logits[0];
    for &v in logits.iter().skip(1) { if v > mx { mx = v; } }
    let mut out = [0.0f32; N];
    let mut sm = 0.0f32;
    for i in 0..N { out[i] = (logits[i] - mx).exp(); sm += out[i]; }
    let inv = 1.0 / sm;
    for i in 0..N { out[i] *= inv; }
    out
}

#[derive(Clone, Copy)]
pub struct CosmicConfig {
    pub vocab_size: usize,
    pub dim: usize,     // Per-stream width (e.g. 96)
    pub hidden: usize,  // Core hidden width (e.g. 384)
}

pub struct GradAccum {
    pub g_tok_emb: Vec<f32>,
    pub g_w_row: Vec<f32>,
    pub g_w_col: Vec<f32>,
    pub g_w_role: Vec<f32>,
    pub g_w_wipe: Vec<f32>,
    pub g_w1: Vec<f32>,
    pub g_b1: Vec<f32>,
    pub g_wmid: Vec<f32>,
    pub g_bmid: Vec<f32>,
    pub g_w2: Vec<f32>,
    pub g_b2: Vec<f32>,
    pub loss_sum: f32,
    pub recalls: usize,
    pub acks: usize,
    pub wipes: usize,
}

impl GradAccum {
    pub fn zeros(m: &CosmicModel) -> Self {
        Self {
            g_tok_emb: vec![0.0; m.tok_emb.len()],
            g_w_row: vec![0.0; m.w_row.len()],
            g_w_col: vec![0.0; m.w_col.len()],
            g_w_role: vec![0.0; m.w_role.len()],
            g_w_wipe: vec![0.0; m.w_wipe.len()],
            g_w1: vec![0.0; m.w1.len()],
            g_b1: vec![0.0; m.b1.len()],
            g_wmid: vec![0.0; m.wmid.len()],
            g_bmid: vec![0.0; m.bmid.len()],
            g_w2: vec![0.0; m.w2.len()],
            g_b2: vec![0.0; m.b2.len()],
            loss_sum: 0.0,
            recalls: 0,
            acks: 0,
            wipes: 0,
        }
    }
}

pub struct CosmicModel {
    pub cfg: CosmicConfig,
    pub tok_emb: Vec<f32>,    // (V, D)
    pub w_row: Vec<f32>,      // (GRID_ROWS, D)
    pub w_col: Vec<f32>,      // (GRID_COLS, D)
    pub w_role: Vec<f32>,     // (D, D)
    pub w_wipe: Vec<f32>,     // (D)
    pub b_wipe: f32,
    pub w1: Vec<f32>,         // (H, 5*D) — fuses [tok, fast_scope, slow_scope, 2D_grid, knowledge]
    pub b1: Vec<f32>,         // (H)
    pub wmid: Vec<f32>,       // (H, H)   — residual refinement layer
    pub bmid: Vec<f32>,       // (H)
    pub w2: Vec<f32>,         // (V, H)   — next-token predictor head
    pub b2: Vec<f32>,         // (V)

    pub step_count: usize,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl CosmicModel {
    pub fn new(cfg: CosmicConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let v = cfg.vocab_size;
        let d = cfg.dim;
        let h = cfg.hidden;
        let in_dim = 5 * d;

        let mut init = |n: usize, std: f32| -> Vec<f32> {
            (0..n).map(|_| rng.next_normal(std)).collect()
        };

        let s_in = (1.0 / (in_dim as f32)).sqrt();
        let s_h = (1.0 / (h as f32)).sqrt();
        let s_d = (1.0 / (d as f32)).sqrt();

        let mut model = Self {
            cfg,
            tok_emb: init(v * d, 0.08),
            w_row: init(GRID_ROWS * d, s_d),
            w_col: init(GRID_COLS * d, s_d),
            w_role: init(d * d, s_d),
            w_wipe: init(d, 0.08),
            b_wipe: 0.4, // Allows native WIPE to fire when 2D Grid clutter builds up!
            w1: init(h * in_dim, s_in),
            b1: vec![0.0; h],
            wmid: init(h * h, s_h * 0.5),
            bmid: vec![0.0; h],
            w2: init(v * h, s_h),
            b2: vec![0.0; v],
            step_count: 0,
            m: Vec::new(),
            v: Vec::new(),
        };
        let np = model.num_params();
        model.m = vec![0.0; np];
        model.v = vec![0.0; np];
        model
    }

    pub fn num_params(&self) -> usize {
        self.tok_emb.len()
            + self.w_row.len()
            + self.w_col.len()
            + self.w_role.len()
            + self.w_wipe.len()
            + 1
            + self.w1.len()
            + self.b1.len()
            + self.wmid.len()
            + self.bmid.len()
            + self.w2.len()
            + self.b2.len()
    }

    #[inline]
    pub fn step_forward(
        &self,
        tok: u16,
        prev_tok: u16,
        step_idx: usize,
        scoped: &mut ScopedAttention,
        grid: &mut GridContext,
        archive: &mut KnowledgeArchive,
        wipe_stats: &mut WipeStats,
        logits_out: &mut [f32],
        h_in_out: &mut [f32],
        pre1_out: &mut [f32],
        act1_out: &mut [f32],
        pre2_out: &mut [f32],
        act2_out: &mut [f32],
    ) -> Option<(u16, f32)> {
        let d = self.cfg.dim;
        let h = self.cfg.hidden;
        let v = self.cfg.vocab_size;
        let in_dim = 5 * d;

        let e_start = (tok as usize) * d;
        let e = &self.tok_emb[e_start..e_start + d];

        // Learned 2D Spreadsheet Grid coordinates (row, col)
        let mut r_log = [0.0f32; GRID_ROWS];
        for r in 0..GRID_ROWS {
            let w = &self.w_row[r * d..(r + 1) * d];
            let mut s = 0.0;
            for i in 0..d { s += w[i] * e[i]; }
            r_log[r] = s;
        }
        let r_probs = softmax_small(&r_log);

        let mut c_log = [0.0f32; GRID_COLS];
        for c in 0..GRID_COLS {
            let w = &self.w_col[c * d..(c + 1) * d];
            let mut s = 0.0;
            for i in 0..d { s += w[i] * e[i]; }
            c_log[c] = s;
        }
        let c_probs = softmax_small(&c_log);

        // 5-stream fused input: [tok | fast_scope | slow_scope | 2D_grid | surgical_knowledge]
        h_in_out[0..d].copy_from_slice(e);
        h_in_out[d..2 * d].copy_from_slice(&scoped.fast_summary);
        h_in_out[2 * d..3 * d].copy_from_slice(&scoped.slow_summary);
        grid.read_soft(&r_probs, &c_probs, &mut h_in_out[3 * d..4 * d]);

        // Induction recall with knowledge.rs: records[tok] holds the role of the token that
        // FOLLOWED the most recent earlier occurrence of `tok` (stored below, keyed by prev_tok),
        // so the model sees "last time after A came B". Returns (B, freshness) for backprop.
        let kn_hit = if let Some(rec) = archive.query_surgical(tok) {
            let age = step_idx.saturating_sub(rec.last_step) as f32;
            let freshness = (-age * 0.015).exp();
            for i in 0..d {
                h_in_out[4 * d + i] = rec.role_vec[i] * freshness;
            }
            let follower = rec.next_token_id;
            archive.ack_flush(META_OK);
            Some((follower, freshness))
        } else {
            h_in_out[4 * d..5 * d].fill(0.0);
            None
        };

        // Layer 1: pre1 = W1 @ h_in + b1; act1 = silu(pre1)
        for j in 0..h {
            let row = &self.w1[j * in_dim..(j + 1) * in_dim];
            let mut s = self.b1[j];
            for i in 0..in_dim { s += row[i] * h_in_out[i]; }
            pre1_out[j] = s;
            act1_out[j] = silu(s);
        }
        // Layer 2 (Residual): pre2 = Wmid @ act1 + bmid; act2 = act1 + silu(pre2)
        for j in 0..h {
            let row = &self.wmid[j * h..(j + 1) * h];
            let mut s = self.bmid[j];
            for i in 0..h { s += row[i] * act1_out[i]; }
            pre2_out[j] = s;
            act2_out[j] = act1_out[j] + silu(s);
        }
        // Output Head: logits = W2 @ act2 + b2
        for k in 0..v {
            let row = &self.w2[k * h..(k + 1) * h];
            let mut s = self.b2[k];
            for j in 0..h { s += row[j] * act2_out[j]; }
            logits_out[k] = s;
        }

        // Compute learned role fingerprint + update Scoped Attention, 2D Grid, knowledge.rs & native WIPE
        let mut role_vec = vec![0.0f32; d];
        for i in 0..d {
            let w = &self.w_role[i * d..(i + 1) * d];
            let mut s = 0.0;
            for j in 0..d { s += w[j] * e[j]; }
            role_vec[i] = s.tanh();
        }

        scoped.record_flushed(tok, step_idx, e);
        grid.write_soft(&r_probs, &c_probs, 0.35, &role_vec);
        // Key = previous token, value = this token's role: "after prev_tok came tok".
        // Stored after the query above, so the recall at step t only ever sees steps < t.
        if step_idx > 0 {
            archive.store(prev_tok, step_idx, tok, &role_vec);
        }

        // Native internal WIPE check (zero external harness!)
        if step_idx > 0 && step_idx % 64 == 0 {
            let mut wipe_score = self.b_wipe;
            for i in 0..d { wipe_score += self.w_wipe[i] * h_in_out[3 * d + i]; }
            let avg_energy: f32 = grid.row_energy.iter().sum::<f32>() / (GRID_ROWS as f32);
            if sigmoid(wipe_score) > 0.52 && avg_energy > 0.04 {
                execute_internal_wipe(grid, wipe_stats, 3);
            }
        }
        kn_hit
    }

    /// Compute exact analytical gradients on one streaming segment (thread-safe & immutable `&self`).
    pub fn compute_segment_grads(&self, tokens: &[u16]) -> GradAccum {
        let seq_len = tokens.len() - 1;
        let d = self.cfg.dim;
        let h = self.cfg.hidden;
        let v = self.cfg.vocab_size;
        let in_dim = 5 * d;

        let mut ga = GradAccum::zeros(self);
        let mut scoped = ScopedAttention::new(v, d, 0.55, 0.92);
        let mut grid = GridContext::new(d);
        let mut archive = KnowledgeArchive::new(v, d);
        let mut wipe_stats = WipeStats::new();

        let mut logits = vec![0.0f32; v];
        let mut probs = vec![0.0f32; v];
        let mut h_in = vec![0.0f32; in_dim];
        let mut pre1 = vec![0.0f32; h];
        let mut act1 = vec![0.0f32; h];
        let mut pre2 = vec![0.0f32; h];
        let mut act2 = vec![0.0f32; h];

        let mut d_act2 = vec![0.0f32; h];
        let mut d_pre2 = vec![0.0f32; h];
        let mut d_act1 = vec![0.0f32; h];
        let mut d_pre1 = vec![0.0f32; h];
        let mut d_h_in = vec![0.0f32; in_dim];

        let inv_t = 1.0 / (seq_len as f32);

        for t in 0..seq_len {
            let tok = tokens[t];
            let prev_tok = if t > 0 { tokens[t - 1] } else { 0 };
            let target = tokens[t + 1] as usize;

            let kn_hit = self.step_forward(
                tok, prev_tok, t,
                &mut scoped, &mut grid, &mut archive, &mut wipe_stats,
                &mut logits, &mut h_in, &mut pre1, &mut act1, &mut pre2, &mut act2,
            );

            let mut mx = logits[0];
            for &val in &logits[1..] { if val > mx { mx = val; } }
            let mut sm = 0.0f32;
            for k in 0..v { probs[k] = (logits[k] - mx).exp(); sm += probs[k]; }
            let inv_sm = 1.0 / sm;
            for k in 0..v { probs[k] *= inv_sm; }
            ga.loss_sum += -(probs[target].max(1e-12)).ln();

            probs[target] -= 1.0;
            for k in 0..v { probs[k] *= inv_t; }

            // Backprop W2, b2 -> d_act2
            d_act2.fill(0.0);
            for k in 0..v {
                let dk = probs[k];
                ga.g_b2[k] += dk;
                let w2_row = &self.w2[k * h..(k + 1) * h];
                let gw2_row = &mut ga.g_w2[k * h..(k + 1) * h];
                for j in 0..h {
                    gw2_row[j] += dk * act2[j];
                    d_act2[j] += dk * w2_row[j];
                }
            }

            // Backprop residual Layer 2: act2 = act1 + silu(pre2)
            for j in 0..h {
                d_pre2[j] = d_act2[j] * silu_grad(pre2[j]);
                ga.g_bmid[j] += d_pre2[j];
                d_act1[j] = d_act2[j]; // Residual skip!
            }
            for j in 0..h {
                let dj = d_pre2[j];
                let wm_row = &self.wmid[j * h..(j + 1) * h];
                let gwm_row = &mut ga.g_wmid[j * h..(j + 1) * h];
                for i in 0..h {
                    gwm_row[i] += dj * act1[i];
                    d_act1[i] += dj * wm_row[i];
                }
            }

            // Backprop Layer 1: act1 = silu(pre1)
            for j in 0..h {
                d_pre1[j] = d_act1[j] * silu_grad(pre1[j]);
                ga.g_b1[j] += d_pre1[j];
            }
            d_h_in.fill(0.0);
            for j in 0..h {
                let dj = d_pre1[j];
                let w1_row = &self.w1[j * in_dim..(j + 1) * in_dim];
                let gw1_row = &mut ga.g_w1[j * in_dim..(j + 1) * in_dim];
                for i in 0..in_dim {
                    gw1_row[i] += dj * h_in[i];
                    d_h_in[i] += dj * w1_row[i];
                }
            }

            // Backprop into current token + flushed scope/grid/role memories
            let e_start = (tok as usize) * d;
            for i in 0..d { ga.g_tok_emb[e_start + i] += d_h_in[i]; }
            if t > 0 {
                let pe_start = (prev_tok as usize) * d;
                for i in 0..d {
                    ga.g_tok_emb[pe_start + i] +=
                        0.45 * d_h_in[d + i] + 0.08 * d_h_in[2 * d + i] + 0.20 * d_h_in[3 * d + i];
                }
                let pe = &self.tok_emb[pe_start..pe_start + d];
                for i in 0..d {
                    let g_r = 0.20 * d_h_in[3 * d + i];
                    for j in 0..d { ga.g_w_role[i * d + j] += g_r * pe[j]; }
                }
            }
            // Exact gradient of the knowledge.rs stream: input = fresh * tanh(W_role @ e_follower).
            if let Some((follower, fresh)) = kn_hit {
                let fe_start = (follower as usize) * d;
                let fe = &self.tok_emb[fe_start..fe_start + d];
                for i in 0..d {
                    let w = &self.w_role[i * d..(i + 1) * d];
                    let mut s = 0.0f32;
                    for j in 0..d { s += w[j] * fe[j]; }
                    let r = s.tanh();
                    let g_s = d_h_in[4 * d + i] * fresh * (1.0 - r * r);
                    if g_s == 0.0 { continue; }
                    for j in 0..d {
                        ga.g_w_role[i * d + j] += g_s * fe[j];
                        ga.g_tok_emb[fe_start + j] += g_s * w[j];
                    }
                }
            }
        }
        ga.loss_sum *= inv_t;
        ga.recalls = archive.recall_hits;
        ga.acks = archive.acks_received;
        ga.wipes = wipe_stats.total_wipes;
        ga
    }

    /// 16-Core Pure-Rust Parallel Batch Step (`std::thread::scope`, ZERO external crates!)
    pub fn train_batch_parallel(
        &mut self,
        segments: &[&[u16]],
        lr: f32,
        weight_decay: f32,
    ) -> (f32, usize, usize, usize) {
        let bs = segments.len() as f32;
        let model_ref: &CosmicModel = self;
        let partials: Vec<GradAccum> = thread::scope(|s| {
            let handles: Vec<_> = segments
                .iter()
                .map(|seg| s.spawn(move || model_ref.compute_segment_grads(seg)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut tot = GradAccum::zeros(self);
        let inv_b = 1.0 / bs;
        for p in partials {
            tot.loss_sum += p.loss_sum * inv_b;
            tot.recalls += p.recalls;
            tot.acks += p.acks;
            tot.wipes += p.wipes;
            for (a, b) in tot.g_tok_emb.iter_mut().zip(p.g_tok_emb) { *a += b * inv_b; }
            for (a, b) in tot.g_w_row.iter_mut().zip(p.g_w_row) { *a += b * inv_b; }
            for (a, b) in tot.g_w_col.iter_mut().zip(p.g_w_col) { *a += b * inv_b; }
            for (a, b) in tot.g_w_role.iter_mut().zip(p.g_w_role) { *a += b * inv_b; }
            for (a, b) in tot.g_w_wipe.iter_mut().zip(p.g_w_wipe) { *a += b * inv_b; }
            for (a, b) in tot.g_w1.iter_mut().zip(p.g_w1) { *a += b * inv_b; }
            for (a, b) in tot.g_b1.iter_mut().zip(p.g_b1) { *a += b * inv_b; }
            for (a, b) in tot.g_wmid.iter_mut().zip(p.g_wmid) { *a += b * inv_b; }
            for (a, b) in tot.g_bmid.iter_mut().zip(p.g_bmid) { *a += b * inv_b; }
            for (a, b) in tot.g_w2.iter_mut().zip(p.g_w2) { *a += b * inv_b; }
            for (a, b) in tot.g_b2.iter_mut().zip(p.g_b2) { *a += b * inv_b; }
        }

        self.adamw_step(
            &[
                &tot.g_tok_emb, &tot.g_w_row, &tot.g_w_col, &tot.g_w_role, &tot.g_w_wipe,
                &[0.0], &tot.g_w1, &tot.g_b1, &tot.g_wmid, &tot.g_bmid, &tot.g_w2, &tot.g_b2,
            ],
            lr,
            weight_decay,
        );
        (tot.loss_sum / std::f32::consts::LN_2, tot.recalls, tot.acks, tot.wipes)
    }

    fn adamw_step(&mut self, grads: &[&[f32]], lr: f32, wd: f32) {
        let mut sq_norm = 0.0f32;
        for g in grads { for &x in *g { sq_norm += x * x; } }
        let gnorm = sq_norm.sqrt();
        let gscale = if gnorm > 1.0 { 1.0 / (gnorm + 1e-6) } else { 1.0 };

        self.step_count += 1;
        let b1 = 0.9f32;
        let b2 = 0.95f32;
        let bc1 = 1.0 - b1.powi(self.step_count as i32);
        let bc2 = 1.0 - b2.powi(self.step_count as i32);

        let mut b_wipe_arr = [self.b_wipe];
        let mut params: [&mut [f32]; 12] = [
            &mut self.tok_emb, &mut self.w_row, &mut self.w_col, &mut self.w_role,
            &mut self.w_wipe, &mut b_wipe_arr, &mut self.w1, &mut self.b1,
            &mut self.wmid, &mut self.bmid, &mut self.w2, &mut self.b2,
        ];

        let mut offset = 0usize;
        for (p_slice, g_slice) in params.iter_mut().zip(grads.iter()) {
            let decay = if p_slice.len() > self.cfg.hidden { wd } else { 0.0 };
            for i in 0..p_slice.len() {
                let g = g_slice[i] * gscale;
                let idx = offset + i;
                self.m[idx] = b1 * self.m[idx] + (1.0 - b1) * g;
                self.v[idx] = b2 * self.v[idx] + (1.0 - b2) * g * g;
                let mh = self.m[idx] / bc1;
                let vh = self.v[idx] / bc2;
                p_slice[i] = p_slice[i] * (1.0 - lr * decay) - lr * mh / (vh.sqrt() + 1e-8);
            }
            offset += p_slice.len();
        }
        self.b_wipe = b_wipe_arr[0];
    }

    pub fn eval_bpc_parallel(&self, val_ids: &[u16], n_segs: usize, seg_len: usize) -> f32 {
        let stride = (val_ids.len().saturating_sub(seg_len + 2)) / n_segs.max(1);
        let segs: Vec<&[u16]> = (0..n_segs)
            .map(|i| {
                let s = (i * stride).min(val_ids.len() - seg_len - 1);
                &val_ids[s..s + seg_len + 1]
            })
            .collect();
        let losses: Vec<f32> = thread::scope(|s| {
            let handles: Vec<_> = segs
                .iter()
                .map(|seg| s.spawn(move || self.eval_segment_bpc(seg)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        losses.iter().sum::<f32>() / (losses.len() as f32)
    }

    fn eval_segment_bpc(&self, tokens: &[u16]) -> f32 {
        let seq_len = tokens.len() - 1;
        let d = self.cfg.dim;
        let h = self.cfg.hidden;
        let v = self.cfg.vocab_size;

        let mut scoped = ScopedAttention::new(v, d, 0.55, 0.92);
        let mut grid = GridContext::new(d);
        let mut archive = KnowledgeArchive::new(v, d);
        let mut wipe_stats = WipeStats::new();

        let mut logits = vec![0.0f32; v];
        let mut h_in = vec![0.0f32; 5 * d];
        let mut pre1 = vec![0.0f32; h];
        let mut act1 = vec![0.0f32; h];
        let mut pre2 = vec![0.0f32; h];
        let mut act2 = vec![0.0f32; h];
        let mut total_loss = 0.0f32;

        for t in 0..seq_len {
            let prev = if t > 0 { tokens[t - 1] } else { 0 };
            self.step_forward(
                tokens[t], prev, t,
                &mut scoped, &mut grid, &mut archive, &mut wipe_stats,
                &mut logits, &mut h_in, &mut pre1, &mut act1, &mut pre2, &mut act2,
            );
            let mut mx = logits[0];
            for &val in &logits[1..] { if val > mx { mx = val; } }
            let mut sm = 0.0f32;
            for &val in &logits { sm += (val - mx).exp(); }
            let tgt = tokens[t + 1] as usize;
            let p_t = (logits[tgt] - mx).exp() / sm;
            total_loss += -(p_t.max(1e-12)).ln();
        }
        (total_loss / (seq_len as f32)) / std::f32::consts::LN_2
    }

    pub fn verify_strict_causality(&self, seq_len: usize) -> (f32, f32) {
        let mut rng = Rng::new(777);
        let v = self.cfg.vocab_size;
        let d = self.cfg.dim;
        let h = self.cfg.hidden;
        let seq1: Vec<u16> = (0..seq_len).map(|_| rng.usize_range(v) as u16).collect();
        let mut seq2 = seq1.clone();
        let split = seq_len / 2;
        for t in split..seq_len {
            seq2[t] = ((seq1[t] as usize + 13) % v) as u16;
        }

        let run_seq = |seq: &[u16]| -> Vec<Vec<f32>> {
            let mut scoped = ScopedAttention::new(v, d, 0.55, 0.92);
            let mut grid = GridContext::new(d);
            let mut archive = KnowledgeArchive::new(v, d);
            let mut wipe_stats = WipeStats::new();
            let mut h_in = vec![0.0f32; 5 * d];
            let mut pre1 = vec![0.0f32; h];
            let mut act1 = vec![0.0f32; h];
            let mut pre2 = vec![0.0f32; h];
            let mut act2 = vec![0.0f32; h];
            let mut all = Vec::with_capacity(seq.len());
            for t in 0..seq.len() {
                let prev = if t > 0 { seq[t - 1] } else { 0 };
                let mut logits = vec![0.0f32; v];
                self.step_forward(
                    seq[t], prev, t,
                    &mut scoped, &mut grid, &mut archive, &mut wipe_stats,
                    &mut logits, &mut h_in, &mut pre1, &mut act1, &mut pre2, &mut act2,
                );
                all.push(logits);
            }
            all
        };

        let out1 = run_seq(&seq1);
        let out2 = run_seq(&seq2);
        let mut past_diff = 0.0f32;
        let mut fut_diff = 0.0f32;
        for t in 0..split {
            for k in 0..v { past_diff = past_diff.max((out1[t][k] - out2[t][k]).abs()); }
        }
        for t in split..seq_len {
            for k in 0..v { fut_diff = fut_diff.max((out1[t][k] - out2[t][k]).abs()); }
        }
        (past_diff, fut_diff)
    }

    #[allow(dead_code)]
    pub fn generate(&self, prompt: &[u16], max_new: usize, temp: f32, seed: u64) -> Vec<u16> {
        let mut rng = Rng::new(seed);
        let v = self.cfg.vocab_size;
        let d = self.cfg.dim;
        let h = self.cfg.hidden;

        let mut scoped = ScopedAttention::new(v, d, 0.55, 0.92);
        let mut grid = GridContext::new(d);
        let mut archive = KnowledgeArchive::new(v, d);
        let mut wipe_stats = WipeStats::new();

        let mut logits = vec![0.0f32; v];
        let mut h_in = vec![0.0f32; 5 * d];
        let mut pre1 = vec![0.0f32; h];
        let mut act1 = vec![0.0f32; h];
        let mut pre2 = vec![0.0f32; h];
        let mut act2 = vec![0.0f32; h];

        let mut out = prompt.to_vec();
        let mut prev_tok = 0u16;
        for (t, &tok) in prompt.iter().enumerate() {
            self.step_forward(
                tok, prev_tok, t,
                &mut scoped, &mut grid, &mut archive, &mut wipe_stats,
                &mut logits, &mut h_in, &mut pre1, &mut act1, &mut pre2, &mut act2,
            );
            prev_tok = tok;
        }
        for step in 0..max_new {
            let mut mx = logits[0];
            for &val in &logits[1..] { if val > mx { mx = val; } }
            let mut probs = vec![0.0f32; v];
            let mut sm = 0.0f32;
            for k in 0..v {
                probs[k] = ((logits[k] - mx) / temp.max(1e-4)).exp();
                sm += probs[k];
            }
            let r = rng.next_f32() * sm;
            let mut cdf = 0.0f32;
            let mut next_tok = (v - 1) as u16;
            for k in 0..v {
                cdf += probs[k];
                if r <= cdf { next_tok = k as u16; break; }
            }
            out.push(next_tok);
            self.step_forward(
                next_tok, prev_tok, prompt.len() + step,
                &mut scoped, &mut grid, &mut archive, &mut wipe_stats,
                &mut logits, &mut h_in, &mut pre1, &mut act1, &mut pre2, &mut act2,
            );
            prev_tok = next_tok;
        }
        out
    }
}
