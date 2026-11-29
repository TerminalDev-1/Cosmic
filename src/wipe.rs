//! Internal `WIPE` — Native Model-Controlled Compaction (Zero External Harness!).
//! Monitors the 2D Spreadsheet Grid Context; when clutter builds up and the learned
//! model triggers `WIPE`, it distills high-energy rows into Row 0 (the anchor row)
//! and wipes low-importance noise rows clean back to zero.

use crate::grid_context::{GridContext, GRID_COLS, GRID_ROWS};

pub struct WipeStats {
    pub total_wipes: usize,
    pub rows_cleared: usize,
}

impl WipeStats {
    pub fn new() -> Self {
        Self { total_wipes: 0, rows_cleared: 0 }
    }
}

/// Native internal WIPE primitive:
/// Keeps the highest-importance rows, compacts remaining signal into Anchor Row 0,
/// and zeros out stale/noisy rows without any external harness intervention.
pub fn execute_internal_wipe(grid: &mut GridContext, stats: &mut WipeStats, keep_top_k: usize) {
    let d = grid.cell_dim;
    let mut order: Vec<usize> = (0..GRID_ROWS).collect();
    order.sort_by(|&a, &b| grid.row_energy[b].partial_cmp(&grid.row_energy[a]).unwrap_or(std::cmp::Ordering::Equal));

    // Distill all rows below top-k into a compact mean and blend softly into Anchor Row 0
    let mut distilled = vec![0.0f32; GRID_COLS * d];
    let mut cleared = 0usize;
    for &r in order.iter().skip(keep_top_k) {
        let row_start = r * GRID_COLS * d;
        for j in 0..(GRID_COLS * d) {
            distilled[j] += grid.cells[row_start + j];
            grid.cells[row_start + j] = 0.0; // Wipe row clean!
        }
        grid.row_energy[r] = 0.0;
        cleared += 1;
    }

    if cleared > 0 {
        let inv = 0.25 / (cleared as f32);
        let anchor_row = order[0];
        let a_start = anchor_row * GRID_COLS * d;
        let mut norm = 0.0f32;
        for j in 0..(GRID_COLS * d) {
            let nv = 0.75 * grid.cells[a_start + j] + inv * distilled[j];
            grid.cells[a_start + j] = nv;
            norm += nv * nv;
        }
        grid.row_energy[anchor_row] = (norm / ((GRID_COLS * d) as f32)).sqrt();
    }

    stats.total_wipes += 1;
    stats.rows_cleared += cleared;
}
