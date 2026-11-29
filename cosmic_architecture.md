# `Cosmic` Architecture — Living Design Spec
**Branch:** `cosmic` · **Language:** Pure Rust (Zero PyTorch, Zero Recycled Attention Layers)  
**Status:** Draft — Active Design Session (updating as ideas are added)

---

## 1. Core Philosophy
- **Built 100% from scratch in pure Rust:** No PyTorch, no pre-made Transformer attention layers, no recycled architecture hype.
- **Strictly NOT a rule-based AI:** Zero hardcoded human `if/else` language rules. All token prediction, Scoped Attention weighting, and `knowledge.rs` recall/flush decisions are **learned from data**—the Rust systems layer only provides the ultra-fast streaming & paging substrate.
- **No full-history token window:** The engine never scans an ever-growing list of every previous token (`T × T` attention is completely eliminated).

---

## 2. Core Components (So Far)

### 2.1 One-Token Streaming Engine (Immediate Flush)
- At each generation step, the engine only reads **1 current token** (e.g., `"the"` → generates `"fox"` → flushes `"the"` → reads `"fox"` → flushes `"fox"`).
- **Why:** Eliminates the growing `T`-length history window overhead completely, keeping per-step input processing constant `O(1)`.

### 2.2 Pure Numeric Token IDs + `@`-Prefixed Meta Tokens
- Internally, the model does not think in raw text strings—everything is represented as **pure numeric Token IDs** (`u16`).
- Special structural/control metadata tokens are prefixed with **`@`**:
  - Example: `@S1` = Start of Turn (cycling through control/meta slots `@S1`, `@E1`, etc.).
  - Low integer IDs are reserved for `@` meta-tokens; remaining IDs map cleanly to content tokens.

### 2.3 Scoped Attention (Cached Token-Kind Lookup Table)
- **Problem solved:** Pure 1-token flushing alone causes "goldfish memory" (forgetting entities, plot, or context immediately after flushing).
- **Mechanism:** Every time a token is generated and flushed out of the 1-token input window, it is recorded/cached into a **Scoped Attention Lookup Table** organized by **token kind / ID**.
- **How it works during generation:** Instead of scanning every past position `0..T-1`, the model simply queries this compact **Scoped Lookup Table** (`O(1)` lookup in Rust) to recall which token kinds/entities have appeared and remain active in scope.
- **Planned refinement to evaluate:** Storing a tiny **recency / age counter (or decay score)** per entry in the table so the model knows not just *what* appeared, but *how recently* and in what relative order.

### 2.4 `knowledge.rs` — Direct-Indexed Surgical Token Archive & Recall Bus (No Weights, No Inverted Index)
- **No weights & no inverted index inside `knowledge.rs`:** It is a pure-Rust **direct-indexed token archive** (strictly forward/direct lookup by dialed parameters, zero inverted-index overhead).
- **Role:** Stores every token the underlying model has already generated alongside compact direct metadata (e.g., last-seen position and what role/context that token served).
- **Surgical Parameterized Handshake (Not whole-page dumps, not external JSON tool calls!):**
  1. **Dialed Request (`Model → knowledge.rs`):** Instead of requesting a bloated multi-token page, the model internally dials specific query parameters (e.g., *"When did I last generate Token 5, and what was Token 5 for?"*).
  2. **Targeted Return (`knowledge.rs → Model`):** `knowledge.rs` looks up the direct index and returns **ONLY that exact minimal record**—avoiding whole-page transfer bottlenecks.
  3. **Flush + Ack (`Model → knowledge.rs`):** The instant the model reads the targeted answer and knows what to do next, it **flushes that temporary context out of working memory** and sends an **`@OK`** acknowledgment back to `knowledge.rs`.
- **Why this unlocks "Infinite Parsing":** Working memory stays tiny and constant forever (1 active token + Scoped Attention table), while `knowledge.rs` archives an unbounded history and serves surgical, zero-bloat direct lookups on demand.

### 2.5 2D Spreadsheet / Grid Context (`grid_context.rs`)
- **Replaces flat 1D context tapes:** Instead of a dumb 1D scroll of tokens (`[t0, t1, t2, ...]`), Cosmic organizes active context as a **2D structured spreadsheet grid `(rows × cols)`** of compact cells (like Excel rows, columns, and lists).
- **How it works (Learned, NOT rule-based):**
  - **Rows** act as ordered list entries / events / active slots; **Columns** act as structured facets/attributes of each entry.
  - As each single token streams through and flushes, the learned core updates the targeted **`(row, col)` cell** directly in `O(1)` time (`grid[row][col]`).
  - Integrates seamlessly with **Scoped Attention** and **`knowledge.rs`**: instead of scanning a 1D wall of text, lookups can directly address exact 2D cell coordinates `(row, col)` in nanoseconds in pure Rust.

### 2.6 Internal `WIPE` — Native Model-Controlled Compaction (Zero Harness Crutches)
- **Kills external harness compaction:** Today's LLM agents rely on external harnesses to panic-summarize the chat when a context window fills up. Cosmic doesn't rely on any external harness—compaction is a **native internal primitive (`WIPE` / `@WIPE`)** controlled directly by the learned model.
- **How `WIPE` works:**
  1. The model inspects its active **2D Grid Context** (`grid_context.rs`) and **Scoped Attention** cache.
  2. When clutter builds up, the model triggers internal **`WIPE`**: it compacts/retains only the high-importance cells (archiving raw tokens safely into `knowledge.rs` if needed) and **wipes** low-importance noise rows clean back to zero.
  3. Zero external harness interrupts, zero sudden context-window crashes—the model garbage-collects its own working memory natively in pure Rust.

---

## 3. Core Engine & Pure-Rust Training Plan (Ready to Scaffold)
- **`core.rs` (Learned Predictor Core):** Pure-Rust gated state-mixing residual core (zero `Q × K^T` attention, zero PyTorch) taking `(current 1 token + Scoped Attention table + optional surgical knowledge.rs answer)` to predict the next token ID & `@` meta-signals.
- **`train.rs` (Pure-Rust Trainer):** Analytical backprop + lightweight optimizer right in Rust, with strict zero-leakage causality QA (`past_diff == 0.00e+00`) and live `val_BPC` + `tok/s` benchmarks.
