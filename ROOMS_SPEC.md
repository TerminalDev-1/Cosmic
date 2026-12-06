# Rooms: the Cosmic context engine (spec draft, 2026-12-06, planning only)

Copyright (c) 2026 Talmeez Ahmad (Apache-2.0). Design by Talmeez; this file turns it into something buildable. Nothing here is built or tested yet. Context: `PLATEAU_PLAN.md` (why: Step 0 showed the model leans on `knowledge.rs` for nearly everything it carries from the prompt, and that a flat one-position-per-token list is the weak part).

## The idea in one paragraph

Today the model's long context is a flat list inside `knowledge.rs`: one latest position per token, one recall vector. **Rooms make that store the context itself**: memory is split into **R rooms of S tokens**; tokens fill rooms in order; every room keeps what happened in it (its tokens' vectors, an index of which tokens occurred where, and a summary). A layer does not "look something up in a list"; it reads a small fixed-size **context assembled from rooms** (the best rooms for what it is doing now, plus the room it is writing in). **Rooms V2** connects the rooms to each other so a room's summary knows about the rooms it came from, giving the model something close to a structured working context while every token still costs constant work. Scoped Attention + WIPE stay as they are (short-range memory and compaction); Rooms replace the role of the flat `knowledge.rs` list.

## Parameters (defaults, all flags)

| | default | meaning |
| :--- | :---: | :--- |
| `R` | 64 | rooms per layer |
| `S` | 128 | tokens per room (256 / 512 possible) |
| `m` | 4 | positions remembered per token per room (so repeated `0x` in one room do not overwrite each other) |
| `k` | 3 | rooms read per token (the current room is always one of them) |
| `KN_D` | 128 | width of a room vector (same as today's `knowledge.rs`) |
| `--rooms-links` | off | Rooms V2 |

Capacity `R x S = 8,192` tokens per layer. Training at 2,048 tokens fills 16 rooms.

## State per layer (constant size, reset at every example start like every other carried state; `--pack` safe)

- `room_val[R][S][KN_D]` bf16: the recall vector of every position in every room (about 2 MB per layer).
- `room_tab[R][6144][m]` int8: slot index inside the room of the last `m` positions that *followed* each token (induction rule as today: the entry for token `x` points at the position after `x`); `-1` = empty (about 1.5 MB per layer).
- `room_sum[R][KN_D]` float and `room_cnt[R]`: running sum of the room's vectors and its token count; the summary is `sum / cnt` (about 32 KB per layer).
- V2 only: `room_link[R]` int8 (the earlier room this room read most from) and `room_link_w[R]` float.
- Total about 3.6 MB per layer, about 43 MB for 12 layers; no growth with context length.

## Per token (forward, one layer)

1. **Write.** The token's vector `v = kn_in(h)` (the existing `D -> KN_D` projection) goes to `room_val[c][p]` (`c` = current room, `p` = position in it) and into `room_sum[c]`; `room_tab[c][prev_tok]` gets slot `p` pushed (oldest of the `m` dropped). When `p` reaches `S`, room `c` closes and the next room starts with an **empty table** (Talmeez). After room `R-1` the oldest room is overwritten (ring).
2. **Route.** `q = W_q v`; score each room `s_r = q . summary_r + b_recency(age rank of r)`; take the top `k` rooms (the current room is forced in). During training each non-current selected room is dropped with `p = 0.15` so the router cannot collapse onto the newest room (the same failure the MoE router showed at the start of CSM2A).
3. **Read.** In each selected room, look up the current token in `room_tab`: up to `m` candidate slots. Candidates from all selected rooms (at most `k x m = 12`) get a score `w . [freshness 1/(1+age*0.0025), s_r, rank in room]`, softmax, weighted sum of their `room_val` vectors = the **room context vector** `ctx` (`KN_D` floats).
4. **Use.** `ctx` goes through the existing `kn_out` projection and is added to the residual stream exactly where `knowledge.rs` output goes today.
5. **V2 (`--rooms-links`).** (a) Reads count which earlier room each hit came from; when a room closes its `room_link` is the most-used source room. (b) On every room close, one message-passing step: `summary_r <- summary_r + g * W_l summary_{link[r]}` (64 x 128 x 128 MACs, once per 128 tokens, negligible), so a summary carries what its linked rooms contain. (c) At read time each selected room's link target is added as an extra candidate room (2 hops: code room -> plan room -> prompt room).

Per-token cost: one `D -> KN_D` projection (exists), 64 dot products of width 128, up to 12 candidate reads. Constant in context length; the router is the only new matrix multiply. The only learned scoring runs over the 64 summaries and at most 12 candidates, so there is still no `Q x K^T` over the whole context.

## Training and gradients

- Differentiable: `W_q`, the candidate scoring weights, the softmax over candidates, `W_l`, the value vectors (through `kn_in`). Non-differentiable: table contents, top-`k` selection (gradient reaches the router through the scores of the chosen rooms, as MoE does).
- Same chunk-replay backward pattern as `knowledge.rs` and the slots kernels (replay the forward per row from state snapshots).
- **Safe patch into released checkpoints:** the rooms branch is added as a parallel residual `ctx_rooms * g` with `g = 0` at initialisation; the old `knowledge.rs` path stays. The released `CSM2A-1.5B-2026-12-06-1731` therefore loads and behaves identically, then a short post-training run teaches the new path. New trailing checkpoint section `ROOM`; older readers ignore it.
- PromptReader (`PLATEAU_PLAN.md`, candidate E) is separate and can be combined later: the registers say what was asked, Rooms supply the exact tokens.

## Retiring `knowledge.rs` (Talmeez: it is a lookup table, a patch, not native)

**Why retire it (besides taste):** it is indexed by *token id* (`key_pos[6144]`, a hard `8,192`-vocab limit in on-chip memory), so it is tied to the tokenizer and cannot hold anything that is not an exact token match. **Why it cannot just be deleted:** Step 0 (`PLATEAU_PLAN.md`) showed the model reads nearly everything it carries from the prompt through it (drill attribute accuracy `88% -> 25%` with recall off, benchmark `9/8/3 -> 0/0/0`). Rooms as drawn above still contain a `token -> slots` table inside each room, so on their own they wrap the lookup table, they do not remove it.

**Native replacement: each room is a small fast-weight associative memory.** Instead of `room_tab` + `room_val`, a room holds one matrix `M_r` (`KN_D x KN_D`, 32 KB bf16; 2 MB per layer for 64 rooms), updated by the delta rule as tokens arrive and read by content:
- write: `M <- M + beta * (v_t - M k_t) k_t^T` (the `- M k_t` term overwrites whatever that key held, so "latest wins" like today), with `k_t = norm(W_k h_{t-1})` (key from the *previous* step, the induction construction), `v_t = kn_in(h_t)`, `beta` a learned gate;
- read: `ctx = sum over selected rooms of M_r q_t`, `q_t = norm(W_q h_t)`, rooms selected by the summary router as above.
- A `128 x 128` matrix holds about `128` clean bindings, which is exactly the room size `S = 128`: one room, one matrix, about one binding per token. No token ids, no vocabulary limit, no tables; the router + links (V2) decide which matrices to read. Cost per token: one `128 x 128` outer-product update (current room) and `k` matrix-vector reads, about 64K MACs per layer, still constant.

**Risk, stated plainly:** associative matrices are fuzzier than an exact table (superposition noise), and recurrent/associative memories are known to be weaker than attention or tables at exact copying and needle recall. Needle recall (`100%` today with the table) and the drill accuracy are the gates; if the matrix room cannot match them, the table stays inside the rooms.

**Staged removal (no cliff):**
1. **V1-table:** Rooms with the token table inside (parity with today, fastest to build).
2. **V1-matrix:** same Rooms, delta-rule matrices instead of tables, 50M A/B against V1-table on needle, drills, shuffle gap, loops, speed.
3. If matrix >= table: delete `knowledge.rs`, `key_pos`, `kn_*` kernels and the `8,192`-vocab limit; if not, keep the table inside the rooms and say so.
4. **For the 1.5B:** recall cannot be dropped in one step (Step 0). Train with **path dropout**: the old `knowledge.rs` path is switched off for a growing share of steps (`0 -> 100%` over the post-training run, per-step, self-contained, no external model), so the model learns to rely on the rooms; at 100% the old path is removed from the checkpoint. A hand-over run, not a zero-init patch.

## Native recall (Talmeez: matrices are fuzzier; we own the architecture, make recall native and crisp)

Agreed: the delta-rule matrix above loses precision (superposition), and a plain token table is neither native nor vocabulary-free. What we need is recall that is **crisp** (an exact slot comes back, not a blend), **learned** (addresses come from the model's own state, not token ids), and **constant cost**. Four ways to get an address, honestly compared:

| | address | crisp? | native? | notes |
| :--- | :--- | :---: | :---: | :--- |
| token table (today) | token id | yes | no (tied to the tokenizer, 8,192 vocab cap) | works, Step 0 shows how much the model depends on it |
| matrix memory (delta rule) | learned key | no (fuzzy) | yes | rejected by Talmeez: loses recall |
| **Address Rooms** (proposed) | learned discrete code | yes | yes | below |
| small-set attention over routed rooms | learned similarity over the `k x S` stored vectors | yes | partly (it is attention, over at most `k x 128 = 384` vectors, not the whole context) | the reliable fallback arm |

**Address Rooms (proposed, our own mechanism).** Each room stores its `S` vectors **uncompressed** (no superposition) and indexes them by **learned codes**: the key `k_t` (from the previous step, the induction construction) is quantised by two small learned codebooks of 64 prototypes each (product quantisation, so `64 x 64 = 4,096` addresses from 128 prototypes; precedent: product-key memories), giving an address `(a, b)`. The room keeps `addr -> last m slots`. A read quantises the query the same way (top-2 prototypes per half, so up to 4 addresses) and returns the stored vectors of exactly those slots, mixed by a learned score. Training: codebooks learn through a straight-through estimator + commitment loss, the read weights are differentiable. Properties: exact slot retrieval like the table, but the addresses are learned from the model's own state, there is no vocabulary limit, and it is the same room structure the router and links already use. Risks: codebook collapse (a few addresses used) and the quantiser needing time to settle at 50M / 12 min; mitigations: code-usage diagnostic, codebook reset of dead prototypes, and the fallback arm.

**A/B arms for recall (all inside Rooms, same 50M setup):** table-in-rooms (parity), Address Rooms, routed-room attention. Gate: needle recall must stay at the table's level (`100%`), drill accuracy not below table, shuffle gap better; the winner replaces `knowledge.rs`. The path-dropout hand-over for the 1.5B stays as described above.

> **Superseded 2026-12-06 (Talmeez):** the commit gate below is dropped (nothing should be called); forgetting becomes the learned fading of slots, see `COSMIC_ATTENTION_EVO.md`. Kept for the record.

## Learned wipe (Talmeez: WIPE is hard-coded, make it native and learned)

What WIPE is today: every 128 tokens, if a channel's `|state| > 3.5`, multiply the state by `0.65`. A fixed rule, and on the 1.5B it **never fires** (`WIPEs = 0` in every run's log; it fired thousands of times only on the 50M models), so retiring it costs the released model nothing; old checkpoints keep a `--wipe-legacy` switch.

Note that the Scoped Attention recurrence already has a **learned, input-dependent forget gate per channel per token** (`s = a*s + (1-a)*u`, `a` from the fused `D -> 2D` GEMM). A learned wipe that only shrinks the state would duplicate it. What a *native* wipe adds with Rooms is a different job: **commit and clear**.
- A learned **commit gate** `c_t = sigmoid(W_c h_t)` per token. When `c_t` is high the model writes a summary of its live state into the current room (extra vector in `room_val`, folded into `room_sum`) and **shrinks the live state in proportion to `c_t`**: the content is not lost, it now lives in the room, so recall can find it later.
- At a room boundary the commit is forced (a room closes with a final summary), which is the natural place where the old WIPE "compaction" idea becomes a real operation.
- Training signal: none special; the commit gate gets gradient through the later reads of what it stored (a state that was cleared without committing hurts the loss, so the model learns to commit before clearing). Regulariser: a small cost on `sum(c_t)` so it does not commit every token.
- Test arm: fixed WIPE (today) vs learned commit gate vs no wipe at all, on the 50M A/B; at 12 min the 50M models fire WIPE often, so the arm is measurable (loop rate, needle, long-context loss).

## Engine (inference)

The Cosmic Inference Engine decoder needs the same state (`room_val`, `room_tab`, `room_sum`, `room_cnt`, links) and a one-token rooms kernel; equivalence gate as for engine v1 (decoder logits vs the training forward on long contexts, argmax equal).

## Tests and gates

1. **Self-tests at start-up:** rooms kernel vs a CPU reference (forward and backward finite differences), packing-reset test (state does not leak across packed examples), decoder-vs-forward equivalence.
2. **50M A/B (12 min each, `cosmic_omni_v6`, same seed and data, same wall clock):** baseline; Rooms V1-table; Rooms V1-matrix; Rooms V2 (links) on the better of the two; later + PromptReader.
3. **Metrics:** prompt-shuffle gap, drill attribute accuracy (`tools/drill_accuracy.py`), loop rate (share of repeated 8-grams in 20 samples), needle recall (must not drop; Phase 0 slots dropped it from 100% to 14.55%), `tok/s`, a **room-hit diagnostic** (which room supplied each attribute copy, how often links were followed).
4. **Gate:** keep a variant only if it beats the baseline by a clear margin on shuffle gap or drill accuracy, keeps needle recall at baseline, and costs at most 20% speed. V2 must beat V1 to stay.
5. Then the 1.5B patch run (30 min) and the benchmark + drill + HTML QA as for the release.

## Honest effort and risks

- New CUDA kernels (forward, backward, CPU reference, self-test) plus decoder support plus Rust flags and checkpoint section: realistically several hours of build and debug, not an evening task; two to three sessions to the first 50M A/B result.
- Risks: routing may collapse or stay random at 50M (hence dropout, recency prior, the room-hit diagnostic); links add training difficulty and speed cost (V2 has to earn its place); a context engine only helps if the model learns to use it, which at 50M for 12 minutes may be too short a test (use equal-time and equal-token comparisons and read the diagnostics, not just loss).
- Independent and cheap meanwhile: more phrasing diversity in the post-training prompts (Step 0: the model reads trained wording almost perfectly and untrained wording poorly).
